# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import threading
from datetime import timedelta
from unittest import skipUnless, TestCase
from unittest.mock import Mock, patch

import torch
from torch.futures import Future
from torchft.futures import (
    _TIMEOUT_MANAGER,
    _TimeoutManager,
    _TimerHandle,
    context_timeout,
    future_timeout,
    future_wait,
    stream_timeout,
)


class FuturesTest(TestCase):
    def setUp(self) -> None:
        self._original_watchdog_interval = _TIMEOUT_MANAGER._watchdog_interval
        _TIMEOUT_MANAGER._watchdog_interval = timedelta(seconds=1)

    def tearDown(self) -> None:
        _TIMEOUT_MANAGER._watchdog_interval = self._original_watchdog_interval

    def test_future_wait(self) -> None:
        fut = Future()
        with self.assertRaisesRegex(TimeoutError, "future did not complete within"):
            future_wait(fut, timeout=timedelta(seconds=0.01))

        fut = Future()
        fut.set_result(1)
        self.assertEqual(future_wait(fut, timeout=timedelta(seconds=1.0)), 1)

        fut = Future()
        fut.set_exception(RuntimeError("test"))
        with self.assertRaisesRegex(RuntimeError, "test"):
            future_wait(fut, timeout=timedelta(seconds=1.0))

    def test_future_timeout(self) -> None:
        fut = Future()
        timed_fut = future_timeout(fut, timeout=timedelta(seconds=0.01))
        with self.assertRaisesRegex(TimeoutError, "future did not complete within"):
            timed_fut.wait()

    def test_future_timeout_result(self) -> None:
        fut = Future()
        timed_fut = future_timeout(fut, timeout=timedelta(seconds=10))
        fut.set_result(1)
        self.assertEqual(timed_fut.wait(), 1)

    def test_future_timeout_exception(self) -> None:
        fut = Future()
        timed_fut = future_timeout(fut, timeout=timedelta(seconds=10))
        fut.set_exception(RuntimeError("test"))
        with self.assertRaisesRegex(RuntimeError, "test"):
            timed_fut.wait()

    def test_context_timeout(self) -> None:
        barrier: threading.Barrier = threading.Barrier(2)

        def callback() -> None:
            barrier.wait()

        with context_timeout(callback, timedelta(seconds=0.01)):
            # block until timeout fires
            barrier.wait()

        def fail() -> None:
            self.fail("timeout should be cancelled")

        with context_timeout(fail, timedelta(seconds=10)):
            pass

    def test_context_timeout_exception(self) -> None:
        loop = Mock()
        # register the timer inline so the context holds the timer handle
        loop.call_soon_threadsafe.side_effect = lambda fn, *args: fn(*args)

        with patch.object(
            _TIMEOUT_MANAGER, "_maybe_start_event_loop", return_value=loop
        ):
            with self.assertRaisesRegex(RuntimeError, "test"):
                with context_timeout(Mock(), timedelta(seconds=10)):
                    raise RuntimeError("test")

        # the timer is cancelled even though the block raised
        loop.call_later.return_value.cancel.assert_called_once_with()

    @skipUnless(torch.accelerator.is_available(), "no accelerator is available")
    def test_stream_timeout(self) -> None:
        torch.accelerator.synchronize()

        # callback runs on the timeout manager's event loop thread, where
        # self.fail() would only be logged, so record the call and assert below
        timed_out: list[None] = []

        def callback() -> None:
            timed_out.append(None)

        stream_timeout(callback, timeout=timedelta(seconds=0.01))

        # make sure event completes
        torch.accelerator.synchronize()

        # make sure that event is deleted on the deletion queue
        item = _TIMEOUT_MANAGER._del_queue.get(timeout=10.0)
        _TIMEOUT_MANAGER._del_queue.put(item)
        del item

        self.assertEqual(_TIMEOUT_MANAGER._clear_del_queue(), 1)
        self.assertEqual(timed_out, [], "the event was not complete at the timeout")

    def test_clear_del_queue(self) -> None:
        manager = _TimeoutManager()
        manager._del_queue.put(torch.Event(device="cpu"))
        self.assertEqual(manager._clear_del_queue(), 1)

        # an item referenced elsewhere must be detected
        event = torch.Event(device="cpu")
        manager._del_queue.put(event)
        with self.assertRaisesRegex(AssertionError, "other references"):
            manager._clear_del_queue()

    def test_timer_handle_cancel_uses_call_soon_threadsafe(self) -> None:
        """Cancelling from outside the event loop must go via call_soon_threadsafe.

        With uvloop the underlying uv_timer_stop is NOT thread-safe; calling it
        directly from a non-event-loop thread causes a SIGSEGV (issue #316).
        """
        mock_loop = Mock()
        mock_timer_handle = Mock()

        handle = _TimerHandle(mock_loop)
        handle.set_timer_handle(mock_timer_handle)
        handle.cancel()

        # cancel() must delegate to call_soon_threadsafe, not call directly
        mock_loop.call_soon_threadsafe.assert_called_once_with(mock_timer_handle.cancel)
        mock_timer_handle.cancel.assert_not_called()

    def test_timer_handle_cancel_before_set_cancels_on_loop_thread(self) -> None:
        mock_loop = Mock()
        mock_timer_handle = Mock()

        handle = _TimerHandle(mock_loop)
        handle.cancel()
        handle.set_timer_handle(mock_timer_handle)

        mock_loop.call_soon_threadsafe.assert_not_called()
        mock_timer_handle.cancel.assert_called_once_with()

    def test_timer_handle_cancel_closed_loop(self) -> None:
        mock_loop = Mock()
        mock_loop.call_soon_threadsafe.side_effect = RuntimeError(
            "Event loop is closed"
        )
        mock_loop.is_closed.return_value = True
        mock_timer_handle = Mock()

        handle = _TimerHandle(mock_loop)
        handle.set_timer_handle(mock_timer_handle)
        handle.cancel()

        mock_loop.call_soon_threadsafe.assert_called_once_with(mock_timer_handle.cancel)
        mock_timer_handle.cancel.assert_not_called()

    def test_cancelled_timer_does_not_fire_queued_callback(self) -> None:
        """A timer whose callback is already ready when cancel() runs must not fire."""
        loop = asyncio.new_event_loop()
        handle = _TimerHandle(loop)
        blocked = threading.Event()
        release = threading.Event()
        drained = threading.Event()
        fired: list[bool] = []

        def blocker() -> None:
            blocked.set()
            assert release.wait(5.0)

        def setup() -> None:
            loop.call_soon(blocker)
            _TimeoutManager._register_callback(
                loop, lambda: fired.append(True), timedelta(0), handle
            )

        loop.call_soon(setup)
        worker = threading.Thread(target=loop.run_forever, daemon=True)
        worker.start()
        try:
            self.assertTrue(blocked.wait(5.0))
            handle.cancel()
            release.set()
            loop.call_soon_threadsafe(drained.set)
            self.assertTrue(drained.wait(5.0))
            self.assertEqual(fired, [])
        finally:
            release.set()
            loop.call_soon_threadsafe(loop.stop)
            worker.join(5.0)
            loop.close()

    # Test that when a timeout handle gets stuck, `sys.exit(1)` is called
    @patch("sys.exit")
    def test_exit_on_stuck_callback(self, mock_exit: Mock) -> None:
        exit_event: threading.Event = threading.Event()

        def custom_exit(_) -> None:
            # 3. When event loop is stuck, exit(1) is called
            nonlocal exit_event
            exit_event.set()

        mock_exit.side_effect = custom_exit

        callback_event: threading.Event = threading.Event()

        def callback() -> None:
            # 2. Make sure callback blocks event loop
            nonlocal callback_event
            callback_event.wait()

        context_event: threading.Event = threading.Event()

        def thread_fn() -> None:
            with context_timeout(callback, timedelta(seconds=0.01)):
                # 1. Make sure context doesn't finish in time
                nonlocal context_event
                context_event.wait()

        thread = threading.Thread(target=thread_fn)
        thread.start()

        # 4. exit event will wake this up
        exit_event.wait()
        mock_exit.assert_called_once_with(1)

        # 5. event loop is still stuck, so let's unblock it
        callback_event.set()

        # 6. unblock the context and make sure it exits
        context_event.set()
        thread.join()
