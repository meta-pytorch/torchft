# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
DistTransport tests.

Most tests run against an in-memory transport registered with
``torch.distributed._transport.register_transport``, so they run in CI with no
NIXL install. It implements one-sided reads, notifications and failure
injection (hanging or failing reads). The NIXL tests at the end need NIXL and,
for accelerators, three devices.
"""

import itertools
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from importlib.util import find_spec
from typing import Any, Callable, cast, Optional
from unittest import skipUnless, TestCase

import torch
import torch.distributed as dist
from torch.distributed.tensor import distribute_tensor, DTensor
from torchft.checkpointing.transport_test import assertStateDictEqual, make_state_dict


def _has_transport() -> bool:
    """torch.distributed._transport with notifications (torch 2.15 has none)."""
    if find_spec("torch.distributed._transport") is None:
        return False
    import torch.distributed._transport as transport

    return hasattr(transport, "Notification")


_HAS_TRANSPORT: bool = _has_transport()

if _HAS_TRANSPORT:
    from torchft.checkpointing.dist_transport import _MAILBOX_HEAD

# NIXL plugin for the NIXL tests; LIBFABRIC on hosts with EFA.
_PLUGIN: str = os.environ.get("TORCHFT_TEST_NIXL_PLUGIN", "UCX")


class _Fault:
    """Failure injection shared by every fake endpoint of a test."""

    def __init__(self) -> None:
        # Called with the reading endpoint and the read's size for every read:
        # return "hang" to never complete, or raise to fail the read.
        self.on_read: Optional[Callable[[Any, int], Optional[str]]] = None
        # Raised by close (a backend that cannot cancel a pending transfer).
        self.close_error: Optional[Exception] = None
        # Payload limit of new endpoints; 0 means no notification support.
        self.notification_size = 4096
        self.registrations = 0


_FAULT = _Fault()
_ENDPOINTS: dict[str, Any] = {}
_LOCK = threading.Lock()
_IDS = itertools.count()


class _Buffer:
    """Remote descriptor of the fake transport: (peer, registration, range)."""

    def __init__(self, peer: str, key: int, offset: int, length: int) -> None:
        self._peer, self._key, self._offset, self._length = peer, key, offset, length

    @property
    def peer_id(self) -> str:
        return self._peer

    def serialize(self) -> bytes:
        return json.dumps([self._peer, self._key, self._offset, self._length]).encode()

    @classmethod
    def deserialize(cls, data: bytes) -> "_Buffer":
        return cls(*json.loads(data))

    def size(self) -> int:
        return self._length

    def __getitem__(self, key: slice) -> "_Buffer":
        start, stop, _ = key.indices(self._length)
        return _Buffer(self._peer, self._key, self._offset + start, stop - start)


class _View:
    def __init__(self, memory: "_Memory", offset: int, length: int) -> None:
        self.memory, self.offset, self.length = memory, offset, length

    def size(self) -> int:
        return self.length

    def writable(self) -> bool:
        return True

    def __getitem__(self, key: slice) -> "_View":
        start, stop, _ = key.indices(self.length)
        return _View(self.memory, self.offset + start, stop - start)

    def bytes(self) -> torch.Tensor:
        self.memory.check()
        return self.memory.flat[self.offset : self.offset + self.length]


class _Memory:
    def __init__(self, owner: "_FakeTransport", tensor: torch.Tensor) -> None:
        if not tensor.is_contiguous():
            raise ValueError("fake transport registers contiguous tensors")
        self.owner = owner
        self.key: int = next(_IDS)
        self.flat: torch.Tensor = tensor.reshape(-1).view(torch.uint8)
        self.live = True

    def check(self) -> None:
        if not self.live or self.owner.closed:
            raise RuntimeError("access to an unregistered fake buffer")

    def to_view(self) -> _View:
        return _View(self, 0, self.flat.numel())

    def to_mutable_view(self) -> _View:
        return self.to_view()

    def to_remote_buffer(self, *, timeout: Optional[float] = None) -> _Buffer:
        return _Buffer(self.owner.peer_id, self.key, 0, self.flat.numel())


class _Work:
    def __init__(self, error: Optional[BaseException] = None) -> None:
        self.done = threading.Event()
        self.error = error

    def finish(self) -> "_Work":
        self.done.set()
        return self

    def is_completed(self) -> bool:
        return self.done.is_set()

    def wait(self, timeout: timedelta = timedelta(0)) -> bool:
        if not self.done.wait(timeout.total_seconds() or None):
            raise TimeoutError("fake transfer timed out")
        if self.error is not None:
            raise self.error
        return True


def _transport_base() -> type:
    if not _HAS_TRANSPORT:
        return object
    from torch.distributed._transport import Transport

    return Transport


class _FakeTransport(_transport_base()):  # pyrefly: ignore [invalid-inheritance]
    """In-memory one-sided transport; endpoints in one process reach each other."""

    def __init__(self, device: Any = None, **options: Any) -> None:
        super().__init__(device)
        self.notification_size: int = _FAULT.notification_size
        self.options = options
        self._peer = f"fake-{next(_IDS)}"
        self.closed = False
        self.memories: dict[int, _Memory] = {}
        self.pending: list[_Work] = []
        self.inbox: list[tuple[str, bytes]] = []
        self.cond = threading.Condition()
        self.peers: set[str] = set()
        with _LOCK:
            _ENDPOINTS[self._peer] = self

    @staticmethod
    def supported() -> bool:
        return True

    @property
    def peer_id(self) -> str:
        return self._peer

    def bind(self, *, timeout: Optional[float] = None) -> bytes:
        return self._peer.encode()

    def connect(self, peer_url: bytes, *, timeout: Optional[float] = None) -> int:
        peer = peer_url.decode()
        with _LOCK:
            if peer not in _ENDPOINTS:
                raise RuntimeError(f"unknown fake peer {peer}")
        self.peers.add(peer)
        return 0

    def connected(self) -> bool:
        return bool(self.peers)

    def max_notification_size(self) -> int:
        return self.notification_size

    def register_memory(self, tensor: torch.Tensor, *, timeout: Any = None) -> _Memory:
        memory = _Memory(self, tensor)
        _FAULT.registrations += 1
        self.memories[memory.key] = memory
        return memory

    def unregister_memory(self, memory: Any, *, timeout: Any = None) -> None:
        memory.live = False
        self.memories.pop(memory.key, None)

    def _source(self, remote: _Buffer) -> torch.Tensor:
        with _LOCK:
            peer = _ENDPOINTS.get(remote.peer_id)
        if peer is None or remote.peer_id not in self.peers:
            raise RuntimeError(f"not connected to {remote.peer_id}")
        memory = peer.memories.get(remote._key)
        if memory is None:
            raise RuntimeError("remote buffer is not registered")
        memory.check()
        return memory.flat[remote._offset : remote._offset + remote._length]

    def _read(self, local: _View, remote: _Buffer) -> _Work:
        if self.closed:
            raise RuntimeError("fake transport is closed")
        if local.size() != remote.size():
            raise ValueError("fake transfer sizes differ")
        if _FAULT.on_read is not None and _FAULT.on_read(self, remote.size()) == "hang":
            work = _Work(TimeoutError("fake transfer cancelled"))
            self.pending.append(work)
            return work
        local.bytes().copy_(self._source(remote))
        return _Work().finish()

    def read(self, local_buffer: Any, remote_buffer: Any, **kwargs: Any) -> Any:
        work = self._read(local_buffer, remote_buffer)
        return work if kwargs.get("async_op") else work.wait()

    def read_batch(self, transfers: Any, **kwargs: Any) -> Any:
        works = [self._read(local, remote) for local, remote in transfers]
        hung = [w for w in works if not w.is_completed()]
        return hung[0] if hung else _Work().finish()

    def write(self, local_buffer: Any, remote_buffer: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def send_notification(
        self, peer: str, payload: bytes, *, timeout: Optional[float] = None
    ) -> _Work:
        if peer not in self.peers:
            raise ValueError(f"not connected to {peer}")
        with _LOCK:
            target = _ENDPOINTS.get(peer)
        if target is not None:
            with target.cond:
                target.inbox.append((self._peer, payload))
                target.cond.notify_all()
        return _Work().finish()

    def wait_notifications(self, *, timeout: Optional[float] = None) -> list[Any]:
        from torch.distributed._transport import Notification

        with self.cond:
            if not self.inbox and timeout:
                self.cond.wait(timeout)
            out, self.inbox = self.inbox, []
        return [Notification(peer, payload) for peer, payload in out]

    def close(self, *, timeout: Optional[float] = None) -> None:
        if _FAULT.close_error is not None and self.pending:
            raise _FAULT.close_error
        # Cancel pending transfers, as a real backend does on close.
        for work in self.pending:
            work.finish()
        self.closed = True
        with _LOCK:
            _ENDPOINTS.pop(self._peer, None)


def _new(state_dict: Optional[Callable[[], object]] = None, **kwargs: Any) -> Any:
    from torchft.checkpointing.dist_transport import DistTransport

    return DistTransport[dict[str, object]](
        "fake",
        timeout=timedelta(seconds=10),
        device=torch.device("cpu"),
        state_dict=state_dict,
        remote_buffer_cls=_Buffer,
        **kwargs,
    )


def _send_recv(
    source: Any,
    receivers: list[Any],
    state_dict: object,
    step: int = 1,
    send_timeout: float = 10,
    recv_timeout: float = 10,
) -> tuple[Optional[BaseException], list[Any]]:
    """Send from ``source`` to every receiver: (send error, result or error each)."""
    metadata = source.metadata()
    with ThreadPoolExecutor(len(receivers) + 1) as pool:
        send = pool.submit(
            source.send_checkpoint,
            list(range(1, len(receivers) + 1)),
            step,
            state_dict,
            timedelta(seconds=send_timeout),
        )
        recvs = [
            pool.submit(
                r.recv_checkpoint, 0, metadata, step, timedelta(seconds=recv_timeout)
            )
            for r in receivers
        ]
        results = []
        for f in recvs:
            error = f.exception()
            results.append(error if error is not None else f.result())
        return send.exception(), results


@skipUnless(_HAS_TRANSPORT, "needs torch.distributed._transport with notifications")
class DistTransportFakeTest(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from torch.distributed._transport import register_transport

        register_transport("fake", _FakeTransport, replace=True)

    def setUp(self) -> None:
        _FAULT.__init__()
        self.transports: list[Any] = []

    def tearDown(self) -> None:
        _FAULT.__init__()
        for t in self.transports:
            t.shutdown(wait=False)
        if dist.is_initialized():
            dist.destroy_process_group()

    def new(self, *args: Any, **kwargs: Any) -> Any:
        t = _new(*args, **kwargs)
        self.transports.append(t)
        return t

    def state_dict(self) -> dict[str, object]:
        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, store=dist.HashStore()
        )
        sd = make_state_dict(torch.device("cpu"))
        sd["float"] = torch.arange(1000, dtype=torch.float32).reshape(10, 100)
        sd["strided"] = torch.arange(20, dtype=torch.int64)[1::2]
        sd["empty"] = torch.empty(0)
        sd["nested"] = {"list": [torch.tensor([1.5]), 7], "none": None}
        return sd

    def test_backend_name_is_case_insensitive(self) -> None:
        t = self.new()
        self.assertEqual(t._backend, "fake")
        from torchft.checkpointing.dist_transport import DistTransport

        upper = DistTransport(
            "FAKE", timedelta(seconds=1), torch.device("cpu"), remote_buffer_cls=_Buffer
        )
        self.transports.append(upper)
        self.assertIsInstance(upper._transport, _FakeTransport)

    def test_unknown_backend_needs_remote_buffer_cls(self) -> None:
        from torchft.checkpointing.dist_transport import DistTransport

        with self.assertRaisesRegex(ValueError, "remote_buffer_cls"):
            DistTransport("fake", timedelta(seconds=1), torch.device("cpu"))

    def test_multi_recovery(self) -> None:
        sd = self.state_dict()
        source, r1, r2 = self.new(), self.new(), self.new()
        error, got = _send_recv(source, [r1, r2], sd, step=1)
        self.assertIsNone(error)
        for g in got:
            assertStateDictEqual(self, g, sd)
        # A heal of a later step reuses the source registrations.
        registered = len(source._transport.memories)
        error, got = _send_recv(source, [r2], sd, step=2)
        self.assertIsNone(error)
        assertStateDictEqual(self, got[0], sd)
        self.assertEqual(len(source._transport.memories), registered)
        # The mailbox no longer advertises a finished step.
        self.assertEqual(int(source._mailbox[:_MAILBOX_HEAD].sum()), 0)

    def test_inplace_overwrites_destination(self) -> None:
        sd = self.state_dict()
        dst = {
            k: torch.zeros_like(v) if isinstance(v, torch.Tensor) else v
            for k, v in sd.items()
            if not isinstance(v, DTensor)
        }
        # In place needs the source's storage layout.
        dst["strided"] = torch.zeros(20, dtype=torch.int64)[1::2]
        dtensor = cast(DTensor, sd["dtensor"])
        dst["dtensor"] = distribute_tensor(
            torch.zeros(3, dtype=torch.int64), dtensor.device_mesh, []
        )
        source, receiver = self.new(), self.new(lambda: dst)
        error, (got,) = _send_recv(source, [receiver], sd)
        self.assertIsNone(error)

        def local(t: object) -> torch.Tensor:
            return t._local_tensor if isinstance(t, DTensor) else cast(torch.Tensor, t)

        for k in ("rank", "float", "strided", "dtensor"):
            # The destination tensors themselves now hold the source values.
            torch.testing.assert_close(local(dst[k]), local(sd[k]))
            self.assertEqual(
                local(got[k]).untyped_storage().data_ptr(),
                local(dst[k]).untyped_storage().data_ptr(),
            )
        # In-place registrations persist (one per storage, plus the mailbox and
        # the reader's poll and header buffers); out-of-place temporaries are
        # released.
        self.assertEqual(
            len(receiver._transport.memories), len(receiver._inplace_registrations) + 3
        )

    def test_tied_weights(self) -> None:
        w = torch.arange(12, dtype=torch.float32)
        sd: dict[str, object] = {"a": w, "b": w, "tail": w[4:], "view": w.view(3, 4)}
        reads: list[int] = []
        _FAULT.on_read = lambda t, n: reads.append(n)
        source, receiver = self.new(), self.new()
        error, (got,) = _send_recv(source, [receiver], sd)
        self.assertIsNone(error)
        for k in sd:
            torch.testing.assert_close(got[k], sd[k])
        # One storage on the wire, and the received tensors still share it.
        self.assertEqual(reads.count(w.nbytes), 1)
        ptr = got["a"].untyped_storage().data_ptr()
        for k in ("b", "tail", "view"):
            self.assertEqual(got[k].untyped_storage().data_ptr(), ptr)

    def test_tied_weights_inplace(self) -> None:
        w = torch.arange(12, dtype=torch.float32)
        d = torch.zeros(12)
        source, receiver = self.new(), self.new(lambda: {"a": d, "b": d})
        error, _ = _send_recv(source, [receiver], {"a": w, "b": w})
        self.assertIsNone(error)
        torch.testing.assert_close(d, w)

    def test_inplace_size_mismatch_reports_failure(self) -> None:
        source = self.new()
        receiver = self.new(lambda: {"a": torch.zeros(3)})
        error, (got,) = _send_recv(source, [receiver], {"a": torch.ones(4)})
        self.assertIsInstance(got, ValueError)
        # The reader reported the failure: the source fails fast, not by timeout.
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("ValueError", str(error))

    def test_hung_read_resets_transport(self) -> None:
        sd = {"big": torch.ones(1 << 16)}
        _FAULT.on_read = lambda t, n: "hang" if n == sd["big"].nbytes else None
        source, receiver = self.new(), self.new()
        old, metadata = receiver._transport, receiver.metadata()
        error, (got,) = _send_recv(source, [receiver], sd, recv_timeout=0.5)
        self.assertIsInstance(got, TimeoutError)
        # The pending read was cancelled by closing the endpoint, and a new
        # endpoint replaced it.
        self.assertTrue(old.closed)
        self.assertTrue(old.pending and all(w.is_completed() for w in old.pending))
        self.assertNotEqual(receiver.metadata(), metadata)
        self.assertIsInstance(error, RuntimeError)
        # The receiver heals on its new endpoint.
        _FAULT.on_read = None
        error, (got,) = _send_recv(source, [receiver], sd, step=2)
        self.assertIsNone(error)
        torch.testing.assert_close(got["big"], sd["big"])

    def test_read_outliving_the_source_fails(self) -> None:
        sd = {"big": torch.ones(1 << 16)}

        def slow(t: Any, n: int) -> None:
            if n == sd["big"].nbytes:
                time.sleep(1.0)  # the source gives up meanwhile

        _FAULT.on_read = slow
        source, receiver = self.new(), self.new()
        error, (got,) = _send_recv(source, [receiver], sd, send_timeout=0.3)
        self.assertIsInstance(error, TimeoutError)
        # The bytes arrived, but the source may have changed them: rejected.
        self.assertIsInstance(got, RuntimeError)
        self.assertIn("stopped serving step 1", str(got))

    def test_failed_read_reports_failure(self) -> None:
        def fail(t: Any, n: int) -> None:
            if n == 4 * 7:
                raise RuntimeError("injected read failure")

        _FAULT.on_read = fail
        source, receiver = self.new(), self.new()
        error, (got,) = _send_recv(source, [receiver], {"x": torch.ones(7)})
        self.assertIsInstance(got, RuntimeError)
        self.assertIsInstance(error, RuntimeError)
        # Temporary registrations are released; the mailbox and the reader's
        # poll and header buffers remain.
        self.assertEqual(len(receiver._transport.memories), 3)

    def test_missing_reader_times_out(self) -> None:
        sd = {"x": torch.ones(3)}
        source, r1 = self.new(), self.new()
        metadata = source.metadata()
        with ThreadPoolExecutor(1) as pool:
            send = pool.submit(
                source.send_checkpoint, [1, 2], 1, sd, timedelta(seconds=1)
            )
            got = r1.recv_checkpoint(0, metadata, 1, timedelta(seconds=10))
            with self.assertRaisesRegex(TimeoutError, "1 of 2 readers"):
                send.result()
        torch.testing.assert_close(got["x"], sd["x"])

    def test_receiver_times_out_without_source(self) -> None:
        source, receiver = self.new(), self.new()
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            receiver.recv_checkpoint(
                0, source.metadata(), 3, timedelta(milliseconds=50)
            )

    def test_straggler_does_not_fail_another_heal(self) -> None:
        source, straggler, reader = self.new(), self.new(), self.new()
        metadata, sd = source.metadata(), {"x": torch.ones(2)}
        with ThreadPoolExecutor(1) as pool:
            send = pool.submit(
                source.send_checkpoint, [1], 5, sd, timedelta(seconds=10)
            )
            # A reader of an earlier step finds the source at step 5 and gives
            # up without reporting.
            with self.assertRaisesRegex(RuntimeError, "at step 5, expected 4"):
                straggler.recv_checkpoint(0, metadata, 4, timedelta(seconds=10))
            got = reader.recv_checkpoint(0, metadata, 5, timedelta(seconds=10))
            self.assertIsNone(send.exception())
        torch.testing.assert_close(got["x"], sd["x"])

    def _inject(self, source: Any, payloads: list[bytes]) -> None:
        """Send ``payloads`` to ``source`` from one new peer."""
        peer = _FakeTransport()
        peer.connect(source._transport.bind())
        for payload in payloads:
            peer.send_notification(source._transport.peer_id, payload)

    def test_retry_ignores_reports_of_earlier_attempt(self) -> None:
        from torchft.checkpointing.dist_transport import _notification

        source, sd = self.new(), {"x": torch.ones(2)}
        # Attempt 1 of step 1 gets no reader.
        with self.assertRaises(TimeoutError):
            source.send_checkpoint([1], 1, sd, timedelta(seconds=0.2))
        stale = source._generation
        # Its reader reports late, during the retry of step 1: not counted.
        self._inject(source, [_notification("done", 1, stale)])
        with self.assertRaisesRegex(TimeoutError, "1 of 1 readers"):
            source.send_checkpoint([1], 1, sd, timedelta(seconds=0.3))
        self._inject(source, [_notification("failed", 1, stale, "late")])
        receiver = self.new()
        error, (got,) = _send_recv(source, [receiver], sd, step=1)
        self.assertIsNone(error)

    def test_reader_counted_once(self) -> None:
        from torchft.checkpointing.dist_transport import _notification

        source, sd = self.new(), {"x": torch.ones(2)}
        generation = source._generation + 1
        with ThreadPoolExecutor(1) as pool:
            send = pool.submit(
                source.send_checkpoint, [1, 2], 1, sd, timedelta(seconds=0.5)
            )
            time.sleep(0.1)
            self._inject(
                source,
                [
                    _notification("done", 1, generation),
                    _notification("failed", 1, generation),
                ],
            )
            with self.assertRaisesRegex(TimeoutError, "1 of 2 readers"):
                send.result()

    def test_dropped_storage_is_unregistered(self) -> None:
        a, b = torch.ones(4), torch.ones(5)
        source, receiver = self.new(), self.new()
        self.assertIsNone(_send_recv(source, [receiver], {"a": a, "b": b})[0])
        before = len(source._transport.memories)
        self.assertIsNone(_send_recv(source, [receiver], {"a": a}, step=2)[0])
        self.assertEqual(len(source._transport.memories), before - 1)

    def test_invalid_metadata(self) -> None:
        receiver = self.new()
        with self.assertRaisesRegex(ValueError, "invalid DistTransport metadata"):
            receiver.recv_checkpoint(0, "bm90IGpzb24=", 1, timedelta(seconds=1))

    def test_check_header_rejects_malformed(self) -> None:
        from torchft.checkpointing.dist_transport import _check_header, _VERSION

        meta = ([2], torch.float32, 0, [1], 0)
        good = {
            "version": _VERSION,
            "step": 1,
            "generation": 7,
            "skeleton": [0],
            "leaves": [("tensor", meta)],
            "storages": [(8, b"d")],
        }
        _check_header(good, 1, 7)
        no_skeleton = dict(good)
        del no_skeleton["skeleton"]
        bad = [
            no_skeleton,
            {**good, "generation": 6},
            {**good, "leaves": [("tensor", ([2, 1], torch.float32, 0, [1], 0))]},
            {**good, "leaves": [("tensor", ([-2], torch.float32, 0, [1], 0))]},
            {**good, "leaves": [("tensor", ([2], torch.float32, 0, [-1], 0))]},
            {**good, "leaves": [("tensor", ([2], torch.float32, -1, [1], 0))]},
            {**good, "leaves": [("tensor", ([2], torch.float32, 1, [1], 0))]},
            {**good, "leaves": [("tensor", ([3], torch.float32, 0, [1], 0))]},
            "not a dict",
            {**good, "version": 99},
            {**good, "step": 2},
            {**good, "storages": [(-1, b"d")]},
            {**good, "storages": [("8", b"d")]},
            {**good, "leaves": [("tensor", ([2], torch.float32, 0, [1], 1))]},
            {**good, "leaves": [("pickle", meta)]},
            {**good, "leaves": [("tensor", ([2], "float32", 0, [1], 0))]},
        ]
        for header in bad:
            with self.assertRaises(ValueError, msg=str(header)):
                _check_header(header, 1, 7)

    def test_header_length_is_bounded(self) -> None:
        source, receiver = self.new(), self.new(max_header_bytes=16)
        error, (got,) = _send_recv(source, [receiver], {"x": torch.ones(2)})
        self.assertIsInstance(got, ValueError)
        self.assertIn("header length", str(got))
        self.assertIsInstance(error, RuntimeError)

    def test_needs_notifications(self) -> None:
        _FAULT.notification_size = 0
        with self.assertRaisesRegex(ValueError, "notifications"):
            _new()

    def test_mailbox_polls_reuse_one_registration(self) -> None:
        source, receiver = self.new(), self.new()
        metadata, sd = source.metadata(), {"x": torch.ones(2)}
        with ThreadPoolExecutor(1) as pool:
            recv = pool.submit(
                receiver.recv_checkpoint, 0, metadata, 1, timedelta(seconds=10)
            )
            time.sleep(0.3)  # ~30 polls before the source publishes
            before = _FAULT.registrations
            source.send_checkpoint([1], 1, sd, timedelta(seconds=10))
            recv.result()
        # Source storage and header, receiver header and destination.
        self.assertLessEqual(_FAULT.registrations - before, 4)

    def test_warm_heal_registers_nothing(self) -> None:
        dst = {"x": torch.zeros(2)}
        source, receiver = self.new(), self.new(lambda: dst)
        sd = {"x": torch.ones(2)}
        self.assertIsNone(_send_recv(source, [receiver], sd)[0])
        before = _FAULT.registrations
        self.assertIsNone(_send_recv(source, [receiver], sd, step=2)[0])
        # Source storages and header, reader buffers and destinations are reused.
        self.assertEqual(_FAULT.registrations, before)

    def test_retired_inplace_destination_is_released(self) -> None:
        dst = {"x": torch.zeros(2)}
        source, receiver = self.new(), self.new(lambda: dst)
        sd = {"x": torch.ones(2)}
        self.assertIsNone(_send_recv(source, [receiver], sd)[0])
        old = next(iter(receiver._inplace_registrations.values()))[1]
        dst["x"] = torch.zeros(2)  # the model got new storage
        self.assertIsNone(_send_recv(source, [receiver], sd, step=2)[0])
        self.assertFalse(old.live)
        self.assertEqual(len(receiver._inplace_registrations), 1)

    def test_shutdown_during_receive_does_not_reopen(self) -> None:
        sd = {"big": torch.ones(1 << 16)}
        reading = threading.Event()

        def hang(t: Any, n: int) -> Optional[str]:
            if n != sd["big"].nbytes:
                return None
            reading.set()
            return "hang"

        _FAULT.on_read = hang
        source, receiver = self.new(), self.new()
        metadata, opens = source.metadata(), receiver._opens
        with ThreadPoolExecutor(2) as pool:
            pool.submit(source.send_checkpoint, [1], 1, sd, timedelta(seconds=2))
            recv = pool.submit(
                receiver.recv_checkpoint, 0, metadata, 1, timedelta(seconds=2)
            )
            self.assertTrue(reading.wait(timeout=5))
            receiver.shutdown(wait=False)
            self.assertIsNotNone(recv.exception())
        self.assertEqual(receiver._opens, opens)
        with self.assertRaisesRegex(RuntimeError, "shut down"):
            receiver.metadata()

    def test_failed_close_makes_transport_unusable(self) -> None:
        sd = {"big": torch.ones(1 << 16)}
        _FAULT.on_read = lambda t, n: "hang" if n == sd["big"].nbytes else None
        _FAULT.close_error = RuntimeError("cannot cancel")
        source, receiver = self.new(), self.new()
        old = receiver._transport
        error, (got,) = _send_recv(source, [receiver], sd, recv_timeout=0.5)
        self.assertIsInstance(got, TimeoutError)
        # The endpoint whose DMA may be pending is kept, not replaced.
        self.assertEqual(receiver._abandoned, [old])
        with self.assertRaisesRegex(RuntimeError, "unusable"):
            receiver.metadata()
        _FAULT.close_error = None

    def test_shutdown_closes(self) -> None:
        t = _new()
        endpoint = t._transport
        t.shutdown(wait=False)
        self.assertTrue(endpoint.closed)


def _has_nixl() -> bool:
    return find_spec("nixl") is not None and _HAS_TRANSPORT


@skipUnless(
    _has_nixl(), "needs NIXL and torch.distributed._transport with notifications"
)
class DistTransportNIXLTest(TestCase):
    def tearDown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()

    def _run(self, device_type: str, inplace: bool) -> None:
        from torchft.checkpointing.dist_transport import DistTransport

        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, store=dist.HashStore()
        )

        def device(rank: int) -> torch.device:
            if device_type == "cpu":
                return torch.device("cpu")
            return torch.device(device_type, rank)

        def make(rank: int) -> Any:
            return DistTransport[dict[str, object]](
                "nixl",
                timeout=timedelta(seconds=30),
                device=device(rank),
                state_dict=(lambda: make_state_dict(device(rank))) if inplace else None,
                transport_options={"agent_name": f"rank{rank}", "plugin": _PLUGIN},
            )

        transports = [make(r) for r in range(3)]
        try:
            sd = make_state_dict(device(0))
            error, got = _send_recv(
                transports[0], transports[1:], sd, send_timeout=30, recv_timeout=30
            )
            self.assertIsNone(error)
            for g in got:
                assertStateDictEqual(self, g, sd)
        finally:
            for t in transports:
                t.shutdown()

    def test_nixl_cpu(self) -> None:
        self._run("cpu", inplace=False)

    @skipUnless(torch.accelerator.device_count() >= 3, "need three accelerators")
    def test_nixl_accelerator(self) -> None:
        accelerator = torch.accelerator.current_accelerator()
        assert accelerator is not None
        self._run(accelerator.type, inplace=False)

    @skipUnless(torch.accelerator.device_count() >= 3, "need three accelerators")
    def test_nixl_accelerator_inplace(self) -> None:
        accelerator = torch.accelerator.current_accelerator()
        assert accelerator is not None
        self._run(accelerator.type, inplace=True)
