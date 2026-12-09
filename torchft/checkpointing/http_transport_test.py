# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pickle
import time
import urllib.error
from collections import OrderedDict
from contextlib import nullcontext
from datetime import timedelta
from typing import Dict, List
from unittest import skipUnless, TestCase
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized
from torch.utils._pytree import tree_leaves, tree_structure
from torchft.checkpointing.http_transport import (
    _status_message,
    _to_cpu,
    _unflatten_skeleton,
    _value_path,
    CheckpointError,
    HTTPTransport,
)
from torchft.checkpointing.http_transport_bench import main as bench_main
from torchft.checkpointing.transport import CheckpointTransport
from torchft.checkpointing.transport_test import (
    assertStateDictEqual,
    run_multi_recovery_test,
)


class _Custom:
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Custom)


# The PrivateUse1 backend's current name: "privateuseone", or e.g. "neuron"
# once an out-of-tree backend such as torch-neuronx has renamed it.
_PRIVATEUSE1: str = torch._C._get_privateuse1_backend_name()


def _accelerator_or_cpu() -> torch.device:
    accelerator = torch.accelerator.current_accelerator()
    if torch.accelerator.is_available() and accelerator is not None:
        return accelerator
    return torch.device("cpu")


class TestHTTPTransport(TestCase):
    @parameterized.expand(
        [
            ("no chunks", 0, True),
            ("chunked", 3, True),
            ("no chunks unsafe", 0, False),
            ("chunked unsafe", 3, False),
        ]
    )
    def test_checkpoint_server(
        self, name: str, num_chunks: int, weights_only: bool
    ) -> None:
        expected: Dict[str, object] = {
            "state": "dict",
            "tensor": torch.rand(5, 2),
            "accelerator": torch.rand(2, 3, device=_accelerator_or_cpu()),
            "nested": OrderedDict(
                a={0: torch.rand(3), 1: 1.5},
                b=[torch.rand(1), (2, None)],
            ),
        }
        # Staging copies run on the transport's own stream, so finish writing
        # the tensors first, as the Manager does before every reconfigure.
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
        state_dict_fn = MagicMock()
        state_dict_fn.return_value = expected
        server = HTTPTransport(
            timeout=timedelta(seconds=10),
            num_chunks=num_chunks,
            weights_only=weights_only,
        )

        server.send_checkpoint(
            dst_ranks=[],
            step=1234,
            state_dict=expected,
            timeout=timedelta(seconds=10),
        )

        metadata = server.metadata()

        out = server.recv_checkpoint(
            src_rank=0, metadata=metadata, step=1234, timeout=timedelta(seconds=10)
        )
        self.assertEqual(tree_structure(out), tree_structure(expected))
        for a, b in zip(tree_leaves(out), tree_leaves(expected)):
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a.cpu(), b.cpu())
            else:
                self.assertEqual(a, b)

        # test timeout
        with self.assertRaisesRegex(urllib.error.URLError, r"urlopen error"):
            server.recv_checkpoint(
                src_rank=0, metadata=metadata, step=1234, timeout=timedelta(seconds=0.0)
            )

        # test mismatch case
        server.send_checkpoint(
            dst_ranks=[],
            step=2345,
            state_dict=expected,
            timeout=timedelta(seconds=10),
        )

        with self.assertRaisesRegex(
            urllib.error.HTTPError, r"Error 400.*serving 2345 but got step=1234"
        ):
            server.recv_checkpoint(
                src_rank=0, metadata=metadata, step=1234, timeout=timedelta(seconds=10)
            )

        server.shutdown()

    @parameterized.expand([("no chunks", 0), ("chunked", 3)])
    def test_weights_only(self, name: str, num_chunks: int) -> None:
        state_dict: Dict[str, object] = {"tensor": torch.rand(2), "custom": _Custom()}

        def roundtrip(**kwargs: bool) -> Dict[str, object]:
            server = HTTPTransport(
                timeout=timedelta(seconds=10), num_chunks=num_chunks, **kwargs
            )
            try:
                server.send_checkpoint(
                    dst_ranks=[],
                    step=1,
                    state_dict=state_dict,
                    timeout=timedelta(seconds=10),
                )
                return server.recv_checkpoint(
                    src_rank=0,
                    metadata=server.metadata(),
                    step=1,
                    timeout=timedelta(seconds=10),
                )
            finally:
                server.shutdown()

        with self.assertRaisesRegex(pickle.UnpicklingError, "Unsupported global"):
            roundtrip()
        self.assertEqual(roundtrip(weights_only=False)["custom"], _Custom())

    def test_unflatten_skeleton(self) -> None:
        skeleton = {"a": [1, (0, ())], "b": OrderedDict(c=2), "d": {}}
        self.assertEqual(
            _unflatten_skeleton(skeleton, ["x", "y", "z"]),
            {"a": ["y", ("x", ())], "b": OrderedDict(c="z"), "d": {}},
        )

        # shared containers would cause exponential traversal
        shared: object = [0]
        for _ in range(64):
            shared = [shared, shared]
        with self.assertRaisesRegex(ValueError, "shared container"):
            _unflatten_skeleton(shared, [1])

        for bad, values in [
            ([0, 0], [1, 2]),
            ([True], [1]),
            ([1], [1]),
            ([-1], [1]),
            ([0], [1, 2]),
            (["a"], [1]),
        ]:
            with self.assertRaisesRegex(ValueError, "bad leaf indices"):
                _unflatten_skeleton(bad, values)

    def test_checkpoint_server_locking(self) -> None:
        server = HTTPTransport(
            timeout=timedelta(seconds=10),
            num_chunks=0,
        )

        # server should start up in a disallowed state this will block incoming
        # requests until allow_checkpoint is called
        self.assertTrue(server._checkpoint_lock.w_locked())
        self.assertTrue(server._disallowed)
        self.assertEqual(server._step, -1)

        # allow requests
        server.allow_checkpoint(1)

        self.assertFalse(server._checkpoint_lock.w_locked())
        self.assertFalse(server._disallowed)
        self.assertEqual(server._step, 1)

        # duplicate allow/disallow is fine
        server.allow_checkpoint(2)
        self.assertEqual(server._step, 2)

        server.disallow_checkpoint()
        server.disallow_checkpoint()
        self.assertTrue(server._checkpoint_lock.w_locked())
        self.assertTrue(server._disallowed)

        server.shutdown()

    def test_multi_http_transport_cpu(self) -> None:
        device = torch.device("cpu")

        def init(rank: int, world_size: int) -> CheckpointTransport[Dict[str, object]]:
            return HTTPTransport(
                timeout=timedelta(seconds=10),
                num_chunks=0,
            )

        run_multi_recovery_test(self, init, device=device)

    def test_staging_waits_for_the_callers_stream(self) -> None:
        # The copies to CPU run on the transport's staging stream, but the
        # tensors were written on the caller's current stream, so staging must
        # wait for that stream before it copies anything.
        server = HTTPTransport(timeout=timedelta(seconds=10), num_chunks=0)
        staging = MagicMock()
        current = MagicMock()
        server._stream = staging
        with (
            patch(
                "torchft.checkpointing.http_transport.torch.accelerator.current_stream",
                return_value=current,
            ),
            patch(
                "torchft.checkpointing.http_transport.get_stream_context",
                return_value=nullcontext(),
            ),
        ):
            server.send_checkpoint(
                dst_ranks=[],
                step=1,
                state_dict={"tensor": torch.rand(2)},
                timeout=timedelta(seconds=10),
            )
        server.shutdown()
        self.assertEqual(staging.method_calls[0], ("wait_stream", (current,), {}))
        staging.synchronize.assert_called_once_with()

    @skipUnless(torch.accelerator.is_available(), "no accelerator is available")
    def test_multi_http_transport_accelerator(self) -> None:
        device = _accelerator_or_cpu()

        def init(rank: int, world_size: int) -> CheckpointTransport[Dict[str, object]]:
            return HTTPTransport(
                timeout=timedelta(seconds=10),
                num_chunks=0,
            )

        run_multi_recovery_test(self, init, device=device)

    def test_to_cpu_stages_any_non_cpu_tensor(self) -> None:
        # A tensor on an arbitrary (e.g. out-of-tree) accelerator must be
        # staged to CPU; TorchFT must not need to know the device type.
        staged = torch.rand(2, 3)
        accelerator_tensor = MagicMock(spec=torch.Tensor)
        accelerator_tensor.device = torch.device(_PRIVATEUSE1)
        accelerator_tensor.cpu.return_value = staged
        cpu_tensor = torch.rand(2)

        out = _to_cpu([accelerator_tensor, cpu_tensor, "not a tensor"], False)

        accelerator_tensor.cpu.assert_called_once_with()
        self.assertIs(out[0], staged)
        self.assertIs(out[1], cpu_tensor)
        self.assertEqual(out[2], "not a tensor")

    def test_no_staging_stream_when_streams_cannot_synchronize(self) -> None:
        # e.g. MPS: Stream.synchronize raises, so staging uses the current stream.
        with patch(
            "torchft.checkpointing.http_transport.synchronizable_stream",
            return_value=None,
        ):
            server = HTTPTransport(timeout=timedelta(seconds=10), num_chunks=0)
        self.assertIsNone(server._stream)
        expected: Dict[str, object] = {"tensor": torch.rand(5, 2)}
        server.send_checkpoint(
            dst_ranks=[], step=1, state_dict=expected, timeout=timedelta(seconds=10)
        )
        out = server.recv_checkpoint(
            src_rank=0,
            metadata=server.metadata(),
            step=1,
            timeout=timedelta(seconds=10),
        )
        assertStateDictEqual(self, out, expected)
        server.shutdown()

    def _failing_tensor(self) -> MagicMock:
        # A staging copy that fails, e.g. of a parameter whose storage FSDP freed.
        tensor = MagicMock(spec=torch.Tensor)
        tensor.device = torch.device(_PRIVATEUSE1)
        tensor.cpu.side_effect = RuntimeError("copy exceeds source storage bounds")
        return tensor

    def test_to_cpu_names_the_failing_value(self) -> None:
        with self.assertRaisesRegex(
            CheckpointError, "RuntimeError at #2: copy exceeds source storage bounds"
        ) as ctx:
            _to_cpu([torch.rand(2), "x", self._failing_tensor()], False)
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)

        with self.assertRaisesRegex(CheckpointError, "RuntimeError at w2: "):
            _to_cpu(
                [torch.rand(2), "x", self._failing_tensor()],
                False,
                describe=lambda i: f"w{i}",
            )

    @parameterized.expand([("no chunks", 0), ("chunked", 2)])
    def test_failed_send_fails_readers_at_once(
        self, name: str, num_chunks: int
    ) -> None:
        # A failed staging must not leave the server disallowed: a peer fetching
        # that step gets a 500 with the error now, not after its full timeout.
        server: HTTPTransport[Dict[str, object]] = HTTPTransport(
            timeout=timedelta(seconds=60), num_chunks=num_chunks
        )
        state_dict: Dict[str, object] = {
            "ok": torch.rand(3),
            "model": {"w": self._failing_tensor()},
        }
        with self.assertRaisesRegex(RuntimeError, "storage bounds"):
            server.send_checkpoint(
                dst_ranks=[1],
                step=5,
                state_dict=state_dict,
                timeout=timedelta(seconds=60),
            )
        self.assertFalse(server._checkpoint_lock.w_locked())

        start = time.monotonic()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            server.recv_checkpoint(
                src_rank=0,
                metadata=server.metadata(),
                step=5,
                timeout=timedelta(seconds=60),
            )
        self.assertLess(time.monotonic() - start, 10)
        self.assertEqual(ctx.exception.code, 500)
        self.assertIn("could not be staged", str(ctx.exception.reason))
        self.assertIn("['model']['w']", str(ctx.exception.reason))
        self.assertIn("storage bounds", str(ctx.exception.reason))

        # should_commit's disallow still works, and the next send serves again.
        server.disallow_checkpoint()
        expected: Dict[str, object] = {"tensor": torch.rand(4)}
        server.send_checkpoint(
            dst_ranks=[1], step=6, state_dict=expected, timeout=timedelta(seconds=60)
        )
        out = server.recv_checkpoint(
            src_rank=0,
            metadata=server.metadata(),
            step=6,
            timeout=timedelta(seconds=60),
        )
        assertStateDictEqual(self, out, expected)
        server.shutdown()

    @parameterized.expand([("no chunks", 0), ("chunked", 2)])
    def test_send_after_failed_send_stages_under_the_lock(
        self, name: str, num_chunks: int
    ) -> None:
        # A failed send allows the checkpoint, to serve its error. A send after it
        # with no disallow between must still stage under the write lock, so no
        # reader sees the cleared state of the failed send as a checkpoint.
        server: HTTPTransport[Dict[str, object]] = HTTPTransport(
            timeout=timedelta(seconds=60), num_chunks=num_chunks
        )
        with self.assertRaisesRegex(RuntimeError, "storage bounds"):
            server.send_checkpoint(
                dst_ranks=[1],
                step=5,
                state_dict={"w": self._failing_tensor()},
                timeout=timedelta(seconds=60),
            )
        self.assertFalse(server._checkpoint_lock.w_locked())

        locked_while_staging = []
        to_cpu = _to_cpu

        def record_lock(
            values: List[object], pin_memory: bool, **kwargs: object
        ) -> List[object]:
            locked_while_staging.append(server._checkpoint_lock.w_locked())
            return to_cpu(values, pin_memory)

        expected: Dict[str, object] = {"tensor": torch.rand(4)}
        with patch(
            "torchft.checkpointing.http_transport._to_cpu", side_effect=record_lock
        ):
            server.send_checkpoint(
                dst_ranks=[1],
                step=6,
                state_dict=expected,
                timeout=timedelta(seconds=60),
            )
        self.assertEqual(locked_while_staging, [True])
        out = server.recv_checkpoint(
            src_rank=0,
            metadata=server.metadata(),
            step=6,
            timeout=timedelta(seconds=60),
        )
        assertStateDictEqual(self, out, expected)
        server.shutdown()

    def test_failed_send_releases_lock_when_key_lookup_fails(self) -> None:
        # tree_flatten_with_path raises for a pytree node registered without
        # flatten_with_keys_fn. The error then names the leaf by index, and the
        # lock is still released.
        server = HTTPTransport(timeout=timedelta(seconds=60), num_chunks=0)
        state_dict = {"ok": torch.rand(3), "w": self._failing_tensor()}
        with patch(
            "torchft.checkpointing.http_transport.tree_flatten_with_path",
            side_effect=ValueError("Did not find a flatten_with_keys_fn"),
        ):
            with self.assertRaisesRegex(RuntimeError, "storage bounds"):
                server.send_checkpoint(
                    dst_ranks=[1],
                    step=5,
                    state_dict=state_dict,
                    timeout=timedelta(seconds=60),
                )
        self.assertFalse(server._checkpoint_lock.w_locked())
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            server.recv_checkpoint(
                src_rank=0,
                metadata=server.metadata(),
                step=5,
                timeout=timedelta(seconds=60),
            )
        self.assertEqual(ctx.exception.code, 500)
        self.assertIn("RuntimeError at #1", str(ctx.exception.reason))
        server.shutdown()

    @parameterized.expand(
        [
            ("flatten", "tree_flatten"),
            ("unflatten", "tree_unflatten"),
            ("split", "_split_chunks"),
        ]
    )
    def test_failed_send_outside_staging_fails_readers_at_once(
        self, name: str, target: str
    ) -> None:
        # The flatten before the staging and the unflatten and split after it
        # raise inside the same try: the lock is released and a reader gets the
        # error at once.
        server: HTTPTransport[Dict[str, object]] = HTTPTransport(
            timeout=timedelta(seconds=60), num_chunks=2
        )
        with patch(
            f"torchft.checkpointing.http_transport.{target}",
            side_effect=ValueError(f"{name} failed"),
        ):
            with self.assertRaisesRegex(
                CheckpointError, f"ValueError: {name} failed"
            ) as raised:
                server.send_checkpoint(
                    dst_ranks=[1],
                    step=5,
                    state_dict={"w": torch.rand(3)},
                    timeout=timedelta(seconds=60),
                )
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertFalse(server._checkpoint_lock.w_locked())
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            server.recv_checkpoint(
                src_rank=0,
                metadata=server.metadata(),
                step=5,
                timeout=timedelta(seconds=60),
            )
        self.assertEqual(ctx.exception.code, 500)
        self.assertIn(f"ValueError: {name} failed", str(ctx.exception.reason))
        server.shutdown()

    def test_value_path(self) -> None:
        self.assertEqual(_value_path({"a": 1, "b": {"c": 2}}, 1), "['b']['c']")
        self.assertEqual(_value_path({"a": 1}, 5), "#5")

    def test_status_message(self) -> None:
        self.assertEqual(_status_message("a\nb\r\n  c"), "a b c")
        self.assertEqual(_status_message("caf\u00e9 \u2713"), "caf\u00e9 ?")
        self.assertEqual(len(_status_message("x" * 5000)), 1000)

    def test_benchmark(self) -> None:
        bench_main(
            [
                "--chunk-size=10",
                "--num-chunks=0",
                "--total-size=100",
                "--device=cpu",
            ]
        )
