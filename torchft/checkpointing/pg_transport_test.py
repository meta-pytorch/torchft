# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Optional
from unittest import mock, skipIf, skipUnless, TestCase

import torch
from parameterized import parameterized
from torch.distributed import TCPStore
from torchft.checkpointing.pg_transport import _cast_tensor, PGTransport
from torchft.checkpointing.transport import CheckpointTransport
from torchft.checkpointing.transport_test import (
    assertStateDictEqual,
    make_state_dict,
    run_multi_recovery_test,
    TIMEOUT_REGEX,
)
from torchft.process_group import (
    ProcessGroupBabyNCCL,
    ProcessGroupGloo,
    reconfigure_with_store,
)


class PGTransportTest(TestCase):
    @skipIf(sys.platform == "darwin", "not passing on mac")
    def test_pg_transport_gloo(self) -> None:
        store: TCPStore = TCPStore(
            host_name="localhost", port=0, is_master=True, wait_for_workers=False
        )
        device: torch.device = torch.device("cpu")

        def init(rank: int, world_size: int) -> CheckpointTransport[dict[str, object]]:
            pg = ProcessGroupGloo()
            reconfigure_with_store(
                pg, f"localhost:{store.port}/prefix", rank, world_size
            )

            return PGTransport[dict[str, object]](
                pg, timeout=timedelta(seconds=10), device=device
            )

        run_multi_recovery_test(self, init, device=device)

    @skipUnless(torch.cuda.device_count() >= 3, "need three CUDA devices")
    def test_pg_transport_baby_nccl(self) -> None:
        store: TCPStore = TCPStore(
            host_name="localhost", port=0, is_master=True, wait_for_workers=False
        )
        device: torch.device = torch.device("cuda")
        timeout: timedelta = timedelta(seconds=10)

        def init(rank: int, world_size: int) -> CheckpointTransport[dict[str, object]]:
            torch.cuda.set_device(rank)

            pg = ProcessGroupBabyNCCL(timeout=timeout)
            reconfigure_with_store(
                pg, f"localhost:{store.port}/prefix", rank, world_size
            )

            return PGTransport[dict[str, object]](pg, timeout=timeout, device=device)

        run_multi_recovery_test(self, init, device=device)

    @skipUnless(torch.cuda.device_count() >= 3, "need three CUDA devices")
    def test_pg_transport_baby_nccl_inplace(self) -> None:
        store: TCPStore = TCPStore(
            host_name="localhost", port=0, is_master=True, wait_for_workers=False
        )
        device: torch.device = torch.device("cuda")
        timeout: timedelta = timedelta(seconds=10)

        def state_dict() -> dict[str, object]:
            return make_state_dict(device)

        def init(rank: int, world_size: int) -> CheckpointTransport[dict[str, object]]:
            torch.cuda.set_device(rank)

            pg = ProcessGroupBabyNCCL(timeout=timeout)
            reconfigure_with_store(
                pg, f"localhost:{store.port}/prefix", rank, world_size
            )

            return PGTransport[dict[str, object]](
                pg,
                timeout=timeout,
                device=device,
                state_dict=state_dict,
            )

        run_multi_recovery_test(self, init, device=device)


@skipIf(sys.platform == "darwin", "not passing on mac")
class PGTransportLiveTest(TestCase):
    """Tests for the in-place and chunked live-apply receive paths."""

    def setUp(self) -> None:
        # make_state_dict() builds a DeviceMesh, which needs a process group.
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                backend="gloo",
                rank=0,
                world_size=1,
                store=torch.distributed.HashStore(),
            )
            self.addCleanup(torch.distributed.destroy_process_group)

        self.store = TCPStore(
            host_name="127.0.0.1", port=0, is_master=True, wait_for_workers=False
        )

        def init(rank: int) -> ProcessGroupGloo:
            pg = ProcessGroupGloo(timeout=timedelta(seconds=10))
            reconfigure_with_store(pg, f"127.0.0.1:{self.store.port}/live", rank, 2)
            return pg

        with ThreadPoolExecutor(max_workers=2) as executor:
            self.pgs = list(executor.map(init, range(2)))
        for pg in self.pgs:
            self.addCleanup(pg.shutdown)

    def _roundtrip(
        self,
        expected: dict[str, object],
        live: Optional[dict[str, object]] = None,
        *,
        chunked_live_recv: bool = False,
        gpu_resident_recv: bool = False,
        send_timeout: Optional[timedelta] = None,
    ) -> dict[str, object]:
        sender = PGTransport[dict[str, object]](
            self.pgs[0], timeout=timedelta(seconds=10), device=torch.device("cpu")
        )
        receiver = PGTransport[dict[str, object]](
            self.pgs[1],
            timeout=timedelta(seconds=10),
            device=torch.device("cpu"),
            state_dict=(lambda: live) if live is not None else None,
            chunked_live_recv=chunked_live_recv,
            gpu_resident_recv=gpu_resident_recv,
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            sent = executor.submit(
                sender.send_checkpoint, [1], 1, expected, send_timeout
            )
            got = receiver.recv_checkpoint(0, sender.metadata(), 1, None)
            sent.result(timeout=10)
        return got

    def _zero_live_state_dict(self, state_dict: dict[str, object]) -> None:
        """Make destination contents differ from the sender's so writes are observable."""
        with torch.no_grad():
            for value in state_dict.values():
                if isinstance(value, torch.Tensor):
                    value.zero_()

    def test_inplace_state_dict_roundtrip(self) -> None:
        """state_dict= keeps the true in-place receive path by default."""
        device: torch.device = torch.device("cpu")
        live = make_state_dict(device)
        self._zero_live_state_dict(live)
        expected = make_state_dict(device)

        got = self._roundtrip(expected, live)

        assertStateDictEqual(self, got, expected)
        self.assertIs(got["rank"], live["rank"])
        self.assertIs(got["dtensor"], live["dtensor"])

    def test_chunked_live_apply_roundtrip(self) -> None:
        """chunked_live_recv=True copies into the same live tensors."""
        device: torch.device = torch.device("cpu")
        live = make_state_dict(device)
        self._zero_live_state_dict(live)
        expected = make_state_dict(device)

        got = self._roundtrip(expected, live, chunked_live_recv=True)

        assertStateDictEqual(self, got, expected)
        self.assertIs(got["rank"], live["rank"])
        self.assertIs(got["dtensor"], live["dtensor"])

    def test_inplace_state_dict_requires_grad(self) -> None:
        """Default in-place receive works for requires_grad=True leaf params."""
        device: torch.device = torch.device("cpu")
        live = make_state_dict(device)
        live["rank"] = torch.nn.Parameter(torch.zeros(3))
        self._zero_live_state_dict(live)
        expected = make_state_dict(device)
        expected["rank"] = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

        got = self._roundtrip(expected, live)

        assertStateDictEqual(self, got, expected)
        self.assertIs(got["rank"], live["rank"])
        self.assertTrue(got["rank"].requires_grad)

    def test_chunked_live_apply_requires_grad(self) -> None:
        """Chunked live copy works for requires_grad=True leaf params."""
        device: torch.device = torch.device("cpu")
        live = make_state_dict(device)
        live["rank"] = torch.nn.Parameter(torch.zeros(3))
        self._zero_live_state_dict(live)
        expected = make_state_dict(device)
        expected["rank"] = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

        got = self._roundtrip(expected, live, chunked_live_recv=True)

        assertStateDictEqual(self, got, expected)
        self.assertIs(got["rank"], live["rank"])
        self.assertTrue(got["rank"].requires_grad)

    def test_live_apply_missing_leaf_fallback(self) -> None:
        device: torch.device = torch.device("cpu")
        live = make_state_dict(device)
        del live["rank"]  # receiver tree has no "rank": must fall back to fresh buffer
        expected = make_state_dict(device)

        got = self._roundtrip(expected, live, chunked_live_recv=True)

        assertStateDictEqual(self, got, expected)
        self.assertNotIsInstance(got["rank"], type(None))
        self.assertIsNot(got["rank"], live.get("rank"))
        # Other leaves still land in the live tensors.
        self.assertIs(got["dtensor"], live["dtensor"])

    def test_chunked_multi_chunk(self) -> None:
        """A state dict larger than one chunk must be split and reassembled."""
        expected: dict[str, object] = {
            "a": torch.randn(512 * 1024),
            "b": torch.randn(512 * 1024),
            "c": torch.randn(512 * 1024),
        }
        with mock.patch.dict(
            os.environ, {"TORCHFT_RECV_CHUNK_BYTES": str(1024 * 1024)}
        ):
            got = self._roundtrip(expected)
        assertStateDictEqual(self, got, expected)

    def test_recv_chunk_bytes_validation(self) -> None:
        with mock.patch.dict(
            os.environ, {"TORCHFT_RECV_CHUNK_BYTES": str(1024 * 1024)}
        ):
            self.assertEqual(PGTransport._recv_chunk_bytes(), 1024 * 1024)
        with mock.patch.dict(os.environ, {"TORCHFT_RECV_CHUNK_BYTES": "0"}):
            with self.assertRaisesRegex(ValueError, "TORCHFT_RECV_CHUNK_BYTES"):
                PGTransport._recv_chunk_bytes()
        with mock.patch.dict(
            os.environ, {"TORCHFT_RECV_CHUNK_BYTES": str(17 * 1024 * 1024 * 1024)}
        ):
            with self.assertRaisesRegex(ValueError, "TORCHFT_RECV_CHUNK_BYTES"):
                PGTransport._recv_chunk_bytes()
        with mock.patch.dict(os.environ, {"TORCHFT_RECV_CHUNK_BYTES": "abc"}):
            with self.assertRaises(ValueError):
                PGTransport._recv_chunk_bytes()
        # Unset falls back to the 128MB default.
        with mock.patch.dict(os.environ, {"TORCHFT_RECV_CHUNK_BYTES": ""}):
            del os.environ["TORCHFT_RECV_CHUNK_BYTES"]
            self.assertEqual(PGTransport._recv_chunk_bytes(), 128 * 1024 * 1024)

    @parameterized.expand([(True,), (False,)])
    def test_non_live_gpu_resident_recv(self, gpu_resident_recv: bool) -> None:
        expected: dict[str, object] = {
            "rank": torch.tensor([1, 2, 3], device=torch.device("cpu")),
            "dtensor": make_state_dict(torch.device("cpu"))["dtensor"],
        }
        got = self._roundtrip(expected, gpu_resident_recv=gpu_resident_recv)
        assertStateDictEqual(self, got, expected)

    def test_finish_non_live_respects_gpu_resident_flag(self) -> None:
        base = torch.tensor([1, 2, 3])
        resident = PGTransport[dict[str, object]](
            self.pgs[0],
            timeout=timedelta(seconds=10),
            device=torch.device("cpu"),
            gpu_resident_recv=True,
        )
        with mock.patch.object(
            torch.Tensor, "cpu", side_effect=AssertionError("unexpected cpu offload")
        ):
            self.assertIs(resident._finish_non_live(base, False, None), base)

        offloaded = PGTransport[dict[str, object]](
            self.pgs[0],
            timeout=timedelta(seconds=10),
            device=torch.device("cpu"),
        )
        with mock.patch.object(torch.Tensor, "cpu", return_value=base) as cpu_mock:
            self.assertIs(offloaded._finish_non_live(base, False, None), base)
            cpu_mock.assert_called_once()

    def test_inplace_storage_size_mismatch_guard(self) -> None:
        expected: dict[str, object] = {
            "rank": torch.tensor([1, 2, 3], dtype=torch.int64),
        }
        live: dict[str, object] = {
            "rank": torch.zeros(6, dtype=torch.int64)[:3],
        }
        with self.assertRaisesRegex(ValueError, "storage size mismatch"):
            self._roundtrip(
                expected,
                live,
                send_timeout=timedelta(milliseconds=200),
            )

    def test_inplace_stride_mismatch_guard(self) -> None:
        expected: dict[str, object] = {
            "t": torch.arange(6, dtype=torch.int64).reshape(2, 3),
        }
        live: dict[str, object] = {
            "t": torch.zeros(3, 2, dtype=torch.int64).t(),
        }
        self.assertEqual(
            expected["t"].untyped_storage().nbytes(),
            live["t"].untyped_storage().nbytes(),
        )
        self.assertNotEqual(expected["t"].stride(), live["t"].stride())
        with self.assertRaisesRegex(ValueError, "stride mismatch"):
            self._roundtrip(
                expected,
                live,
                send_timeout=timedelta(milliseconds=200),
            )

    def test_inplace_storage_offset_mismatch_guard(self) -> None:
        expected: dict[str, object] = {
            "t": torch.arange(4, dtype=torch.int64)[:3],
        }
        live: dict[str, object] = {
            "t": torch.arange(4, dtype=torch.int64)[1:],
        }
        self.assertEqual(
            expected["t"].untyped_storage().nbytes(),
            live["t"].untyped_storage().nbytes(),
        )
        self.assertNotEqual(expected["t"].storage_offset(), live["t"].storage_offset())
        with self.assertRaisesRegex(ValueError, "storage offset mismatch"):
            self._roundtrip(
                expected,
                live,
                send_timeout=timedelta(milliseconds=200),
            )

    def test_cast_tensor_rejects_non_parameter_subclass(self) -> None:
        class _SubclassTensor(torch.Tensor):
            pass

        subclass = torch.ones(2).as_subclass(_SubclassTensor)
        with self.assertRaises(AssertionError):
            _cast_tensor(subclass, torch.uint8)
        self.assertEqual(
            _cast_tensor(torch.nn.Parameter(torch.ones(2)), torch.uint8).dtype,
            torch.uint8,
        )

    def test_wait_all_uses_shared_deadline(self) -> None:
        works = [mock.Mock() for _ in range(3)]
        works[0].wait.side_effect = RuntimeError("timed out")

        # The first work consumes the deadline; the remaining works must not
        # each receive another full timeout.
        with mock.patch(
            "torchft.checkpointing.pg_transport.time.monotonic",
            side_effect=[9.0, 10.5],
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                PGTransport._wait_all(works, deadline=10.0)

        works[0].wait.assert_called_once()
        works[1].wait.assert_not_called()
        works[2].wait.assert_not_called()

    def test_live_shape_mismatch_guard(self) -> None:
        device: torch.device = torch.device("cpu")
        expected: dict[str, object] = {
            "rank": torch.tensor([1, 2, 3], device=device),
        }
        live: dict[str, object] = {
            "rank": torch.tensor([1, 2], device=device),  # wrong shape
        }
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            self._roundtrip(
                expected,
                live,
                chunked_live_recv=True,
                send_timeout=timedelta(milliseconds=200),
            )

    def test_live_dtype_mismatch_guard(self) -> None:
        device: torch.device = torch.device("cpu")
        expected: dict[str, object] = {
            "rank": torch.tensor([1, 2, 3], dtype=torch.float32, device=device),
        }
        live: dict[str, object] = {
            "rank": torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
        }
        with self.assertRaisesRegex(ValueError, "dtype mismatch"):
            self._roundtrip(
                expected,
                live,
                chunked_live_recv=True,
                send_timeout=timedelta(milliseconds=200),
            )


@skipIf(sys.platform == "darwin", "not passing on mac")
class PGTransportTimeoutTest(TestCase):
    def setUp(self) -> None:
        self.store = TCPStore(
            host_name="127.0.0.1", port=0, is_master=True, wait_for_workers=False
        )

        def init(rank: int) -> ProcessGroupGloo:
            pg = ProcessGroupGloo(timeout=timedelta(seconds=10))
            reconfigure_with_store(pg, f"127.0.0.1:{self.store.port}/timeout", rank, 2)
            return pg

        with ThreadPoolExecutor(max_workers=2) as executor:
            self.pgs = list(executor.map(init, range(2)))
        for pg in self.pgs:
            self.addCleanup(pg.shutdown)

    @parameterized.expand(
        [
            ("send", "omitted"),
            ("send", "none"),
            ("send", "override"),
            ("recv", "omitted"),
            ("recv", "none"),
            ("recv", "override"),
        ]
    )
    def test_stalled_peer(self, direction: str, mode: str) -> None:
        short_timeout = timedelta(milliseconds=100)
        transport = PGTransport[dict[str, object]](
            self.pgs[0],
            timeout=timedelta(seconds=10) if mode == "override" else short_timeout,
            device=torch.device("cpu"),
        )
        kwargs = (
            {}
            if mode == "omitted"
            else {"timeout": short_timeout if mode == "override" else None}
        )
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, TIMEOUT_REGEX):
            if direction == "send":
                transport.send_checkpoint([1], 1, {"tensor": torch.arange(4)}, **kwargs)
            else:
                transport.recv_checkpoint(1, "<n/a>", 1, **kwargs)
        # Distinguish the transport deadline from the ten-second PG timeout.
        self.assertLess(time.monotonic() - start, 5)

    @parameterized.expand([(False, False), (False, True), (True, False), (True, True)])
    def test_default_timeout_roundtrip(self, inplace: bool, tensors: bool) -> None:
        expected: dict[str, object] = {"step": 1}
        destination: dict[str, object] = {}
        if tensors:
            expected["tensor"] = torch.arange(4)
            destination["tensor"] = torch.zeros(4, dtype=torch.int64)
        sender = PGTransport[dict[str, object]](
            self.pgs[0], timeout=timedelta(seconds=5), device=torch.device("cpu")
        )
        receiver = PGTransport[dict[str, object]](
            self.pgs[1],
            timeout=timedelta(seconds=5),
            device=torch.device("cpu"),
            state_dict=(lambda: destination) if inplace else None,
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            sent = executor.submit(sender.send_checkpoint, [1], 1, expected)
            got = receiver.recv_checkpoint(0, sender.metadata(), 1, timeout=None)
            sent.result(timeout=10)
        assertStateDictEqual(self, got, expected)
        if tensors and inplace:
            torch.testing.assert_close(destination["tensor"], expected["tensor"])

    @parameterized.expand([("send", 0), ("send", 5), ("recv", 0), ("recv", 5)])
    def test_per_call_timeout_precedence(self, first: str, seconds: int) -> None:
        transports: list[PGTransport[dict[str, object]]] = [
            PGTransport[dict[str, object]](
                pg, timeout=timedelta(milliseconds=20), device=torch.device("cpu")
            )
            for pg in self.pgs
        ]
        expected: dict[str, object] = {"tensor": torch.arange(4)}

        def send() -> None:
            transports[0].send_checkpoint(
                [1], 1, expected, timeout=timedelta(seconds=seconds)
            )

        def recv() -> dict[str, object]:
            return transports[1].recv_checkpoint(
                0, transports[0].metadata(), 1, timeout=timedelta(seconds=seconds)
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            if first == "send":
                sent = executor.submit(send)
                time.sleep(0.1)
                got = recv()
                sent.result(timeout=10)
            else:
                received = executor.submit(recv)
                time.sleep(0.1)
                send()
                got = received.result(timeout=10)
        assertStateDictEqual(self, got, expected)
