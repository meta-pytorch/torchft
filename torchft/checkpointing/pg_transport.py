# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import pickle
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, cast, Generator, Optional, TypeVar, Union

import torch
from torch.distributed import Work
from torch.distributed.tensor import _DTensorSpec, DTensor
from torch.utils._pytree import (
    KeyPath,
    tree_flatten_with_path,
    tree_unflatten,
    TreeSpec,
)
from torchft.checkpointing.transport import CheckpointTransport
from torchft.process_group import ProcessGroup

logger: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class _TensorMeta:
    """
    This is the metadata for a tensor that is used to transfer checkpoints.
    It contains the shape, the dtype, the storage offset and the stride of the
    tensor.

    This must be pickleable so that it can be sent over the wire.
    """

    shape: torch.Size
    dtype: torch.dtype
    storage_offset: int
    stride: tuple[int, ...]
    nbytes: int


@dataclass
class _DTensorMeta:
    """
    This is the metadata for a DTensor that is used to transfer checkpoints.
    It contains the metadata for the local tensor and the spec of the DTensor.

    This must be pickleable so that it can be sent over the wire.
    """

    local: _TensorMeta
    spec: _DTensorSpec


@dataclass
class _StateDictMeta:
    """
    This is the metadata for a state dict that is used to transfer checkpoints.
    It contains the step, the pytree spec of the state dict and the metadata for
    each tensor in the state dict.

    This must be pickleable so that it can be sent over the wire.

    Args:
        step: the step of the checkpoint to verify consistency
        treespec: the pytree spec of the state dict
        paths: the path of each leaf in the state dict
        non_tensor_leaves: the metadata for each tensor in the state dict and any
            non-tensor leaves in the state dict
    """

    step: int
    treespec: TreeSpec
    paths: list[KeyPath]
    non_tensor_leaves: list[Union[object, _TensorMeta, _DTensorMeta]]


@contextmanager
def _timeit(name: str) -> Generator[None, None, None]:
    start = time.perf_counter()
    yield
    dur = time.perf_counter() - start
    logger.info(f"{name} took {dur}s")


def _prepare_tensor(tensor: torch.Tensor) -> tuple[torch.Tensor, _TensorMeta]:
    return (
        _cast_tensor(tensor, torch.uint8),
        _TensorMeta(
            shape=tensor.shape,
            dtype=tensor.dtype,
            storage_offset=cast(int, tensor.storage_offset()),
            stride=tensor.stride(),
            nbytes=tensor.untyped_storage().nbytes(),
        ),
    )


def _prepare_state_dict(
    state_dict: object,
    step: int,
    device: torch.device,
) -> tuple[_StateDictMeta, list[torch.Tensor]]:
    leaves: list[tuple[KeyPath, object]]
    leaves, treespec = tree_flatten_with_path(state_dict)

    paths: list[KeyPath] = []
    non_tensor_leaves: list[Union[object, _TensorMeta, _DTensorMeta]] = []
    tensors: list[torch.Tensor] = []
    for key_path, v in leaves:
        paths.append(key_path)

        if isinstance(v, DTensor):
            tensor, tensor_meta = _prepare_tensor(v._local_tensor)

            tensors.append(tensor)

            non_tensor_leaves.append(
                _DTensorMeta(
                    local=tensor_meta,
                    spec=v._spec,
                )
            )
        elif isinstance(v, torch.Tensor):
            tensor, tensor_meta = _prepare_tensor(v)
            tensors.append(tensor)
            non_tensor_leaves.append(tensor_meta)
        else:
            non_tensor_leaves.append(v)

    return (
        _StateDictMeta(
            step=step,
            treespec=treespec,
            paths=paths,
            non_tensor_leaves=non_tensor_leaves,
        ),
        tensors,
    )


def _cast_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    Casts the underlying storage to a tensor of the given dtype.

    The returned tensor will be of size ``storage.nbytes``.

    This works for all datatypes and supports strided/offset tensors with the
    caveat that the cast tensor may be larger than the original tensor due to
    the differences in striding.
    """
    assert type(tensor) in (
        torch.Tensor,
        torch.nn.Parameter,
    ), f"can only cast tensors or parameters not {type(tensor)}"
    storage = tensor.untyped_storage()
    # set_ rather than torch.tensor(storage): not every device backend can
    # build a tensor from a storage object.
    ret = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage)
    if dtype != torch.uint8:
        ret = ret.view(dtype)
    assert ret.untyped_storage().data_ptr() == storage.data_ptr(), (
        "storage should be the same"
    )
    return ret


class PGTransport(CheckpointTransport[T]):
    """
    This is a checkpoint transport that uses the process group to transfer checkpoints.
    This allows for fast recovery of workers by fetching the current weights
    from an existing worker.

    Args:
        pg: the process group to use for communication
        timeout: the default timeout for each communication wait. An explicit
            timeout passed to send_checkpoint or recv_checkpoint overrides this
            value. This is not a deadline for the entire checkpoint transfer and
            does not change the process group's own timeout.
        device: the device to use for tensors
        state_dict: if specified this function will be called to do an inplace
            receive into the returned state_dict. This is much faster than
            having to allocate new tensors and transferring them to the CPU.
        chunked_live_recv: opt in to the chunked receiver for a live
            ``state_dict`` target. Fresh device buffers are used and each chunk
            is D2D-copied into the live tensors as it arrives. This is for
            backends that reject receiving into allocator-unsafe live storage.
        gpu_resident_recv: opt in to keeping non-live received tensors on the
            device. The default is to offload them to CPU so the peak GPU
            footprint stays bounded by roughly two chunks.
    """

    def __init__(
        self,
        pg: ProcessGroup,
        timeout: timedelta,
        device: torch.device,
        state_dict: Optional[Callable[[], object]] = None,
        *,
        chunked_live_recv: bool = False,
        gpu_resident_recv: bool = False,
    ) -> None:
        self._work: list[Work] = []
        self._pg = pg
        self._timeout = timeout
        self._device = device
        self._state_dict = state_dict
        self._chunked_live_recv = chunked_live_recv
        self._gpu_resident_recv = gpu_resident_recv

    def metadata(self) -> str:
        return "<n/a>"

    def disallow_checkpoint(self) -> None:
        pass

    @staticmethod
    def _recv_chunk_bytes() -> int:
        """Chunk size for the batched receiver (default 128MB, 1MB..16GB)."""
        chunk_bytes = int(
            os.environ.get("TORCHFT_RECV_CHUNK_BYTES", str(128 * 1024 * 1024))
        )
        if not (1024 * 1024) <= chunk_bytes <= (16 * 1024 * 1024 * 1024):
            raise ValueError(
                f"TORCHFT_RECV_CHUNK_BYTES must be in [1MB, 16GB], got {chunk_bytes}"
            )
        return chunk_bytes

    def send_checkpoint(
        self,
        dst_ranks: list[int],
        step: int,
        state_dict: T,
        timeout: Optional[timedelta] = None,
    ) -> None:
        """Send a checkpoint, using the constructor timeout if timeout is None."""
        wait_timeout: timedelta = self._timeout if timeout is None else timeout

        with _timeit("preparing state_dict"):
            meta, tensors = _prepare_state_dict(state_dict, step, device=self._device)

        work = []

        with _timeit("send pickle"):
            buf = pickle.dumps(meta)
            len_t = torch.tensor([len(buf)], dtype=torch.int64, device=self._device)
            buf_t = torch.frombuffer(buf, dtype=torch.uint8).to(self._device)
            for dst_rank in dst_ranks:
                work.append(self._pg.send([len_t], dst_rank, tag=1))
                work.append(self._pg.send([buf_t], dst_rank, tag=2))

        with _timeit("send tensors"):
            for i, t in enumerate(tensors):
                original_device = t.device
                t = t.to(self._device)
                for dst_rank in dst_ranks:
                    work.append(self._pg.send([t], dst_rank, tag=3 + i))

                # if we did a copy we should wait for the work to complete so we
                # can free the memory to avoid OOMs
                if original_device == torch.device("cpu"):
                    for w in work:
                        w.wait(wait_timeout)
                    work = []

            for w in work:
                w.wait(wait_timeout)

    @staticmethod
    def _validate_live_leaves(
        meta: _StateDictMeta,
        tensor_metas: list[tuple],
        live_leaves: dict[KeyPath, object],
    ) -> None:
        """Validate all live targets before posting any irecv or mutating state."""
        for pos, m, _, _ in tensor_metas:
            target = live_leaves.get(meta.paths[pos])
            if not isinstance(target, torch.Tensor):
                continue
            local = target.to_local() if isinstance(target, DTensor) else target
            if local.dtype != m.dtype:
                raise ValueError(
                    f"live checkpoint tensor dtype mismatch at {meta.paths[pos]}: "
                    f"received {m.dtype}, live {local.dtype}"
                )
            if local.shape != m.shape:
                raise ValueError(
                    f"live checkpoint tensor shape mismatch at {meta.paths[pos]}: "
                    f"received {tuple(m.shape)}, live {tuple(local.shape)}"
                )

    def _validate_inplace_storage(
        self,
        meta: _StateDictMeta,
        tensor_metas: list[tuple],
        live_leaves: dict[KeyPath, object],
    ) -> None:
        for pos, m, _, _ in tensor_metas:
            target = live_leaves.get(meta.paths[pos])
            local = target.to_local() if isinstance(target, DTensor) else target
            if (
                isinstance(local, torch.Tensor)
                and local.device.type == self._device.type
            ):
                if local.untyped_storage().nbytes() != m.nbytes:
                    raise ValueError(
                        f"inplace tensor storage size mismatch at {meta.paths[pos]}: "
                        f"received {m.nbytes}, live {local.untyped_storage().nbytes()}"
                    )
                if tuple(local.stride()) != m.stride:
                    raise ValueError(
                        f"inplace tensor stride mismatch at {meta.paths[pos]}: "
                        f"received {m.stride}, live {tuple(local.stride())}"
                    )
                if local.storage_offset() != m.storage_offset:
                    raise ValueError(
                        f"inplace tensor storage offset mismatch at "
                        f"{meta.paths[pos]}: received {m.storage_offset}, "
                        f"live {local.storage_offset()}"
                    )

    def _finish_non_live(
        self, base: torch.Tensor, is_dt: bool, spec: Optional[_DTensorSpec]
    ) -> object:
        if self._gpu_resident_recv:
            return DTensor(base, spec, requires_grad=False) if is_dt else base
        cpu_base = base.cpu()
        return DTensor(cpu_base, spec, requires_grad=False) if is_dt else cpu_base

    def _recv_inplace(
        self,
        src_rank: int,
        meta: _StateDictMeta,
        tensor_metas: list[tuple],
        live_leaves: dict[KeyPath, object],
        timeout: timedelta,
    ) -> T:
        # Validate storage sizes before posting any irecv so a mismatch cannot
        # leave dangling receives or partially written live tensors.
        self._validate_inplace_storage(meta, tensor_metas, live_leaves)

        results: list[object] = [None] * len(meta.paths)
        for pos, v in enumerate(meta.non_tensor_leaves):
            if not isinstance(v, (_TensorMeta, _DTensorMeta)):
                results[pos] = v

        inplace_works: list[tuple[Work, int, object]] = []
        fresh_works: list[
            tuple[Work, int, torch.Tensor, _TensorMeta, bool, Optional[_DTensorSpec]]
        ] = []
        seq = 0
        for pos, m, is_dt, spec in tensor_metas:
            target = live_leaves.get(meta.paths[pos])
            local = target.to_local() if isinstance(target, DTensor) else target
            if (
                isinstance(local, torch.Tensor)
                and local.device.type == self._device.type
            ):
                t = _cast_tensor(local, torch.uint8)
                assert t.nbytes == m.nbytes, (
                    "inplace tensor storage must be the same size"
                )
                inplace_works.append(
                    (self._pg.recv([t], src_rank, tag=3 + seq), pos, target)
                )
            else:
                t = torch.empty(m.nbytes, dtype=torch.uint8, device=self._device)
                fresh_works.append(
                    (
                        self._pg.recv([t], src_rank, tag=3 + seq),
                        pos,
                        t,
                        m,
                        is_dt,
                        spec,
                    )
                )
            seq += 1

        for w, pos, target in inplace_works:
            w.wait(timeout)
            results[pos] = target
        for w, pos, t, m, is_dt, spec in fresh_works:
            w.wait(timeout)
            base = torch.as_strided(
                t.view(m.dtype),
                size=m.shape,
                stride=m.stride,
                storage_offset=m.storage_offset,
            )
            results[pos] = self._finish_non_live(base, is_dt, spec)

        return tree_unflatten(results, meta.treespec)

    @staticmethod
    def _wait_deadline(timeout: timedelta) -> Optional[float]:
        seconds = timeout.total_seconds()
        if seconds <= 0:
            # Preserve the existing Work.wait(timedelta(0)) fallback semantics.
            return None
        return time.monotonic() + seconds

    @staticmethod
    def _wait_all(works: list[Work], deadline: Optional[float]) -> None:
        """Wait for all works within one shared monotonic deadline.

        Each work gets only the time remaining until ``deadline`` so a dead peer
        cannot multiply the timeout by the number of works. The first error is
        raised after all waits have been attempted within the deadline.
        """
        first_error: Optional[Exception] = None
        for w in works:
            if deadline is None:
                wait_timeout = timedelta(0)
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if first_error is None:
                        first_error = RuntimeError(
                            "timed out waiting for checkpoint receive works"
                        )
                    break
                wait_timeout = timedelta(seconds=remaining)
            try:
                w.wait(wait_timeout)
            except Exception as e:
                if first_error is None:
                    first_error = e
        if first_error is not None:
            raise first_error

    def _drain_chunk(
        self,
        works: list[Work],
        chunk: list[tuple],
        bufs: list[torch.Tensor],
        results: list[object],
        paths: list[KeyPath],
        live_leaves: dict[KeyPath, object],
        deadline: Optional[float],
    ) -> None:
        self._wait_all(works, deadline)
        for (pos, m, is_dt, spec), t in zip(chunk, bufs, strict=True):
            base = torch.as_strided(
                t.view(m.dtype),
                size=m.shape,
                stride=m.stride,
                storage_offset=m.storage_offset,
            )
            target = live_leaves.get(paths[pos])
            if isinstance(target, torch.Tensor):
                local = target.to_local() if isinstance(target, DTensor) else target
                with torch.no_grad():
                    local.copy_(base)
                # Return the live leaf itself (a DTensor stays a DTensor) so the
                # recovered tree keeps the exact structure the sender exported.
                results[pos] = target
                # The D2D copy above is async; keep this chunk's storage from
                # being reused until the copy has drained on the current stream.
                if t.device.type != "cpu":
                    t.record_stream(torch.accelerator.current_stream())
            else:
                results[pos] = self._finish_non_live(base, is_dt, spec)

    def _recv_chunked(
        self,
        src_rank: int,
        meta: _StateDictMeta,
        tensor_metas: list[tuple],
        live_leaves: dict[KeyPath, object],
        timeout: timedelta,
    ) -> T:
        results: list[object] = [None] * len(meta.paths)
        for pos, v in enumerate(meta.non_tensor_leaves):
            if not isinstance(v, (_TensorMeta, _DTensorMeta)):
                results[pos] = v

        chunk_bytes = PGTransport._recv_chunk_bytes()
        chunks: list[list[tuple]] = []
        cur: list[tuple] = []
        cur_bytes = 0
        for item in tensor_metas:
            b = item[1].nbytes
            if cur and cur_bytes + b > chunk_bytes:
                chunks.append(cur)
                cur = []
                cur_bytes = 0
            cur.append(item)
            cur_bytes += b
        if cur:
            chunks.append(cur)

        prev_works: list[Work] = []
        prev_bufs: list[torch.Tensor] = []
        prev_chunk: list[tuple] = []
        seq = 0
        for chunk in chunks:
            bufs: list[torch.Tensor] = []
            works: list[Work] = []
            for pos, m, is_dt, spec in chunk:
                t = torch.empty(m.nbytes, dtype=torch.uint8, device=self._device)
                bufs.append(t)
                works.append(self._pg.recv([t], src_rank, tag=3 + seq))
                seq += 1
            if prev_works:
                deadline = self._wait_deadline(timeout)
                try:
                    self._drain_chunk(
                        prev_works,
                        prev_chunk,
                        prev_bufs,
                        results,
                        meta.paths,
                        live_leaves,
                        deadline,
                    )
                except Exception:
                    # The lookahead chunk's irecvs were already posted. Wait
                    # for them while their buffers are still alive, sharing the
                    # failed drain's deadline so cleanup cannot extend a dead
                    # peer's timeout.
                    try:
                        self._wait_all(works, deadline)
                    except Exception:
                        logger.warning(
                            "failed to drain lookahead chunk during cleanup",
                            exc_info=True,
                        )
                    raise
            prev_works, prev_bufs, prev_chunk = works, bufs, chunk
        if prev_works:
            deadline = self._wait_deadline(timeout)
            self._drain_chunk(
                prev_works,
                prev_chunk,
                prev_bufs,
                results,
                meta.paths,
                live_leaves,
                deadline,
            )

        return tree_unflatten(results, meta.treespec)

    def recv_checkpoint(
        self,
        src_rank: int,
        metadata: str,
        step: int,
        timeout: Optional[timedelta] = None,
    ) -> T:
        """Receive a checkpoint, using the constructor timeout if timeout is None."""
        wait_timeout: timedelta = self._timeout if timeout is None else timeout

        # The constructor's state_dict= contract is a true in-place receive by
        # default. chunked_live_recv=True opts into fresh device buffers plus a
        # per-chunk D2D copy, for backends that reject receiving into live
        # storage. Without a live target the chunked receiver offloads each
        # chunk to CPU (unless gpu_resident_recv is enabled) so the peak GPU
        # footprint is roughly two chunks rather than the whole state dict.
        live_target = self._state_dict() if self._state_dict else None
        live_leaves: dict[KeyPath, object] = (
            dict(tree_flatten_with_path(live_target)[0])
            if live_target is not None
            else {}
        )

        len_t = torch.zeros(1, dtype=torch.int64, device=self._device)
        self._pg.recv([len_t], src_rank, tag=1).wait(wait_timeout)
        length = cast(int, len_t.item())

        assert length > 0, f"invalid metadata length {length=}"

        buf = torch.empty(length, dtype=torch.uint8, device=self._device)
        self._pg.recv([buf], src_rank, tag=2).wait(wait_timeout)

        meta: _StateDictMeta = pickle.loads(buf.cpu().numpy().tobytes())
        assert meta.step == step

        tensor_metas: list[tuple] = []  # (pos, m, is_dt, spec) in tag order
        for pos, v in enumerate(meta.non_tensor_leaves):
            if isinstance(v, _DTensorMeta):
                tensor_metas.append((pos, v.local, True, v.spec))
            elif isinstance(v, _TensorMeta):
                tensor_metas.append((pos, v, False, None))

        # Validate every live target before posting any irecv or mutating state.
        self._validate_live_leaves(meta, tensor_metas, live_leaves)

        if live_target is not None and not self._chunked_live_recv:
            return self._recv_inplace(
                src_rank, meta, tensor_metas, live_leaves, wait_timeout
            )
        return self._recv_chunked(
            src_rank, meta, tensor_metas, live_leaves, wait_timeout
        )
