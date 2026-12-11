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
    assert type(tensor) is torch.Tensor, (
        f"can only cast standard tensors not {type(tensor)}"
    )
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
    """

    def __init__(
        self,
        pg: ProcessGroup,
        timeout: timedelta,
        device: torch.device,
        state_dict: Optional[Callable[[], object]] = None,
    ) -> None:
        self._work: list[Work] = []
        self._pg = pg
        self._timeout = timeout
        self._device = device
        self._state_dict = state_dict
        # Live receive target for the chunked receiver: when set (see
        # set_live_state_dict), each received chunk is D2D-copied into these
        # live tensors as it arrives instead of staging the whole state in
        # device buffers. Kept in a separate slot from ``_state_dict`` because
        # the two paths have different semantics (inplace recv vs. live apply).
        self._live_state_dict: Optional[Callable[[], object]] = None

    def metadata(self) -> str:
        return "<n/a>"

    def disallow_checkpoint(self) -> None:
        pass

    def set_live_state_dict(self, state_dict: Callable[[], object]) -> None:
        """
        Provide a live receive target so each received chunk is copied into the
        live tensors as soon as it arrives (see ``_drain_chunk``).

        The returned tree must be structurally identical to the state dict the
        sender exports (same KeyPaths). This is optional: when it is not set,
        received chunks are returned as fresh device buffers and the caller
        copies them into the live tensors during apply.
        """
        self._live_state_dict = state_dict

    @staticmethod
    def _recv_chunk_bytes() -> int:
        """Chunk size for the batched receiver (bounded by 1MB..16GB)."""
        chunk_bytes = int(os.environ.get("TORCHFT_RECV_CHUNK_BYTES", str(1000 * 1024 * 1024)))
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

    def _drain_chunk(
        self,
        works: list[Work],
        chunk: list[tuple],
        bufs: list[torch.Tensor],
        results: list[object],
        paths: list[KeyPath],
        live_leaves: dict[KeyPath, object],
        timeout: timedelta,
    ) -> None:
        for w in works:
            w.wait(timeout)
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
                if base.dtype != local.dtype:
                    raise ValueError(
                        f"live checkpoint tensor dtype mismatch at {paths[pos]}: "
                        f"received {base.dtype}, live {local.dtype}"
                    )
                if base.shape != local.shape:
                    raise ValueError(
                        f"live checkpoint tensor shape mismatch at {paths[pos]}: "
                        f"received {tuple(base.shape)}, live {tuple(local.shape)}"
                    )
                local.copy_(base)
                # Return the live leaf itself (a DTensor stays a DTensor) so the
                # recovered tree keeps the exact structure the sender exported,
                # matching the transport contract for the non-live path.
                results[pos] = target
                # The D2D copy above is async; keep this chunk's storage from
                # being reused until the copy has drained on the current stream.
                # Only relevant on an accelerator (CPU copies are synchronous).
                if t.device.type != "cpu":
                    t.record_stream(torch.accelerator.current_stream())
            else:
                results[pos] = (
                    DTensor(base, spec, requires_grad=False) if is_dt else base
                )

    def recv_checkpoint(
        self,
        src_rank: int,
        metadata: str,
        step: int,
        timeout: Optional[timedelta] = None,
    ) -> T:
        """Receive a checkpoint, using the constructor timeout if timeout is None."""
        wait_timeout: timedelta = self._timeout if timeout is None else timeout

        # If a live state_dict was injected (see set_live_state_dict), each
        # chunk is copied into those live tensors as it arrives instead of
        # staging the whole state in device buffers. The live tree must be
        # structurally identical to the tree the sending manager exported.
        # Honor both entry points: set_live_state_dict() is explicit, while the
        # constructor's state_dict= argument is the pre-existing inplace contract.
        live_provider = self._live_state_dict or self._state_dict
        live_target = live_provider() if live_provider else None
        live_leaves: dict[KeyPath, object] = (
            dict(tree_flatten_with_path(live_target)[0]) if live_target is not None else {}
        )

        len_t = torch.zeros(1, dtype=torch.int64, device=self._device)
        self._pg.recv([len_t], src_rank, tag=1).wait(wait_timeout)
        length = cast(int, len_t.item())

        assert length > 0, f"invalid metadata length {length=}"

        buf = torch.empty(length, dtype=torch.uint8, device=self._device)
        self._pg.recv([buf], src_rank, tag=2).wait(wait_timeout)

        meta: _StateDictMeta = pickle.loads(buf.cpu().numpy().tobytes())
        assert meta.step == step

        # Batch-receive straight into freshly allocated device buffers: post
        # all irecvs for a chunk in one tight loop (a P2P send only completes
        # once its matching irecv is posted, so dense posting lets the sender
        # run at fabric bandwidth), then wait for the recvs and rebuild the
        # tensors. Chunks are bounded by TORCHFT_RECV_CHUNK_BYTES (default
        # 1GB) so the peak device footprint is ~2 chunks instead of the whole
        # state, and a lookahead chunk is posted before the previous one is
        # waited so the sender never stalls across chunk boundaries. Buffers
        # stay on device (no .cpu() D2H round-trip); when live tensors are
        # available they are D2D-copied per chunk (freeing each buffer right
        # after), otherwise the caller copies them into the live tensors with a
        # fast D2D copy during apply. Inplace recv into live training tensors
        # is NOT used: some backends reject receiving into allocator-unsafe
        # (live) storage, so fresh buffers (alloc-serial) are the safe fast
        # path.
        chunk_bytes = PGTransport._recv_chunk_bytes()
        results: list[object] = [None] * len(meta.paths)
        tensor_metas: list[tuple] = []  # (pos, m, is_dt, spec) in tag order
        for pos, v in enumerate(meta.non_tensor_leaves):
            if isinstance(v, _DTensorMeta):
                tensor_metas.append((pos, v.local, True, v.spec))
            elif isinstance(v, _TensorMeta):
                tensor_metas.append((pos, v, False, None))
            else:
                results[pos] = v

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
                self._drain_chunk(
                    prev_works,
                    prev_chunk,
                    prev_bufs,
                    results,
                    meta.paths,
                    live_leaves,
                    wait_timeout,
                )
            prev_works, prev_bufs, prev_chunk = works, bufs, chunk
        if prev_works:
            self._drain_chunk(
                prev_works,
                prev_chunk,
                prev_bufs,
                results,
                meta.paths,
                live_leaves,
                wait_timeout,
            )

        return tree_unflatten(results, meta.treespec)
