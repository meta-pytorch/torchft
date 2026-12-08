# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
A checkpoint transport that moves state with one-sided reads from
``torch.distributed._transport`` (NIXL by default).

The source registers its state tensors with the transport and sends their
remote descriptors, with the pickled state-dict layout, over the process group.
The recovering replica registers its own tensors (in place when ``state_dict``
is given), reads every tensor straight from the source's memory as one batch,
and sends an acknowledgement so the source can release the state dict. Tensor
bytes never pass through the process group, and device tensors are not staged
on the host.
"""

import logging
import pickle
from datetime import timedelta
from typing import Any, Callable, cast, Optional, TypeVar

import torch
from torch.distributed.tensor import DTensor
from torch.utils._pytree import KeyPath, tree_flatten_with_path, tree_unflatten

from torchft.checkpointing.pg_transport import (
    _cast_tensor,
    _DTensorMeta,
    _prepare_state_dict,
    _StateDictMeta,
    _TensorMeta,
    _timeit,
)
from torchft.checkpointing.transport import CheckpointTransport
from torchft.process_group import ProcessGroup

logger: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")

_TAG_LEN = 1
_TAG_INFO = 2
_TAG_ACK = 3


def _remote_buffer_cls(backend: str) -> Any:
    if backend == "nixl":
        from torch.distributed._transport.nixl import NIXLRemoteBuffer

        return NIXLRemoteBuffer
    if backend == "mooncake":
        from torch.distributed._transport.mooncake import MooncakeRemoteBuffer

        return MooncakeRemoteBuffer
    raise ValueError(
        f"unknown remote buffer type for transport {backend!r}; pass remote_buffer_cls"
    )


def _synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize(device)


class DistTransport(CheckpointTransport[T]):
    """
    Heal a recovering replica by reading the source's state with a one-sided
    transport from ``torch.distributed._transport``.

    The process group carries only small control messages (descriptors and
    acknowledgements); the state moves with the transport, device to device
    when the backend supports it (for example NIXL over UCX on CUDA, or over
    LIBFABRIC/EFA on AWS Neuron).

    Source tensors stay registered after a send so later heals reuse the
    registration; some backends (NIXL LIBFABRIC) cannot replace a registration a
    peer already holds.

    Args:
        pg: process group for control messages (send/recv on ``control_device``)
        timeout: default timeout for sends and receives
        device: device of received tensors that are not received in place
        state_dict: if specified this function will be called to do an in-place
            receive into the returned state_dict's tensors.
        backend: ``torch.distributed._transport`` backend name
        control_device: device for control messages; defaults to ``device``.
            Use ``cpu`` with a Gloo process group.
        remote_buffer_cls: the backend's remote buffer class, for backends other
            than ``nixl`` and ``mooncake``
        transport_options: keyword arguments for ``new_transport`` (for NIXL,
            for example ``plugin="LIBFABRIC"``)
    """

    def __init__(
        self,
        pg: ProcessGroup,
        timeout: timedelta,
        device: torch.device,
        state_dict: Optional[Callable[[], object]] = None,
        backend: str = "nixl",
        control_device: Optional[torch.device] = None,
        remote_buffer_cls: Optional[Any] = None,
        transport_options: Optional[dict[str, Any]] = None,
    ) -> None:
        from torch.distributed._transport import new_transport

        self._pg = pg
        self._timeout = timeout
        self._device = device
        self._control_device: torch.device = control_device or device
        self._state_dict = state_dict
        self._remote_buffer_cls: Any = remote_buffer_cls or _remote_buffer_cls(
            backend
        )
        # Created here, on the caller's thread, so a recovering replica does not
        # pay for (or race) backend initialization inside the quorum.
        self._transport: Any = new_transport(backend, **(transport_options or {}))
        self._url: bytes = self._transport.bind()

    def metadata(self) -> str:
        return "<n/a>"

    def disallow_checkpoint(self) -> None:
        pass

    def _send_bytes(self, data: bytes, dst_rank: int) -> None:
        len_t = torch.tensor([len(data)], dtype=torch.int64, device=self._control_device)
        buf_t = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(
            self._control_device
        )
        self._pg.send([len_t], dst_rank, tag=_TAG_LEN).wait(self._timeout)
        self._pg.send([buf_t], dst_rank, tag=_TAG_INFO).wait(self._timeout)

    def _recv_bytes(self, src_rank: int, timeout: timedelta) -> bytes:
        len_t = torch.zeros(1, dtype=torch.int64, device=self._control_device)
        self._pg.recv([len_t], src_rank, tag=_TAG_LEN).wait(timeout)
        length = cast(int, len_t.item())
        assert length > 0, f"invalid metadata length {length=}"
        buf = torch.empty(length, dtype=torch.uint8, device=self._control_device)
        self._pg.recv([buf], src_rank, tag=_TAG_INFO).wait(timeout)
        return buf.cpu().numpy().tobytes()

    def send_checkpoint(
        self, dst_ranks: list[int], step: int, state_dict: T, timeout: timedelta
    ) -> None:
        with _timeit("preparing state_dict"):
            meta, tensors = _prepare_state_dict(state_dict, step, device=self._device)
            # Pending device writes (the optimizer step) must land before peers read.
            for device in {t.device for t in tensors}:
                _synchronize(device)
            # register_memory returns the existing registration for a tensor it
            # already holds, so repeated heals of the same state register once.
            buffers = [
                self._transport.register_memory(t).to_remote_buffer().serialize()
                if t.nbytes > 0
                else None
                for t in tensors
            ]
            info = pickle.dumps((meta, self._url, buffers))

        with _timeit("send descriptors"):
            for dst_rank in dst_ranks:
                self._send_bytes(info, dst_rank)

        with _timeit("wait for readers"):
            failed = []
            for dst_rank in dst_ranks:
                ack = torch.zeros(1, dtype=torch.int64, device=self._control_device)
                self._pg.recv([ack], dst_rank, tag=_TAG_ACK).wait(timeout)
                if ack.item() != 0:
                    failed.append(dst_rank)
            if failed:
                raise RuntimeError(f"checkpoint read failed on ranks {failed}")

    def recv_checkpoint(
        self, src_rank: int, metadata: str, step: int, timeout: timedelta
    ) -> T:
        state_dict = self._state_dict() if self._state_dict else {}
        dst_tensors: dict[KeyPath, object] = dict(tree_flatten_with_path(state_dict)[0])

        meta, url, buffers = pickle.loads(self._recv_bytes(src_rank, timeout))
        meta = cast(_StateDictMeta, meta)
        assert meta.step == step, f"got step {meta.step}, expected {step}"

        status = 1
        temporary = []
        try:
            self._transport.connect(url, timeout=timeout.total_seconds())

            reads = []
            copies: list[tuple[int, torch.Tensor]] = []
            i = 0

            def recv(path: KeyPath, v: _TensorMeta) -> torch.Tensor:
                nonlocal i
                inplace = dst_tensors.get(path)
                if isinstance(inplace, DTensor):
                    inplace = inplace._local_tensor
                if (
                    isinstance(inplace, torch.Tensor)
                    and inplace.device.type == self._device.type
                ):
                    t = _cast_tensor(inplace, torch.uint8)
                    assert t.nbytes == v.nbytes, (
                        "inplace tensor storage must be the same size"
                    )
                else:
                    t = torch.empty(v.nbytes, dtype=torch.uint8, device=self._device)
                    inplace = None
                buffer = buffers[i]
                i += 1
                if buffer is not None:
                    memory = self._transport.register_memory(t)
                    if inplace is None:
                        temporary.append(memory)
                    reads.append(
                        (
                            memory.to_mutable_view(),
                            self._remote_buffer_cls.deserialize(buffer),
                        )
                    )
                out = torch.as_strided(
                    t.view(v.dtype),
                    size=v.shape,
                    stride=v.stride,
                    storage_offset=v.storage_offset,
                )
                if inplace is None and self._device.type != "cpu":
                    # Like PGTransport: not-in-place state goes to the host.
                    copies.append((len(values), out))
                return out

            values: list[object] = []
            for path, v in zip(meta.paths, meta.non_tensor_leaves):
                if isinstance(v, _TensorMeta):
                    values.append(recv(path, v))
                elif isinstance(v, _DTensorMeta):
                    values.append(
                        DTensor(recv(path, v.local), v.spec, requires_grad=False)
                    )
                else:
                    values.append(v)

            with _timeit("read tensors"):
                if reads:
                    self._transport.read_batch(
                        reads, timeout=timeout.total_seconds()
                    )
                _synchronize(self._device)
            for index, out in copies:
                value = values[index]
                if isinstance(value, DTensor):
                    values[index] = DTensor(
                        out.cpu(), value._spec, requires_grad=False
                    )
                else:
                    values[index] = out.cpu()
            status = 0
        finally:
            for memory in temporary:
                self._transport.unregister_memory(memory)
            # Release the source either way.
            ack = torch.tensor([status], dtype=torch.int64, device=self._control_device)
            self._pg.send([ack], src_rank, tag=_TAG_ACK).wait(timeout)

        return tree_unflatten(values, meta.treespec)

    def shutdown(self, wait: bool = True) -> None:
        self._transport.close()
