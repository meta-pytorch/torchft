# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
A checkpoint transport that moves state with one-sided reads from
``torch.distributed._transport``. It does not use the process group.

The source registers its state storages and a small *mailbox* with the
transport. ``metadata()`` carries the source's connection bytes and the
mailbox's remote descriptor. To send step ``N``, the source writes a header
(the state-dict layout and one remote descriptor per storage, saved with
``torch.save``) into a registered buffer and publishes that buffer's descriptor
in the mailbox.

The recovering replica connects to the source, reads the mailbox until it shows
step ``N``, reads and validates the header (``weights_only`` load), reads every
storage straight from the source's memory as one batch (in place when
``state_dict`` is given, else into host memory), and reports ``done`` or
``failed`` with a transport notification. The source returns once every reader
has reported, and raises if any failed.
"""

import base64
import io
import json
import logging
import struct
import time
import zlib
from datetime import timedelta
from typing import Any, Callable, cast, Optional, TypeVar

import torch
from torch.distributed.tensor import DTensor
from torch.utils._pytree import (
    KeyPath,
    tree_flatten,
    tree_flatten_with_path,
    tree_unflatten,
)
from torchft.checkpointing.http_transport import _unflatten_skeleton
from torchft.checkpointing.pg_transport import _cast_tensor, _timeit
from torchft.checkpointing.transport import CheckpointTransport

logger: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")

_VERSION = 1
_MAGIC = 0x54465444  # "TFTD"
# magic, version, step, header length, descriptor length, crc32
_MAILBOX_FMT = "<IIqQII"
_MAILBOX_HEAD: int = struct.calcsize(_MAILBOX_FMT)
_NOTIFY_PREFIX = b"torchft-dist:"
_POLL_S = 0.01

StorageKey = tuple[int, int, str]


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


def _synchronize(devices: set[torch.device]) -> None:
    for device in devices:
        if device.type != "cpu":
            torch.accelerator.synchronize(device)


def _storage_key(t: torch.Tensor) -> StorageKey:
    storage = t.untyped_storage()
    return (storage.data_ptr(), storage.nbytes(), str(t.device))


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("checkpoint transfer timed out")
    return remaining


def _notification(kind: str, step: int, detail: str = "") -> bytes:
    return _NOTIFY_PREFIX + f"{kind}:{step}:{detail}".encode()[:200]


def _parse_notification(payload: bytes) -> Optional[tuple[str, int, str]]:
    if not payload.startswith(_NOTIFY_PREFIX):
        return None
    try:
        kind, step, detail = payload[len(_NOTIFY_PREFIX) :].decode().split(":", 2)
        return kind, int(step), detail
    except ValueError:
        return None


def _check_header(header: object, step: int) -> dict[str, Any]:
    """Validate a header loaded from a peer; raise ``ValueError`` if malformed."""
    if not isinstance(header, dict) or header.get("version") != _VERSION:
        raise ValueError("invalid checkpoint header")
    if header.get("step") != step:
        raise ValueError(
            f"checkpoint header is for step {header.get('step')}, expected {step}"
        )
    storages, leaves = header.get("storages"), header.get("leaves")
    if not isinstance(storages, list) or not isinstance(leaves, list):
        raise ValueError("invalid checkpoint header")
    for s in storages:
        if not (
            isinstance(s, tuple)
            and len(s) == 2
            and type(s[0]) is int
            and s[0] >= 0
            and (isinstance(s[1], bytes) or (s[1] is None and s[0] == 0))
        ):
            raise ValueError("invalid checkpoint storage entry")
    for leaf in leaves:
        if not isinstance(leaf, tuple) or not leaf:
            raise ValueError("invalid checkpoint leaf")
        if leaf[0] == "value" and len(leaf) == 2:
            continue
        if leaf[0] not in ("tensor", "dtensor") or len(leaf) != (
            2 if leaf[0] == "tensor" else 3
        ):
            raise ValueError("invalid checkpoint leaf")
        meta = leaf[-1]
        if not (
            isinstance(meta, tuple)
            and len(meta) == 5
            and isinstance(meta[0], list)
            and isinstance(meta[1], torch.dtype)
            and type(meta[2]) is int
            and isinstance(meta[3], list)
            and type(meta[4]) is int
            and 0 <= meta[4] < len(storages)
        ):
            raise ValueError("invalid checkpoint tensor metadata")
    return header


class _StepMismatch(RuntimeError):
    def __init__(self, source_step: int, step: int) -> None:
        super().__init__(f"source is at step {source_step}, expected {step}")
        self.source_step = source_step


class DistTransport(CheckpointTransport[T]):
    """
    Heal a recovering replica by reading the source's state with a one-sided
    transport from ``torch.distributed._transport``.

    No process group is used: connection bytes and the mailbox descriptor
    travel in ``metadata()``, and readers report completion with transport
    notifications. State moves device to device when the backend supports it
    (for example NIXL over UCX on CUDA, or over LIBFABRIC/EFA on AWS Neuron).

    Source storages stay registered across sends while they are in the sent
    state dict, so repeated heals reuse the registration (some backends, such as
    NIXL LIBFABRIC, cannot replace a registration a peer already holds).
    Storages that leave the state dict are unregistered at the next send, so
    state-dict tensors should keep stable storages across heals.

    Args:
        backend: ``torch.distributed._transport`` backend name, e.g. ``"nixl"``
        timeout: default timeout, also used to close the transport
        device: device type of tensors received in place
        state_dict: if specified this function will be called to do an in-place
            receive into the returned state_dict's tensors; other tensors are
            received into host memory.
        weights_only: load received headers with ``weights_only=True``.
        remote_buffer_cls: the backend's remote buffer class, for backends other
            than ``nixl`` and ``mooncake``
        transport_options: keyword arguments for ``new_transport`` (for NIXL,
            for example ``plugin="LIBFABRIC"``)
        mailbox_bytes: size of the registered mailbox (holds one descriptor)
    """

    def __init__(
        self,
        backend: str,
        timeout: timedelta,
        device: torch.device,
        state_dict: Optional[Callable[[], object]] = None,
        *,
        weights_only: bool = True,
        remote_buffer_cls: Optional[Any] = None,
        transport_options: Optional[dict[str, Any]] = None,
        mailbox_bytes: int = 64 << 10,
    ) -> None:
        self._backend: str = backend.lower()
        self._timeout = timeout
        self._device = device
        self._state_dict = state_dict
        self._weights_only = weights_only
        self._remote_buffer_cls: Any = remote_buffer_cls or _remote_buffer_cls(
            self._backend
        )
        self._transport_options: dict[str, Any] = dict(transport_options or {})
        self._mailbox: torch.Tensor = torch.zeros(mailbox_bytes, dtype=torch.uint8)
        self._transport: Any = None
        self._open()

    def _open(self) -> None:
        """Create the endpoint and register the mailbox (on the caller's thread)."""
        from torch.distributed._transport import new_transport

        transport = new_transport(self._backend, **self._transport_options)
        try:
            mailbox = transport.register_memory(self._mailbox)
            self._metadata: str = base64.b64encode(
                json.dumps(
                    {
                        "version": _VERSION,
                        "url": base64.b64encode(transport.bind()).decode(),
                        "mailbox": base64.b64encode(
                            mailbox.to_remote_buffer().serialize()
                        ).decode(),
                        "mailbox_bytes": self._mailbox.numel(),
                    }
                ).encode()
            ).decode()
        except BaseException:
            transport.close()
            raise
        self._transport = transport
        self._header: Optional[torch.Tensor] = None
        self._header_memory: Any = None
        # storage key -> (registered uint8 tensor, memory)
        self._source_registrations: dict[StorageKey, tuple[torch.Tensor, Any]] = {}
        self._inplace_registrations: dict[StorageKey, tuple[torch.Tensor, Any]] = {}
        self._notifications: list[Any] = []

    def _reset(self) -> None:
        """Drop the endpoint after a transfer that may still be running.

        Closing waits for or cancels pending transfers, so local buffers are not
        released under DMA. A new endpoint (new metadata) replaces it.
        """
        old, self._transport = self._transport, None
        try:
            old.close(timeout=self._timeout.total_seconds())
        except Exception as e:  # keep the caller's original error
            logger.warning("DistTransport: closing the transport failed: %s", e)
        self._open()

    def metadata(self) -> str:
        return self._metadata

    def disallow_checkpoint(self) -> None:
        pass

    # Source

    def _register_sources(self, storages: list[torch.Tensor]) -> list[Any]:
        keys = [_storage_key(t) for t in storages]
        # Every earlier send has returned, so storages that left the state dict
        # can be released.
        for key in set(self._source_registrations) - set(keys):
            _, memory = self._source_registrations.pop(key)
            try:
                self._transport.unregister_memory(memory)
            except RuntimeError as e:
                logger.warning("DistTransport: kept a registration: %s", e)
        memories = []
        for key, t in zip(keys, storages):
            if key not in self._source_registrations:
                self._source_registrations[key] = (
                    t,
                    self._transport.register_memory(t),
                )
            memories.append(self._source_registrations[key][1])
        return memories

    def _publish(self, step: int, header: bytes) -> None:
        if self._header is None or self._header.numel() < len(header):
            if self._header_memory is not None:
                self._transport.unregister_memory(self._header_memory)
                self._header_memory = None
            self._header = torch.empty(max(len(header), 1 << 20), dtype=torch.uint8)
            self._header_memory = self._transport.register_memory(self._header)
        self._header.numpy()[: len(header)] = memoryview(header)
        desc = self._header_memory.to_remote_buffer().serialize()
        if _MAILBOX_HEAD + len(desc) > self._mailbox.numel():
            raise ValueError(
                f"header descriptor ({len(desc)} B) does not fit the mailbox; "
                "raise mailbox_bytes"
            )
        crc = zlib.crc32(struct.pack("<qQ", step, len(header)) + desc)
        mailbox = self._mailbox.numpy()
        mailbox[_MAILBOX_HEAD : _MAILBOX_HEAD + len(desc)] = memoryview(desc)
        # The checksum covers the record, so a reader that catches it mid-write
        # retries instead of trusting it.
        mailbox[:_MAILBOX_HEAD] = memoryview(
            struct.pack(
                _MAILBOX_FMT, _MAGIC, _VERSION, step, len(header), len(desc), crc
            )
        )

    def _wait_reports(self, step: int, count: int, deadline: float) -> None:
        """Wait until ``count`` readers of ``step`` reported; raise if any failed."""
        done: set[str] = set()
        failed: dict[str, str] = {}
        while len(done) + len(failed) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                missing = count - len(done) - len(failed)
                raise TimeoutError(
                    f"checkpoint step {step}: {missing} of {count} readers did not "
                    f"report (failed: {failed or 'none'})"
                )
            pending, self._notifications = self._notifications, []
            pending += self._transport.wait_notifications(timeout=min(remaining, 0.1))
            for n in pending:
                parsed = _parse_notification(n.payload)
                if parsed is None or parsed[1] < step:
                    continue  # unrelated, or a late report of an earlier step
                if parsed[1] > step:
                    self._notifications.append(n)
                    continue
                kind, _, detail = parsed
                if kind == "done":
                    done.add(n.peer)
                elif kind == "failed":
                    failed[n.peer] = detail
        if failed:
            raise RuntimeError(f"checkpoint step {step} failed on readers: {failed}")

    def send_checkpoint(
        self, dst_ranks: list[int], step: int, state_dict: T, timeout: timedelta
    ) -> None:
        start = time.perf_counter()
        deadline = time.monotonic() + timeout.total_seconds()
        with _timeit("preparing state_dict"):
            leaves, spec = tree_flatten(state_dict)
            index_of: dict[StorageKey, int] = {}
            storages: list[torch.Tensor] = []

            def describe(t: torch.Tensor) -> tuple[Any, ...]:
                key = _storage_key(t)
                if key not in index_of:  # tied tensors share one storage entry
                    index_of[key] = len(storages)
                    storages.append(_cast_tensor(t, torch.uint8))
                return (
                    list(t.shape),
                    t.dtype,
                    int(t.storage_offset()),
                    list(t.stride()),
                    index_of[key],
                )

            header_leaves: list[tuple[Any, ...]] = []
            for v in leaves:
                if isinstance(v, DTensor):
                    header_leaves.append(
                        ("dtensor", v._spec, describe(v._local_tensor))
                    )
                elif isinstance(v, torch.Tensor):
                    header_leaves.append(("tensor", describe(v)))
                else:
                    header_leaves.append(("value", v))
            # Pending device writes (the optimizer step) must land before peers read.
            _synchronize({t.device for t in storages})
            memories = iter(self._register_sources([t for t in storages if t.nbytes]))
            buf = io.BytesIO()
            torch.save(
                {
                    "version": _VERSION,
                    "step": step,
                    # TreeSpec cannot be loaded with weights_only=True: send the
                    # structure with index leaves, as HTTPTransport does.
                    "skeleton": tree_unflatten(list(range(len(leaves))), spec),
                    "leaves": header_leaves,
                    "storages": [
                        (
                            t.nbytes,
                            next(memories).to_remote_buffer().serialize()
                            if t.nbytes
                            # b"" is not weights_only loadable (GLOBAL bytes).
                            else None,
                        )
                        for t in storages
                    ],
                },
                buf,
            )
            self._publish(step, buf.getvalue())

        try:
            with _timeit("wait for readers"):
                self._wait_reports(step, len(dst_ranks), deadline)
        finally:
            self._mailbox[:_MAILBOX_HEAD].zero_()
        logger.info(
            "DistTransport: sent step %d to %d readers: %d storages, %d B in %.2f s",
            step,
            len(dst_ranks),
            len(storages),
            sum(t.nbytes for t in storages),
            time.perf_counter() - start,
        )

    # Receiver

    def _parse_metadata(self, metadata: str) -> tuple[bytes, Any, int]:
        try:
            info = json.loads(base64.b64decode(metadata))
            if info["version"] != _VERSION:
                raise ValueError(f"unsupported version {info['version']}")
            url = base64.b64decode(info["url"])
            mailbox = self._remote_buffer_cls.deserialize(
                base64.b64decode(info["mailbox"])
            )
            size = int(info["mailbox_bytes"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"invalid DistTransport metadata: {e}") from e
        if not _MAILBOX_HEAD <= size <= 64 << 20:
            raise ValueError(f"invalid DistTransport mailbox size {size}")
        return url, mailbox, size

    def _release(self, temporary: list[Any]) -> None:
        try:
            for memory in temporary:
                self._transport.unregister_memory(memory)
        except Exception as e:
            # The backend could not release them (it may still hold the
            # transfer): drop the endpoint rather than reuse it.
            logger.warning("DistTransport: releasing buffers failed: %s", e)
            self._reset()

    def _wait(self, work: Any, deadline: float, temporary: list[Any]) -> None:
        """Wait for ``work``; release ``temporary`` only once nothing is pending."""
        try:
            work.wait(timedelta(seconds=_remaining(deadline)))
        except BaseException:
            if not work.is_completed():
                self._reset()  # DMA may still be writing local memory
            else:
                self._release(temporary)
            raise
        self._release(temporary)

    def _read_into(self, local: torch.Tensor, remote: Any, deadline: float) -> None:
        memory = self._transport.register_memory(local)
        work = self._transport.read(
            memory.to_mutable_view(),
            remote,
            async_op=True,
            timeout=_remaining(deadline),
        )
        self._wait(work, deadline, [memory])

    def _poll_mailbox(
        self, mailbox: Any, size: int, deadline: float
    ) -> Optional[tuple[int, int, bytes]]:
        """Read the mailbox once: (step, header length, descriptor) or None."""
        local = torch.zeros(size, dtype=torch.uint8)
        self._read_into(local, mailbox, deadline)
        raw = local.numpy().tobytes()
        magic, version, got, header_len, desc_len, crc = struct.unpack_from(
            _MAILBOX_FMT, raw
        )
        desc = raw[_MAILBOX_HEAD : _MAILBOX_HEAD + desc_len]
        if (
            magic == _MAGIC
            and version == _VERSION
            and _MAILBOX_HEAD + desc_len <= size
            and crc == zlib.crc32(struct.pack("<qQ", got, header_len) + desc)
        ):
            return got, header_len, desc
        return None  # not published, cleared, or caught mid-write

    def _read_mailbox(
        self, mailbox: Any, size: int, step: int, deadline: float
    ) -> tuple[int, bytes]:
        while True:
            record = self._poll_mailbox(mailbox, size, deadline)
            if record is not None:
                got, header_len, desc = record
                if got == step:
                    return header_len, desc
                if got > step:
                    raise _StepMismatch(got, step)
            time.sleep(min(_POLL_S, _remaining(deadline)))

    def recv_checkpoint(
        self, src_rank: int, metadata: str, step: int, timeout: timedelta
    ) -> T:
        start = time.perf_counter()
        deadline = time.monotonic() + timeout.total_seconds()
        url, mailbox, size = self._parse_metadata(metadata)
        self._transport.connect(url, timeout=_remaining(deadline))
        source = mailbox.peer_id
        try:
            values, nbytes, count = self._receive(mailbox, size, step, deadline)
        except BaseException as e:
            try:  # report, so the source does not wait out its timeout
                self._transport.connect(url, timeout=self._timeout.total_seconds())
                # The source waits on its own step's reports.
                self._transport.send_notification(
                    source,
                    _notification(
                        "failed",
                        e.source_step if isinstance(e, _StepMismatch) else step,
                        type(e).__name__,
                    ),
                )
            except Exception as report_error:
                logger.warning("DistTransport: failure report failed: %s", report_error)
            raise
        try:
            self._transport.send_notification(source, _notification("done", step))
        except Exception as e:  # the state arrived; only the source times out
            logger.warning("DistTransport: completion report failed: %s", e)
        logger.info(
            "DistTransport: received step %d from %d: %d storages, %d B in %.2f s",
            step,
            src_rank,
            count,
            nbytes,
            time.perf_counter() - start,
        )
        return cast(T, values)

    def _receive(
        self, mailbox: Any, size: int, step: int, deadline: float
    ) -> tuple[object, int, int]:
        header_len, desc = self._read_mailbox(mailbox, size, step, deadline)
        header_buffer = self._remote_buffer_cls.deserialize(desc)
        raw = torch.empty(max(header_len, 1), dtype=torch.uint8)
        self._read_into(raw[:header_len], header_buffer[:header_len], deadline)
        header = _check_header(
            torch.load(
                io.BytesIO(raw[:header_len].numpy().tobytes()),
                weights_only=self._weights_only,
            ),
            step,
        )
        storages: list[tuple[int, Optional[bytes]]] = header["storages"]
        leaves: list[tuple[Any, ...]] = header["leaves"]
        structure = _unflatten_skeleton(header["skeleton"], list(range(len(leaves))))
        path_of: dict[int, KeyPath] = {
            cast(int, i): path for path, i in tree_flatten_with_path(structure)[0]
        }
        template = self._state_dict() if self._state_dict else {}
        dst: dict[KeyPath, object] = dict(tree_flatten_with_path(template)[0])

        # local storage key -> (local uint8 tensor, source storage index, in place)
        targets: dict[StorageKey, tuple[torch.Tensor, int, bool]] = {}
        host: dict[int, torch.Tensor] = {}  # out of place: one host copy per storage

        def local_storage(leaf_index: int, index: int) -> torch.Tensor:
            nbytes = storages[index][0]
            inplace = dst.get(path_of[leaf_index])
            if isinstance(inplace, DTensor):
                inplace = inplace._local_tensor
            if isinstance(inplace, torch.Tensor) and (
                inplace.device.type == self._device.type
            ):
                t = _cast_tensor(inplace, torch.uint8)
                if t.nbytes != nbytes:
                    raise ValueError(
                        f"in-place storage is {t.nbytes} B, the source sent {nbytes} B"
                    )
                key = _storage_key(t)
                if key in targets and targets[key][1] != index:
                    raise ValueError(
                        "in-place tensors share storage the source does not"
                    )
                targets[key] = (t, index, True)  # one read per local storage
                return t
            if index not in host:
                host[index] = torch.empty(nbytes, dtype=torch.uint8)
                targets[_storage_key(host[index])] = (host[index], index, False)
            return host[index]

        values: list[object] = []
        for leaf_index, leaf in enumerate(leaves):
            if leaf[0] == "value":
                values.append(leaf[1])
                continue
            shape, dtype, offset, stride, index = leaf[-1]
            out = torch.as_strided(
                local_storage(leaf_index, index).view(dtype),
                size=shape,
                stride=stride,
                storage_offset=offset,
            )
            values.append(
                DTensor(out, leaf[1], requires_grad=False)
                if leaf[0] == "dtensor"
                else out
            )

        reads, temporary = [], []
        for key, (t, index, inplace) in targets.items():
            if t.nbytes == 0:
                continue
            if inplace:
                if key not in self._inplace_registrations:
                    self._inplace_registrations[key] = (
                        t,
                        self._transport.register_memory(t),
                    )
                memory = self._inplace_registrations[key][1]
            else:
                memory = self._transport.register_memory(t)
                temporary.append(memory)
            reads.append(
                (
                    memory.to_mutable_view(),
                    self._remote_buffer_cls.deserialize(
                        cast(bytes, storages[index][1])
                    ),
                )
            )
        devices = {t.device for t, _, _ in targets.values()}
        # Queued device work on the destinations must finish before DMA writes them.
        _synchronize(devices)
        with _timeit("read tensors"):
            if reads:
                try:
                    work = self._transport.read_batch(
                        reads, async_op=True, timeout=_remaining(deadline)
                    )
                except BaseException:
                    # Nothing started (a partly started batch settles first).
                    self._release(temporary)
                    raise
                self._wait(work, deadline, temporary)
            _synchronize(devices)
        # The source clears the mailbox before it returns and the state can
        # change, so a record still published after the reads finished proves
        # they read the state of this step.
        if self._poll_mailbox(mailbox, size, deadline) != (step, header_len, desc):
            raise RuntimeError(
                f"the source stopped serving step {step} during the read"
            )
        return (
            _unflatten_skeleton(header["skeleton"], values),
            sum(t.nbytes for t, _, _ in targets.values()),
            len(reads),
        )

    def shutdown(self, wait: bool = True) -> None:
        if self._transport is not None:
            self._transport.close(timeout=self._timeout.total_seconds() if wait else 0)
