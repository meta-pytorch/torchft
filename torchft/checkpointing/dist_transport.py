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
mailbox's remote descriptor. Every ``send_checkpoint`` is a new *attempt* with
its own generation number (a retry of the same step gets a new one). The source
writes a header (the state-dict layout and one remote descriptor per storage,
saved with ``torch.save``) into a registered buffer and publishes the step, the
generation and that buffer's descriptor in the mailbox.

The recovering replica connects to the source, reads the mailbox until it shows
the step, reads and validates the header (``weights_only`` load), reads every
storage straight from the source's memory as one batch (in place when
``state_dict`` is given, else into host memory), checks that the mailbox still
shows the same attempt, and reports ``done`` or ``failed`` for that attempt with
a transport notification. The source counts the reports of the current attempt
only, returns once every reader has reported, and raises if any failed.
"""

import base64
import io
import json
import logging
import secrets
import struct
import threading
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

_VERSION = 2
_MAGIC = 0x54465444  # "TFTD"
# magic, version, step, generation, header length, descriptor length, crc32
_MAILBOX_FMT = "<IIqQQII"
_MAILBOX_HEAD: int = struct.calcsize(_MAILBOX_FMT)
_NOTIFY_PREFIX = b"torchft-dist:"
# Longest notification payload; backends must carry at least this much.
_NOTIFY_BYTES = 128
# Mailbox polling backs off from _POLL_MIN_S to _POLL_MAX_S.
_POLL_MIN_S = 1e-4
_POLL_MAX_S = 5e-3
# Bound on waits after the caller's deadline passed: reporting a failure to the
# source, and closing an endpoint whose transfer did not finish.
_GRACE_S = 1.0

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


def _record_crc(step: int, generation: int, header_len: int, desc: bytes) -> int:
    return zlib.crc32(struct.pack("<qQQ", step, generation, header_len) + desc)


def _notification(kind: str, step: int, generation: int, detail: str = "") -> bytes:
    payload = _NOTIFY_PREFIX + f"{kind}:{step}:{generation}:{detail}".encode()
    return payload[:_NOTIFY_BYTES]


def _parse_notification(payload: bytes) -> Optional[tuple[str, int, int, str]]:
    if not payload.startswith(_NOTIFY_PREFIX):
        return None
    try:
        text = payload[len(_NOTIFY_PREFIX) :].decode()
        kind, step, generation, detail = text.split(":", 3)
        return kind, int(step), int(generation), detail
    except ValueError:
        return None


def _is_index(x: object) -> bool:
    return type(x) is int and x >= 0


def _check_tensor_meta(meta: object, storages: list[Any]) -> None:
    if not (
        isinstance(meta, tuple)
        and len(meta) == 5
        and isinstance(meta[0], list)
        and isinstance(meta[1], torch.dtype)
        and _is_index(meta[2])
        and isinstance(meta[3], list)
        and type(meta[4]) is int
        and 0 <= meta[4] < len(storages)
    ):
        raise ValueError("invalid checkpoint tensor metadata")
    shape, dtype, offset, stride, index = meta
    if len(shape) != len(stride) or not all(map(_is_index, shape + stride)):
        raise ValueError("invalid checkpoint tensor shape or stride")
    if all(shape):  # nonempty: the last element must lie inside the storage
        last = offset + sum((n - 1) * s for n, s in zip(shape, stride))
        if (last + 1) * dtype.itemsize > storages[index][0]:
            raise ValueError("checkpoint tensor exceeds its storage")


def _check_header(header: object, step: int, generation: int) -> dict[str, Any]:
    """Validate a header loaded from a peer; raise ``ValueError`` if malformed."""
    if not isinstance(header, dict) or header.get("version") != _VERSION:
        raise ValueError("invalid checkpoint header")
    if header.get("step") != step or header.get("generation") != generation:
        raise ValueError(
            f"checkpoint header is for step {header.get('step')}, expected {step}"
        )
    storages, leaves = header.get("storages"), header.get("leaves")
    if (
        "skeleton" not in header
        or not isinstance(storages, list)
        or not isinstance(leaves, list)
    ):
        raise ValueError("invalid checkpoint header")
    for s in storages:
        if not (
            isinstance(s, tuple)
            and len(s) == 2
            and _is_index(s[0])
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
        _check_tensor_meta(leaf[-1], storages)
    return header


class _Attempt:
    """What a reader learned about the source's current attempt."""

    def __init__(self) -> None:
        self.generation: Optional[int] = None


class DistTransport(CheckpointTransport[T]):
    """
    Heal a recovering replica by reading the source's state with a one-sided
    transport from ``torch.distributed._transport``.

    No process group is used: connection bytes and the mailbox descriptor
    travel in ``metadata()``, and readers report completion with transport
    notifications, so the backend must support notifications. State moves
    device to device when the backend supports it (for example NIXL over UCX or
    LIBFABRIC).

    Source storages stay registered across sends while they are in the sent
    state dict, so repeated heals reuse the registration (some backends, such as
    NIXL LIBFABRIC, cannot replace a registration a peer already holds).
    Storages that leave the state dict are unregistered at the next send, so
    state-dict tensors should keep stable storages across heals. In-place
    destination registrations are kept the same way.

    If a read does not finish in time, the endpoint is closed, which cancels the
    transfer, and a new endpoint (new ``metadata()``) replaces it. If closing
    fails, the transfer may still be writing local memory: the transport is then
    unusable and every later call raises.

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
        max_header_bytes: largest header a reader accepts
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
        max_header_bytes: int = 256 << 20,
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
        self._max_header_bytes = max_header_bytes
        self._mailbox: torch.Tensor = torch.zeros(mailbox_bytes, dtype=torch.uint8)
        # Random start: a restarted source never reuses a generation.
        self._generation: int = secrets.randbits(62)
        self._lock = threading.Lock()
        self._closed = False
        self._broken: Optional[BaseException] = None
        # Endpoints whose close failed: kept alive, as their DMA may be pending.
        self._abandoned: list[Any] = []
        self._opens = 0
        self._transport: Any = None
        self._open()

    # Endpoint lifecycle

    def _open(self) -> None:
        """Create the endpoint and register the mailbox.

        Called from ``__init__`` and from ``_reset``, which holds ``self._lock``.
        """
        from torch.distributed._transport import new_transport

        options = dict(self._transport_options)
        if self._opens and "agent_name" in options:
            # A replacement endpoint must not reuse the old agent's name.
            options["agent_name"] = f"{options['agent_name']}-{self._opens}"
        self._opens += 1
        transport = new_transport(self._backend, **options)
        try:
            max_size = getattr(transport, "max_notification_size", None)
            if max_size is None or max_size() < _NOTIFY_BYTES:
                raise ValueError(
                    f"transport {self._backend!r} does not support notifications "
                    f"of {_NOTIFY_BYTES} bytes, which DistTransport needs"
                )
            mailbox = transport.register_memory(self._mailbox)
            metadata = base64.b64encode(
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
        self._metadata: str = metadata
        self._header: Optional[torch.Tensor] = None
        self._header_memory: Any = None
        self._header_desc: bytes = b""
        # storage key -> (registered uint8 tensor, memory, serialized descriptor)
        self._source_registrations: dict[
            StorageKey, tuple[torch.Tensor, Any, bytes]
        ] = {}
        # Reader buffers that persist across receives: name -> (tensor, memory).
        self._reader_buffers: dict[str, tuple[torch.Tensor, Any]] = {}
        self._inplace_registrations: dict[StorageKey, tuple[torch.Tensor, Any]] = {}
        self._connected: set[bytes] = set()
        self._transport = transport

    def _endpoint(self) -> Any:
        transport = self._transport
        if transport is None:
            if self._broken is not None:
                raise RuntimeError(
                    "DistTransport is unusable: an endpoint with a pending transfer "
                    "could not be closed"
                ) from self._broken
            raise RuntimeError("DistTransport is shut down")
        return transport

    def _reset(self, timeout: float) -> None:
        """Replace the endpoint after a transfer that may still be running.

        Closing cancels pending transfers, so local buffers are not released
        under DMA. If closing fails, the transport becomes unusable.
        """
        with self._lock:
            old, self._transport = self._transport, None
        if old is None:
            return  # shut down meanwhile
        try:
            old.close(timeout=timeout)
        except Exception as e:
            logger.error("DistTransport: closing the endpoint failed: %s", e)
            self._abandoned.append(old)
            self._broken = e
            return
        with self._lock:
            if self._closed:
                return
            try:
                self._open()
            except Exception as e:
                logger.error("DistTransport: reopening the endpoint failed: %s", e)
                self._broken = e

    def _close_timeout(self, deadline: float) -> float:
        return min(
            self._timeout.total_seconds(),
            max(deadline - time.monotonic(), _GRACE_S),
        )

    def metadata(self) -> str:
        self._endpoint()
        return self._metadata

    def disallow_checkpoint(self) -> None:
        pass

    # Source

    def _register_sources(self, storages: list[torch.Tensor]) -> list[bytes]:
        """Register the storages; return their serialized descriptors."""
        transport = self._endpoint()
        keys = [_storage_key(t) for t in storages]
        # Every earlier send has returned, so storages that left the state dict
        # can be released.
        for key in set(self._source_registrations) - set(keys):
            _, memory, _ = self._source_registrations.pop(key)
            try:
                transport.unregister_memory(memory)
            except RuntimeError as e:
                logger.warning("DistTransport: kept a registration: %s", e)
        descs = []
        for key, t in zip(keys, storages):
            if key not in self._source_registrations:
                memory = transport.register_memory(t)
                desc = memory.to_remote_buffer().serialize()
                self._source_registrations[key] = (t, memory, desc)
            descs.append(self._source_registrations[key][2])
        return descs

    def _publish(self, step: int, generation: int, header: bytes) -> None:
        transport = self._endpoint()
        if self._header is None or self._header.numel() < len(header):
            if self._header_memory is not None:
                transport.unregister_memory(self._header_memory)
                self._header_memory = None
            self._header = torch.empty(max(len(header), 1 << 20), dtype=torch.uint8)
            self._header_memory = transport.register_memory(self._header)
            self._header_desc = self._header_memory.to_remote_buffer().serialize()
        self._header.numpy()[: len(header)] = memoryview(header)
        desc = self._header_desc
        if _MAILBOX_HEAD + len(desc) > self._mailbox.numel():
            raise ValueError(
                f"header descriptor ({len(desc)} B) does not fit the mailbox; "
                "raise mailbox_bytes"
            )
        mailbox = self._mailbox.numpy()
        mailbox[_MAILBOX_HEAD : _MAILBOX_HEAD + len(desc)] = memoryview(desc)
        # The checksum covers the record, so a reader that catches it mid-write
        # retries instead of trusting it.
        mailbox[:_MAILBOX_HEAD] = memoryview(
            struct.pack(
                _MAILBOX_FMT,
                _MAGIC,
                _VERSION,
                step,
                generation,
                len(header),
                len(desc),
                _record_crc(step, generation, len(header), desc),
            )
        )

    def _wait_reports(
        self, step: int, generation: int, count: int, deadline: float
    ) -> None:
        """Wait until ``count`` readers of this attempt reported; raise if any failed."""
        transport = self._endpoint()
        done: set[str] = set()
        failed: dict[str, str] = {}
        while len(done | failed.keys()) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                missing = count - len(done | failed.keys())
                raise TimeoutError(
                    f"checkpoint step {step}: {missing} of {count} readers did not "
                    f"report (failed: {failed or 'none'})"
                )
            for n in transport.wait_notifications(timeout=min(remaining, 0.1)):
                parsed = _parse_notification(n.payload)
                # Reports of other steps or earlier attempts (a retry of this
                # step) are stale.
                if parsed is None or parsed[1:3] != (step, generation):
                    continue
                if parsed[0] == "done":
                    done.add(n.peer)
                elif parsed[0] == "failed":
                    failed[n.peer] = parsed[3]
        if failed:
            raise RuntimeError(f"checkpoint step {step} failed on readers: {failed}")

    def send_checkpoint(
        self, dst_ranks: list[int], step: int, state_dict: T, timeout: timedelta
    ) -> None:
        start = time.perf_counter()
        deadline = time.monotonic() + timeout.total_seconds()
        self._generation += 1
        generation = self._generation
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
            descs = iter(self._register_sources([t for t in storages if t.nbytes]))
            buf = io.BytesIO()
            torch.save(
                {
                    "version": _VERSION,
                    "step": step,
                    "generation": generation,
                    # TreeSpec cannot be loaded with weights_only=True: send the
                    # structure with index leaves, as HTTPTransport does.
                    "skeleton": tree_unflatten(list(range(len(leaves))), spec),
                    "leaves": header_leaves,
                    "storages": [
                        (
                            t.nbytes,
                            next(descs)
                            if t.nbytes
                            # b"" is not weights_only loadable (GLOBAL bytes).
                            else None,
                        )
                        for t in storages
                    ],
                },
                buf,
            )
            self._publish(step, generation, buf.getvalue())

        try:
            with _timeit("wait for readers"):
                self._wait_reports(step, generation, len(dst_ranks), deadline)
        finally:
            # Readers check the record after their reads: once it is cleared,
            # the state may change.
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

    def _connect(self, url: bytes, timeout: float) -> Any:
        transport = self._endpoint()
        if url not in self._connected:
            transport.connect(url, timeout=timeout)
            self._connected.add(url)
        return transport

    def _release(self, transport: Any, temporary: list[Any], deadline: float) -> None:
        try:
            for memory in temporary:
                transport.unregister_memory(memory)
        except Exception as e:
            # The backend could not release them (it may still hold the
            # transfer): replace the endpoint rather than reuse it.
            logger.warning("DistTransport: releasing buffers failed: %s", e)
            if transport is self._transport:
                self._reset(self._close_timeout(deadline))

    def _wait(
        self, transport: Any, work: Any, deadline: float, temporary: list[Any]
    ) -> None:
        """Wait for ``work``; release ``temporary`` only once nothing is pending."""
        try:
            work.wait(timedelta(seconds=_remaining(deadline)))
        except BaseException:
            if not work.is_completed():
                # DMA may still be writing local memory.
                if transport is self._transport:
                    self._reset(self._close_timeout(deadline))
            else:
                self._release(transport, temporary, deadline)
            raise
        self._release(transport, temporary, deadline)

    def _reader_buffer(
        self, transport: Any, name: str, nbytes: int
    ) -> tuple[torch.Tensor, Any]:
        """A registered host buffer of at least ``nbytes``, reused across receives."""
        entry = self._reader_buffers.get(name)
        if entry is None or entry[0].numel() < nbytes:
            if entry is not None:
                del self._reader_buffers[name]
                transport.unregister_memory(entry[1])
            t = torch.zeros(nbytes, dtype=torch.uint8)
            entry = (t, transport.register_memory(t))
            self._reader_buffers[name] = entry
        return entry

    def _read_into(
        self, transport: Any, memory: Any, nbytes: int, remote: Any, deadline: float
    ) -> None:
        """Read ``remote`` into the first ``nbytes`` of ``memory``."""
        work = transport.read(
            memory.to_mutable_view()[:nbytes],
            remote,
            async_op=True,
            timeout=_remaining(deadline),
        )
        self._wait(transport, work, deadline, [])

    def _poll_mailbox(
        self,
        transport: Any,
        local: torch.Tensor,
        memory: Any,
        mailbox: Any,
        size: int,
        deadline: float,
    ) -> Optional[tuple[int, int, int, bytes]]:
        """Read the mailbox once: (step, generation, header length, descriptor).

        An idle poll reads only the record head; the descriptor is read once a
        record is there.
        """
        self._read_into(
            transport, memory, _MAILBOX_HEAD, mailbox[:_MAILBOX_HEAD], deadline
        )
        magic, version, _, _, _, desc_len, _ = struct.unpack_from(
            _MAILBOX_FMT, local[:_MAILBOX_HEAD].numpy().tobytes()
        )
        if magic != _MAGIC or version != _VERSION or _MAILBOX_HEAD + desc_len > size:
            return None  # not published, cleared, or caught mid-write
        n = _MAILBOX_HEAD + desc_len
        self._read_into(transport, memory, n, mailbox[:n], deadline)
        raw = local[:n].numpy().tobytes()
        magic, version, step, generation, header_len, desc_len2, crc = (
            struct.unpack_from(_MAILBOX_FMT, raw)
        )
        desc = raw[_MAILBOX_HEAD:]
        if (
            magic == _MAGIC
            and version == _VERSION
            and desc_len2 == desc_len
            and crc == _record_crc(step, generation, header_len, desc)
        ):
            return step, generation, header_len, desc
        return None  # changed between the two reads

    def recv_checkpoint(
        self, src_rank: int, metadata: str, step: int, timeout: timedelta
    ) -> T:
        start = time.perf_counter()
        deadline = time.monotonic() + timeout.total_seconds()
        url, mailbox, size = self._parse_metadata(metadata)
        source = mailbox.peer_id
        attempt = _Attempt()
        try:
            self._connect(url, _remaining(deadline))
            values, nbytes, count = self._receive(
                mailbox, size, step, deadline, attempt
            )
        except BaseException as e:
            # Report to the attempt this reader took part in, so the source does
            # not wait out its timeout. A reader that found no attempt for its
            # step (none yet, or the source moved on) reports nothing: it must
            # not fail a heal it is not part of.
            if attempt.generation is not None:
                self._report(
                    url,
                    source,
                    "failed",
                    step,
                    attempt.generation,
                    deadline,
                    type(e).__name__,
                )
            raise
        self._report(url, source, "done", step, cast(int, attempt.generation), deadline)
        logger.info(
            "DistTransport: received step %d from %d: %d storages, %d B in %.2f s",
            step,
            src_rank,
            count,
            nbytes,
            time.perf_counter() - start,
        )
        return cast(T, values)

    def _report(
        self,
        url: bytes,
        source: str,
        kind: str,
        step: int,
        generation: int,
        deadline: float,
        detail: str = "",
    ) -> None:
        """Send a report; bounded by the deadline (or a short grace after it)."""
        timeout = min(
            max(deadline - time.monotonic(), _GRACE_S), self._timeout.total_seconds()
        )
        try:
            # After a reset this is a new endpoint, which connects first.
            transport = self._connect(url, timeout)
            work = transport.send_notification(
                source, _notification(kind, step, generation, detail), timeout=timeout
            )
            work.wait(timedelta(seconds=timeout))
        except Exception as e:  # the source times out instead
            logger.warning("DistTransport: %s report failed: %s", kind, e)

    def _receive(
        self, mailbox: Any, size: int, step: int, deadline: float, attempt: _Attempt
    ) -> tuple[object, int, int]:
        transport = self._endpoint()
        temporary: list[Any] = []
        try:
            return self._receive_with(
                transport, temporary, mailbox, size, step, deadline, attempt
            )
        finally:
            if transport is self._transport:
                self._release(transport, temporary, deadline)

    def _receive_with(
        self,
        transport: Any,
        temporary: list[Any],
        mailbox: Any,
        size: int,
        step: int,
        deadline: float,
        attempt: _Attempt,
    ) -> tuple[object, int, int]:
        # One registered scratch buffer for every mailbox poll.
        scratch, scratch_memory = self._reader_buffer(transport, "mailbox", size)
        delay = _POLL_MIN_S
        while True:
            record = self._poll_mailbox(
                transport, scratch, scratch_memory, mailbox, size, deadline
            )
            if record is not None and record[0] == step:
                break
            if record is not None and record[0] > step:
                raise RuntimeError(f"source is at step {record[0]}, expected {step}")
            time.sleep(min(delay, _remaining(deadline)))
            delay = min(delay * 2, _POLL_MAX_S)
        _, generation, header_len, desc = record
        attempt.generation = generation
        if not 0 < header_len <= self._max_header_bytes:
            raise ValueError(f"invalid checkpoint header length {header_len}")

        raw, raw_memory = self._reader_buffer(transport, "header", header_len)
        self._read_into(
            transport,
            raw_memory,
            header_len,
            self._remote_buffer_cls.deserialize(desc)[:header_len],
            deadline,
        )
        header = _check_header(
            torch.load(
                io.BytesIO(raw[:header_len].numpy().tobytes()),
                weights_only=self._weights_only,
            ),
            step,
            generation,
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

        reads = []
        for key, (t, index, inplace) in targets.items():
            if t.nbytes == 0:
                continue
            if inplace:
                if key not in self._inplace_registrations:
                    self._inplace_registrations[key] = (t, transport.register_memory(t))
                memory = self._inplace_registrations[key][1]
            else:
                memory = transport.register_memory(t)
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
                work = transport.read_batch(
                    reads, async_op=True, timeout=_remaining(deadline)
                )
                # Temporaries are released by _receive once nothing is pending.
                self._wait(transport, work, deadline, [])
            _synchronize(devices)
        # The source clears the record before it returns and the state can
        # change, so the same record after the reads proves they read this
        # attempt's state.
        if (
            self._poll_mailbox(
                transport, scratch, scratch_memory, mailbox, size, deadline
            )
            != record
        ):
            raise RuntimeError(
                f"the source stopped serving step {step} during the read"
            )
        # Destinations that left the state dict are released, as on the source.
        for key in set(self._inplace_registrations) - set(targets):
            _, memory = self._inplace_registrations.pop(key)
            temporary.append(memory)
        return (
            _unflatten_skeleton(header["skeleton"], values),
            sum(t.nbytes for t, _, _ in targets.values()),
            len(reads),
        )

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            transport, self._transport = self._transport, None
        if transport is not None:
            transport.close(timeout=self._timeout.total_seconds() if wait else 0)
