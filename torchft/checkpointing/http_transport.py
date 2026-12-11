# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import socket
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from http.server import BaseHTTPRequestHandler
from typing import Callable, cast, Generator, List, Optional, Sequence, Sized, TypeVar

import torch
from torch.utils._pytree import (
    keystr,
    tree_flatten,
    tree_flatten_with_path,
    tree_unflatten,
)
from torchft.checkpointing._rwlock import RWLock
from torchft.checkpointing._serialization import _streaming_load, _streaming_save
from torchft.checkpointing.transport import CheckpointTransport
from torchft.http import _IPv6HTTPServer
from torchft.utils import get_stream_context, synchronizable_stream

logger: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")


class CheckpointError(RuntimeError):
    """``send_checkpoint`` could not stage the checkpoint of a step.

    The original exception is the ``__cause__``. Peers fetching that step get
    ``str()`` of this error.
    """


@contextmanager
def _time(desc: str) -> Generator[None, None, None]:
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    logger.info(f"{desc} took {end - start}s")


class HTTPTransport(CheckpointTransport[T]):
    """
    This is an HTTP server that can be used to transfer checkpoints
    between workers.

    This allows for fast recovery of workers by fetching the current weights
    from an existing worker.

    Args:
        timeout: the timeout for HTTP requests
        num_chunks: the number of chunks to split the checkpoint into (0 for no chunking)
        weights_only: load received checkpoints with ``weights_only=True``.
            Disabling this unpickles arbitrary objects from the peer, which
            allows remote code execution by an untrusted peer. Types other
            than tensors, primitives and builtin containers (e.g. namedtuples,
            custom classes) must be allowlisted on the receiving replica via
            ``torch.serialization.add_safe_globals``.
    """

    def __init__(
        self, timeout: timedelta, num_chunks: int, *, weights_only: bool = True
    ) -> None:
        self._checkpoint_lock = RWLock(timeout=timeout.total_seconds())
        self._disallowed = False
        self._step = -1
        self._timeout = timeout
        self._state_dict: Optional[T] = None
        self._num_chunks = num_chunks
        self._weights_only = weights_only
        # Why the checkpoint of the step being served could not be staged:
        # requests for it fail at once with this instead of waiting for it.
        self._error: Optional[CheckpointError] = None
        # _to_cpu stages any non-CPU tensor. It uses a separate stream only if
        # the accelerator's streams can be synchronized (not MPS); otherwise it
        # stages on the current stream.
        self._stream: Optional[torch.Stream] = synchronizable_stream()

        # staged checkpoint information
        # state_dict structure with leaves replaced by their flattened index
        self._skeleton: object = None
        self._chunks: Optional[List[List[object]]] = None

        # We don't allow checkpoints until the first send_checkpoint to avoid
        # serving the default step=-1 invalid checkpoint.
        self.disallow_checkpoint()

        ckpt_server = self

        class RequestHandler(BaseHTTPRequestHandler):
            # set request socket timeout to avoid hanging forever
            timeout = self._timeout.total_seconds()

            def do_GET(self):
                try:
                    # validate socket timeout is actually set
                    assert self.connection.gettimeout() == self.timeout

                    with ckpt_server._checkpoint_lock.r_lock():
                        step = ckpt_server._step

                        parts = self.path.split("/")
                        assert len(parts) == 4
                        if parts[1] != "checkpoint":
                            self.send_error(
                                400,
                                f"invalid url format, expected /checkpoint/step/key but got {self.path}",
                            )
                            return

                        step = int(parts[2])
                        if step != ckpt_server._step:
                            self.send_error(
                                400,
                                f"invalid checkpoint requested, serving {ckpt_server._step} but got {step=}",
                            )
                            return

                        if ckpt_server._error is not None:
                            self.send_error(
                                500,
                                _status_message(
                                    f"checkpoint for step {step} could not be staged: "
                                    f"{ckpt_server._error}"
                                ),
                            )
                            return

                        key = parts[3]
                        if key == "full":
                            self.send_response(200)
                            self.send_header("Content-type", "application/octet-stream")
                            self.end_headers()

                            state_dict = ckpt_server._state_dict

                            _streaming_save(state_dict, self.wfile)
                            return

                        if key == "metadata":
                            self.send_response(200)
                            self.send_header("Content-type", "application/octet-stream")
                            self.end_headers()

                            _streaming_save(ckpt_server._skeleton, self.wfile)
                        else:
                            assert ckpt_server._chunks is not None
                            chunk = ckpt_server._chunks[int(key)]

                            self.send_response(200)
                            self.send_header("Content-type", "application/octet-stream")
                            self.end_headers()

                            _streaming_save(chunk, self.wfile)
                except Exception as e:
                    logger.exception(
                        f"Exception in checkpoint server when handling {self.path=}: {e}",
                    )
                    self.send_error(500, _status_message(str(e)))

        server_address = ("", 0)
        self._server = _IPv6HTTPServer(server_address, RequestHandler)
        logger.info(f"Started CheckpointServer on {self.address()}...")

        self._thread = threading.Thread(
            target=self._serve,
            args=(),
            daemon=True,
        )
        self._thread.start()

    def _load_from_address(self, address: str, timeout: timedelta) -> object:
        """
        Loads a checkpoint from the given address.

        Args:
            address: the HTTP address to load the checkpoint from
        """
        msg = f"fetching checkpoint from {address}"
        logger.info(msg)

        with (
            _time(msg),
            urllib.request.urlopen(address, timeout=timeout.total_seconds()) as f,
        ):
            return cast(T, _streaming_load(f, weights_only=self._weights_only))

    def address(self) -> str:
        """
        Returns the HTTP address to fetch a checkpoint from this server. Step must be appended to the end of the address.

        Format: http://host:port/checkpoint/1234

        Returns:
            an HTTP address
        """
        port = self._server.socket.getsockname()[1]
        return f"http://{socket.gethostname()}:{port}/checkpoint/"

    def _serve(self) -> None:
        try:
            self._server.serve_forever()
        except Exception as e:
            logger.exception("got exception in checkpoint server")

    def disallow_checkpoint(self) -> None:
        """
        Disallows serving the checkpoint.

        All requests will block until allow_checkpoint is called.
        """
        if not self._disallowed:
            self._disallowed = True
            self._checkpoint_lock.w_acquire()

    def allow_checkpoint(self, step: int) -> None:
        """
        Allows serving the checkpoint with the specified step number.

        Args:
            step: the step number to serve
        """
        self._step = step

        if self._disallowed:
            self._disallowed = False
            self._checkpoint_lock.w_release()

    def shutdown(self, wait: bool = True) -> None:
        """
        Shutdown the server.
        """
        if not wait:
            # hack for nonblocking shutdown of socketserver threads
            # pyrefly: ignore [missing-attribute]
            self._server._BaseServer__shutdown_request = True
        if wait:
            self._server.shutdown()
            self._thread.join()

    def metadata(self) -> str:
        return self.address()

    def send_checkpoint(
        self, dst_ranks: List[int], step: int, state_dict: T, timeout: timedelta
    ) -> None:
        # Stage under the write lock even if the checkpoint is allowed (a send
        # after a failed one, with no disallow between): a reader waits for the
        # new checkpoint instead of reading it half staged.
        self.disallow_checkpoint()

        try:
            values, spec = tree_flatten(state_dict)
            if self._stream is not None:
                # The copies below run on the staging stream. Order them after the
                # work already queued on the caller's current stream, which wrote
                # these tensors; otherwise a copy can read a tensor before it is
                # written.
                self._stream.wait_stream(torch.accelerator.current_stream())

            with get_stream_context(self._stream):
                with _time("transferring state_dict to CPU"):
                    values = _to_cpu(
                        values,
                        pin_memory=False,
                        describe=lambda i: _value_path(state_dict, i),
                    )
                    if self._stream is not None:
                        self._stream.synchronize()

            # Unflatten so non-chunked transfer uses CPU tensors
            served = tree_unflatten(values, spec)
            # TreeSpec can't be loaded with weights_only=True so chunked transfer
            # sends the structure with index leaves instead.
            skeleton = (
                tree_unflatten(list(range(len(values))), spec)
                if self._num_chunks > 0
                else None
            )
            chunks = _split_chunks(values, self._num_chunks)
        except Exception as e:
            # Serve the error: the peers fetching this step fail at once with it
            # instead of waiting out their timeout on a checkpoint that never comes.
            # Set _error before allow_checkpoint publishes it, and release the
            # lock even if describing the error fails.
            self._state_dict = None
            self._skeleton = None
            self._chunks = None
            if isinstance(e, CheckpointError):
                error = e
            else:
                try:
                    error = CheckpointError(f"{type(e).__name__}: {e}")
                except Exception:
                    error = CheckpointError(type(e).__name__)
            self._error = error
            self.allow_checkpoint(step)
            if error is e:
                raise
            raise error from e

        self._error = None
        self._state_dict = served
        self._skeleton = skeleton
        self._chunks = chunks
        self.allow_checkpoint(step)

    def recv_checkpoint(
        self, src_rank: int, metadata: str, step: int, timeout: timedelta
    ) -> T:
        base_url = f"{metadata}{step}"
        if self._num_chunks == 0:
            return cast(T, self._load_from_address(f"{base_url}/full", timeout))
        else:
            urls = [f"{base_url}/metadata"] + [
                f"{base_url}/{i}" for i in range(self._num_chunks)
            ]

            with ThreadPoolExecutor(max_workers=len(urls)) as executor:
                futures = [
                    executor.submit(self._load_from_address, url, timeout)
                    for url in urls
                ]

                skeleton, *chunks = [future.result() for future in futures]
                chunks = cast(List[List[object]], chunks)

            values = _merge_chunks(chunks, self._num_chunks)

            return cast(T, _unflatten_skeleton(skeleton, values))


def _unflatten_skeleton(skeleton: object, values: Sequence[object]) -> object:
    """
    Rebuilds a state_dict from a structure with index leaves received from a
    peer. Rejects shared containers (exponential traversal) and invalid indices.
    """
    seen = set()

    def is_leaf(node: object) -> bool:
        if type(node) is int:
            return True
        if node is None or (isinstance(node, Sized) and len(node) == 0):
            return False
        if id(node) in seen:
            raise ValueError("invalid checkpoint metadata: shared container")
        seen.add(id(node))
        return False

    indices, spec = tree_flatten(skeleton, is_leaf=is_leaf)
    if not all(type(i) is int for i in indices) or sorted(indices) != list(
        range(len(values))
    ):
        raise ValueError("invalid checkpoint metadata: bad leaf indices")
    return tree_unflatten([values[i] for i in indices], spec)


def _to_cpu(
    values: List[T],
    pin_memory: bool,
    describe: Optional[Callable[[int], str]] = None,
) -> List[T]:
    """Stage each non-CPU tensor of ``values`` to CPU.

    A failed copy raises ``CheckpointError`` from it, naming the value with
    ``describe(index)`` (``#index`` by default).
    """
    out = []
    for i, v in enumerate(values):
        if isinstance(v, torch.Tensor):
            # Stage tensors on any accelerator (or other non-CPU device) to CPU.
            if v.device.type not in ("cpu", "meta"):
                try:
                    if pin_memory:
                        cpu = torch.empty(
                            *tuple(v.size()), dtype=v.dtype, pin_memory=True
                        )
                        cpu.copy_(v, non_blocking=True)
                        out.append(cpu)
                    else:
                        out.append(v.cpu())
                except Exception as e:
                    where = describe(i) if describe is not None else f"#{i}"
                    raise CheckpointError(f"{type(e).__name__} at {where}: {e}") from e
            else:
                out.append(v)
        else:
            # pyrefly: ignore [bad-argument-type]
            out.append(v)
    # pyrefly: ignore [bad-return]
    return out


def _value_path(state_dict: object, index: int) -> str:
    """The pytree key of leaf ``index`` of ``state_dict``, or ``#index``.

    ``tree_flatten_with_path`` raises for a node registered without
    ``flatten_with_keys_fn``, which ``tree_flatten`` accepts.
    """
    try:
        return keystr(tree_flatten_with_path(state_dict)[0][index][0])
    except Exception:
        return f"#{index}"


def _status_message(message: str) -> str:
    """``message`` fit for an HTTP status line (one line, latin-1, bounded)."""
    one_line = " ".join(message.split())
    return one_line.encode("latin-1", "replace").decode("latin-1")[:1000]


def _split_chunks(values: List[T], num_chunks: int) -> List[List[T]]:
    return [values[i::num_chunks] for i in range(num_chunks)]


def _merge_chunks(chunks: List[List[T]], num_chunks: int) -> List[T]:
    max_len = max(len(lst) for lst in chunks)
    output_list = []
    for i in range(max_len):
        for lst in chunks:
            if i < len(lst):
                output_list.append(lst[i])
    return output_list
