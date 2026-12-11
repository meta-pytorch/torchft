# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from datetime import timedelta
from multiprocessing.connection import Connection
from typing import Union


class _MonitoredPipe:
    def __init__(self, pipe: "Connection[object, object]") -> None:  # type: ignore
        self._pipe = pipe

    def send(self, obj: object) -> None:
        self._pipe.send(obj)

    def recv(self, timeout: Union[float, timedelta]) -> object:
        if isinstance(timeout, timedelta):
            timeout = timeout.total_seconds()
        if self._pipe.poll(timeout):
            out = self._pipe.recv()
            if isinstance(out, Exception):
                raise out
            return out
        else:
            raise TimeoutError(f"pipe.recv() timed out after {timeout} seconds")

    def close(self) -> None:
        self._pipe.close()

    @property
    def connection(self) -> "Connection[object, object]":  # type: ignore
        return self._pipe

    def closed(self) -> bool:
        return self._pipe.closed
