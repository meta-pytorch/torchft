# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import json
import logging
import os
import time
from typing import Any, List, Protocol, Sequence, TYPE_CHECKING

from opentelemetry._logs import set_logger_provider
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.resources import Resource

# These types are available in opentelemetry-sdk but Pyre's type stubs
# don't include them. We import them at runtime and provide type aliases for
# static type checking.
if TYPE_CHECKING:
    ReadableLogRecord = Any
    LogRecordExporter = Any
    LogRecordExportResult = Any
    ConsoleLogRecordExporter = Any
else:
    from opentelemetry.sdk._logs import ReadableLogRecord
    from opentelemetry.sdk._logs.export import (
        ConsoleLogRecordExporter,
        LogRecordExporter,
        LogRecordExportResult,
    )


class _LoggingHandlerFactory(Protocol):
    """Constructor signature shared by every supported ``LoggingHandler``."""

    def __call__(
        self,
        level: int = logging.NOTSET,
        logger_provider: LoggerProvider | None = None,
    ) -> logging.Handler: ...


# opentelemetry-sdk 1.46 removed ``LoggingHandler`` from
# ``opentelemetry.sdk._logs``; it now lives in the
# opentelemetry-instrumentation-logging package with the same constructor.
# Both are looked up when OTEL logging is set up, so that neither importing
# torchft nor type checking depends on the installed SDK version.
_LOGGING_HANDLER_MODULES: tuple[str, ...] = (
    "opentelemetry.sdk._logs",
    "opentelemetry.instrumentation.logging.handler",
)


def _load_logging_handler() -> _LoggingHandlerFactory | None:
    for module_name in _LOGGING_HANDLER_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        handler = getattr(module, "LoggingHandler", None)
        if handler is not None:
            return handler
    return None


_LOGGER_PROVIDER: dict[str, LoggerProvider] = {}
# Path to the file containing OTEL resource attributes
TORCHFT_OTEL_RESOURCE_ATTRIBUTES_JSON = "TORCHFT_OTEL_RESOURCE_ATTRIBUTES_JSON"


class TeeLogExporter(LogRecordExporter):
    """Exporter that writes to multiple exporters."""

    def __init__(
        self,
        exporters: List[LogRecordExporter],
    ) -> None:
        self._exporters = exporters

    def export(self, batch: Sequence[ReadableLogRecord]) -> LogRecordExportResult:
        for e in self._exporters:
            e.export(batch)
        # pyrefly: ignore [missing-attribute]
        return LogRecordExportResult.SUCCESS

    def shutdown(self, timeout_millis: float = 30_000, **kwargs: Any) -> None:
        # Exporters before opentelemetry-sdk 1.46 take no arguments.
        for e in self._exporters:
            e.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        # Abstract since opentelemetry-sdk 1.46; older console exporters have none.
        ok = True
        for e in self._exporters:
            flush = getattr(e, "force_flush", None)
            if flush is not None:
                ok = bool(flush(timeout_millis)) and ok
        return ok


def setup_logger(name: str) -> None:
    if os.environ.get("TORCHFT_USE_OTEL", "false") == "false":
        return

    if name in _LOGGER_PROVIDER:
        return

    logging_handler = _load_logging_handler()
    if logging_handler is None:
        raise ImportError(
            "TORCHFT_USE_OTEL is enabled, but the installed opentelemetry-sdk "
            "no longer provides LoggingHandler (removed in 1.46). Install "
            "opentelemetry-instrumentation-logging or use opentelemetry-sdk<1.46."
        )

    torchft_otel_resource_attributes_json = os.environ.get(
        TORCHFT_OTEL_RESOURCE_ATTRIBUTES_JSON
    )

    if torchft_otel_resource_attributes_json is not None:
        with open(torchft_otel_resource_attributes_json) as f:
            attributes = json.loads(f.read())
            resource = Resource.create(attributes=attributes[name])
    else:
        resource = Resource.create()

    logger_provider = LoggerProvider(resource=resource)
    set_logger_provider(logger_provider)

    exporter = TeeLogExporter(
        exporters=[
            # pyrefly: ignore [bad-instantiation]
            ConsoleLogRecordExporter(),
            OTLPLogExporter(
                timeout=5,
            ),
        ],
    )
    logger_provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
    handler = logging_handler(level=logging.NOTSET, logger_provider=logger_provider)

    # Attach OTLP handler to otel logger
    logging.getLogger(name).addHandler(handler)

    _LOGGER_PROVIDER[name] = logger_provider


def shutdown() -> None:
    for logger_provider in _LOGGER_PROVIDER.values():
        logger_provider.shutdown()


# Example usage of the logger
def main() -> None:
    logging.getLogger().setLevel(logging.INFO)
    setup_logger("torchft_test")

    while True:
        time.sleep(1)
        loggers = [
            logging.getLogger("torchft_test"),
            logging.getLogger("myapp.area1"),
            logging.getLogger(),
        ]

        for i, logger in enumerate(loggers):
            # only this should be picked up by OTEL when using otel logger
            logger.info(
                "Quick zephyrs blow, vexing daft Jim.",
                extra={
                    "test_attr": f"value{i}",
                },
            )
            logger.debug("Jackdaws love my big sphinx of quartz.")

        print("Example done; exiting...")


if __name__ == "__main__":
    main()
