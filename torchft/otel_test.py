# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import logging
import os
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import MagicMock, patch

from torchft import otel

_SDK_MODULE = "opentelemetry.sdk._logs"
_INSTRUMENTATION_MODULE = "opentelemetry.instrumentation.logging.handler"


def _fake_import(modules: dict[str, object | None]) -> MagicMock:
    """
    Returns a stand-in for ``importlib.import_module`` that serves ``modules``.
    A ``None`` entry, or a module name not in ``modules``, raises ImportError.
    """

    def import_module(name: str) -> object:
        module = modules.get(name)
        if module is None:
            raise ImportError(name)
        return module

    return MagicMock(side_effect=import_module)


class _FakeHandler(logging.Handler):
    pass


class _OtherFakeHandler(logging.Handler):
    pass


class LoadLoggingHandlerTest(TestCase):
    def test_prefers_sdk_handler(self) -> None:
        fake = _fake_import(
            {
                _SDK_MODULE: SimpleNamespace(LoggingHandler=_FakeHandler),
                _INSTRUMENTATION_MODULE: SimpleNamespace(
                    LoggingHandler=_OtherFakeHandler
                ),
            }
        )
        with patch.object(otel.importlib, "import_module", fake):
            self.assertIs(otel._load_logging_handler(), _FakeHandler)

    def test_falls_back_to_instrumentation_logging(self) -> None:
        # opentelemetry-sdk>=1.46: the SDK module no longer has LoggingHandler.
        fake = _fake_import(
            {
                _SDK_MODULE: SimpleNamespace(),
                _INSTRUMENTATION_MODULE: SimpleNamespace(
                    LoggingHandler=_OtherFakeHandler
                ),
            }
        )
        with patch.object(otel.importlib, "import_module", fake):
            self.assertIs(otel._load_logging_handler(), _OtherFakeHandler)

    def test_returns_none_when_no_handler_is_installed(self) -> None:
        fake = _fake_import({_SDK_MODULE: SimpleNamespace()})
        with patch.object(otel.importlib, "import_module", fake):
            self.assertIsNone(otel._load_logging_handler())

    def test_matches_installed_sdk(self) -> None:
        sdk_logs: ModuleType = importlib.import_module(_SDK_MODULE)
        sdk_handler = getattr(sdk_logs, "LoggingHandler", None)
        handler = otel._load_logging_handler()
        if sdk_handler is not None:
            self.assertIs(handler, sdk_handler)
        elif handler is not None:
            self.assertEqual(handler.__module__, _INSTRUMENTATION_MODULE)


class SetupLoggerTest(TestCase):
    def tearDown(self) -> None:
        otel._LOGGER_PROVIDER.clear()

    def test_disabled_without_handler_is_a_no_op(self) -> None:
        with (
            patch.dict(os.environ, {"TORCHFT_USE_OTEL": "false"}),
            patch.object(otel, "_load_logging_handler", return_value=None),
        ):
            otel.setup_logger("torchft_otel_test_disabled")
        self.assertNotIn("torchft_otel_test_disabled", otel._LOGGER_PROVIDER)

    def test_enabled_without_handler_raises(self) -> None:
        with (
            patch.dict(os.environ, {"TORCHFT_USE_OTEL": "true"}),
            patch.object(otel, "_load_logging_handler", return_value=None),
        ):
            with self.assertRaisesRegex(ImportError, "LoggingHandler"):
                otel.setup_logger("torchft_otel_test_missing")
        self.assertNotIn("torchft_otel_test_missing", otel._LOGGER_PROVIDER)

    def test_enabled_exports_through_installed_handler(self) -> None:
        if otel._load_logging_handler() is None:
            self.skipTest("no LoggingHandler available for this opentelemetry-sdk")

        name = "torchft_otel_test_export"
        console = MagicMock()
        otlp = MagicMock()
        logger = logging.getLogger(name)
        with (
            patch.dict(os.environ, {"TORCHFT_USE_OTEL": "true"}),
            patch.object(otel, "ConsoleLogRecordExporter", return_value=console),
            patch.object(otel, "OTLPLogExporter", return_value=otlp),
        ):
            otel.setup_logger(name)
        try:
            self.assertIn(name, otel._LOGGER_PROVIDER)
            logger.warning("hello-otel")
            otel._LOGGER_PROVIDER[name].shutdown()
        finally:
            for handler in list(logger.handlers):
                logger.removeHandler(handler)

        for exporter in (console, otlp):
            self.assertTrue(exporter.export.called)
            bodies: list[object] = []
            for call in exporter.export.call_args_list:
                for record in call.args[0]:
                    # sdk<1.46 exports LogData wrappers; newer SDKs export records.
                    log_record: Any = getattr(record, "log_record", record)
                    bodies.append(log_record.body)
            self.assertIn("hello-otel", bodies)
            exporter.shutdown.assert_called_once()


class TeeLogExporterTest(TestCase):
    def test_force_flush_flushes_every_exporter(self) -> None:
        first = MagicMock()
        first.force_flush.return_value = False
        second = MagicMock()
        second.force_flush.return_value = True

        tee = otel.TeeLogExporter(exporters=[first, second])

        self.assertFalse(tee.force_flush(1234))
        first.force_flush.assert_called_once_with(1234)
        second.force_flush.assert_called_once_with(1234)

    def test_force_flush_skips_exporter_without_force_flush(self) -> None:
        first = MagicMock()
        first.force_flush.return_value = True
        # No force_flush, like ConsoleLogRecordExporter before opentelemetry-sdk 1.46.
        second = MagicMock(spec=["export", "shutdown"])

        tee = otel.TeeLogExporter(exporters=[first, second])

        self.assertTrue(tee.force_flush(1234))
        first.force_flush.assert_called_once_with(1234)

    def test_shutdown_accepts_timeout_millis(self) -> None:
        first = MagicMock(spec=["export", "shutdown"])
        second = MagicMock(spec=["export", "shutdown"])

        tee = otel.TeeLogExporter(exporters=[first, second])
        tee.shutdown(timeout_millis=5)

        first.shutdown.assert_called_once_with()
        second.shutdown.assert_called_once_with()

    def test_force_flush_succeeds_when_all_exporters_do(self) -> None:
        exporters = [MagicMock(), MagicMock()]
        for e in exporters:
            e.force_flush.return_value = True

        self.assertTrue(otel.TeeLogExporter(exporters=exporters).force_flush())
