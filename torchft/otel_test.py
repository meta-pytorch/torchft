# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
from unittest import TestCase
from unittest.mock import MagicMock, patch

from opentelemetry.instrumentation.logging.handler import LoggingHandler
from torchft import otel


class TeeLogExporterTest(TestCase):
    def test_forwards_to_every_exporter(self) -> None:
        a = MagicMock()
        a.force_flush.return_value = True
        # No force_flush, like the console exporter before opentelemetry-sdk 1.46.
        b = MagicMock(spec=["export", "shutdown"])
        tee = otel.TeeLogExporter(exporters=[a, b])

        tee.export([])
        self.assertTrue(tee.force_flush(1234))
        tee.shutdown(timeout_millis=5)

        a.export.assert_called_once_with([])
        b.export.assert_called_once_with([])
        a.force_flush.assert_called_once_with(1234)
        a.shutdown.assert_called_once_with()
        b.shutdown.assert_called_once_with()

    def test_force_flush_fails_if_one_exporter_fails(self) -> None:
        a, b = MagicMock(), MagicMock()
        a.force_flush.return_value = False
        b.force_flush.return_value = True
        tee = otel.TeeLogExporter(exporters=[a, b])
        self.assertFalse(tee.force_flush())
        b.force_flush.assert_called_once()


class SetupLoggerTest(TestCase):
    def test_attaches_an_otel_logging_handler(self) -> None:
        name = "torchft_otel_test"
        env = {
            "TORCHFT_USE_OTEL": "true",
            # Nothing listens here; the batch export just fails in the background.
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9",
        }
        with patch.dict(os.environ, env), patch.dict(otel._LOGGER_PROVIDER, clear=True):
            otel.setup_logger(name)
            try:
                handlers = logging.getLogger(name).handlers
                self.assertTrue(any(isinstance(h, LoggingHandler) for h in handlers))
            finally:
                otel.shutdown()
                for h in list(logging.getLogger(name).handlers):
                    logging.getLogger(name).removeHandler(h)
