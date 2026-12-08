# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from datetime import timedelta
from importlib.util import find_spec
from unittest import skipIf, skipUnless, TestCase

import torch
import torch.distributed as dist
from torch.distributed import TCPStore
from torchft.checkpointing.transport import CheckpointTransport
from torchft.checkpointing.transport_test import (
    make_state_dict,
    run_multi_recovery_test,
)
from torchft.process_group import ProcessGroupGloo, reconfigure_with_store


def _has_nixl() -> bool:
    return find_spec("nixl") is not None and (
        find_spec("torch.distributed._transport") is not None
    )


# NIXL plugin for the test; LIBFABRIC on hosts with EFA.
_PLUGIN: str = os.environ.get("TORCHFT_TEST_NIXL_PLUGIN", "UCX")


def _device() -> torch.device:
    accelerator = torch.accelerator.current_accelerator()
    return torch.device("cpu") if accelerator is None else accelerator


class DistTransportTest(TestCase):
    """
    Accelerators whose ``data_ptr()`` is not the device address (AWS Neuron)
    need their backend to call
    ``torch.distributed._transport.register_device_address`` first.
    """

    def tearDown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()

    def _run(self, device: torch.device, inplace: bool) -> None:
        from torchft.checkpointing.dist_transport import DistTransport

        store: TCPStore = TCPStore(
            host_name="localhost", port=0, is_master=True, wait_for_workers=False
        )

        def init(rank: int, world_size: int) -> CheckpointTransport[dict[str, object]]:
            if device.type != "cpu":
                torch.accelerator.set_device_index(rank)
            pg = ProcessGroupGloo()
            reconfigure_with_store(
                pg, f"localhost:{store.port}/prefix", rank, world_size
            )
            return DistTransport[dict[str, object]](
                pg,
                timeout=timedelta(seconds=10),
                device=device,
                state_dict=(lambda: make_state_dict(device)) if inplace else None,
                control_device=torch.device("cpu"),
                transport_options={
                    "agent_name": f"rank{rank}",
                    "plugin": _PLUGIN,
                },
            )

        run_multi_recovery_test(self, init, device=device)

    @skipIf(sys.platform == "darwin", "not passing on mac")
    @skipUnless(_has_nixl(), "needs NIXL and torch.distributed._transport")
    def test_dist_transport_nixl_cpu(self) -> None:
        self._run(torch.device("cpu"), inplace=False)

    @skipUnless(_has_nixl(), "needs NIXL and torch.distributed._transport")
    @skipUnless(torch.accelerator.device_count() >= 3, "need three accelerators")
    def test_dist_transport_nixl_accelerator(self) -> None:
        self._run(_device(), inplace=False)

    @skipUnless(_has_nixl(), "needs NIXL and torch.distributed._transport")
    @skipUnless(torch.accelerator.device_count() >= 3, "need three accelerators")
    def test_dist_transport_nixl_accelerator_inplace(self) -> None:
        self._run(_device(), inplace=True)
