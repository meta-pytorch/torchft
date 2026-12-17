# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import concurrent
import threading
from contextlib import nullcontext
from datetime import timedelta
from typing import cast, Optional
from unittest import skipUnless, TestCase
from unittest.mock import create_autospec, MagicMock, patch, PropertyMock

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import ErrorType
from torch.distributed import ReduceOp, TCPStore
from torchft._torchft import QuorumResult
from torchft.checkpointing._rwlock import RWLock
from torchft.checkpointing.transport import CheckpointTransport
from torchft.manager import (
    _ManagedWork,
    Manager,
    MANAGER_ADDR_KEY,
    REPLICA_ID_KEY,
    WorldSizeMode,
)
from torchft.process_group import ManagedProcessGroup, ProcessGroup
from torchft.work import _DummyWork

# The PrivateUse1 backend's current name: "privateuseone", or e.g. "neuron"
# once an out-of-tree backend such as torch-neuronx has renamed it.
_PRIVATEUSE1: str = torch._C._get_privateuse1_backend_name()


HAS_RECONFIGURE: bool = hasattr(dist.ProcessGroup, "reconfigure")


def mock_should_commit(
    rank: int, step: int, should_commit: bool, timeout: timedelta
) -> bool:
    return should_commit


class TestManager(TestCase):
    store: TCPStore
    load_state_dict: MagicMock
    manager: Optional[Manager]

    def tearDown(self) -> None:
        # Manager cleanup might be handled by _create_manager
        if hasattr(self, "manager") and self.manager is not None:
            self.manager.shutdown(wait=False)

    def _create_manager(
        self,
        use_async_quorum: bool = True,
        min_replica_size: int = 2,
        world_size_mode: WorldSizeMode = WorldSizeMode.DYNAMIC,
        timeout: timedelta = timedelta(seconds=10),
        init_sync: bool = True,
        max_retries: Optional[int] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> Manager:
        if pg is None:
            pg = create_autospec(ProcessGroup)
            # pyrefly: ignore [missing-attribute]
            pg.errored.return_value = None

        self.store = TCPStore(
            host_name="localhost", port=0, is_master=True, wait_for_workers=False
        )
        self.store.set(MANAGER_ADDR_KEY, "dummy")
        self.store.set(REPLICA_ID_KEY, "dummy_id")
        with patch(
            "os.environ",
            {
                "MASTER_ADDR": "localhost",
                "MASTER_PORT": self.store.port,
                "RANK": "1",
                "WORLD_SIZE": "2",
            },
        ):
            self.load_state_dict = MagicMock()
            manager = Manager(
                # pyrefly: ignore [bad-argument-type]
                pg=pg,
                min_replica_size=min_replica_size,
                load_state_dict=self.load_state_dict,
                state_dict=lambda: {},
                use_async_quorum=use_async_quorum,
                world_size_mode=world_size_mode,
                timeout=timeout,
                init_sync=init_sync,
                max_retries=max_retries,
            )
            if isinstance(pg, MagicMock):
                # Mocked PGs have no peers to exchange reconfigure handles with.
                manager._reconfigure_pg = create_autospec(manager._reconfigure_pg)
            self.manager = manager
        return manager

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_manager(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()
        self.assertEqual(client_mock.call_count, 1)

    @skipUnless(HAS_RECONFIGURE, "requires native reconfiguration")
    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_native_process_group(self, client_mock: MagicMock) -> None:
        store = dist.HashStore()
        pg = dist.ProcessGroup(store, 0, 1)
        backend = dist.ProcessGroupGloo(store, 0, 1, enable_reconfigure=True)
        pg._set_default_backend(dist.ProcessGroup.BackendType.GLOO)
        pg._register_backend(
            torch.device("cpu"), dist.ProcessGroup.BackendType.GLOO, backend
        )
        self.addCleanup(pg.shutdown)
        manager = self._create_manager(
            pg=pg, min_replica_size=1, use_async_quorum=False, init_sync=False
        )
        client_mock().should_commit = mock_should_commit
        quorum: QuorumResult = QuorumResult()
        quorum.replica_rank = 0
        quorum.replica_world_size = 1
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 0
        quorum.max_replica_rank = 0
        quorum.max_world_size = 1
        quorum.heal = False

        def _quorum(reconfigure_handle: str, **kwargs: object) -> QuorumResult:
            quorum.reconfigure_handles = [reconfigure_handle]
            return quorum

        cast(MagicMock, client_mock()._quorum).side_effect = _quorum

        # A failed native reconfiguration must follow the usual retry path.
        quorum.quorum_id = 1
        with patch.object(
            dist.ProcessGroup, "reconfigure", side_effect=RuntimeError("failed")
        ):
            manager.start_quorum()
            manager.wait_quorum()
        self.assertIsNotNone(manager.errored())
        self.assertFalse(manager.should_commit())

        for generation in (2, 3):
            quorum.quorum_id = generation
            manager.start_quorum()
            tensor = torch.ones(1)
            self.assertTrue(manager.allreduce(tensor).wait())
            torch.testing.assert_close(tensor, torch.ones(1))
            self.assertTrue(manager.should_commit())
            self.assertIs(manager._pg, pg)
            self.assertEqual(ManagedProcessGroup(manager).getBackendName(), "gloo")

        quorum.quorum_id = 4
        manager.start_quorum()
        manager.allreduce(torch.ones(1)).wait()
        with patch.object(
            dist.ProcessGroupGloo,
            "get_error",
            return_value=ErrorType.COMM_ERROR,
        ):
            self.assertFalse(manager.should_commit())
        self.assertIsNotNone(manager.errored())

    def test_native_process_group_requires_support(self) -> None:
        with patch.object(
            dist.ProcessGroup,
            "supports_reconfigure",
            new_callable=PropertyMock,
            return_value=False,
            create=True,
        ):
            with self.assertRaisesRegex(ValueError, "enable_reconfigure=True"):
                Manager(
                    pg=dist.ProcessGroup(dist.HashStore(), 0, 1),
                    load_state_dict=None,
                    state_dict=None,
                    min_replica_size=1,
                )

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_state_dict(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()

        state_dict = manager.state_dict()
        self.assertEqual(
            state_dict,
            {
                "step": 0,
                "batches_committed": 0,
            },
        )

        manager.load_state_dict(
            {
                "step": 1234,
                "batches_committed": 2345,
            }
        )
        self.assertEqual(manager.current_step(), 1234)
        self.assertEqual(manager.batches_committed(), 2345)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_user_state_dict(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()

        self.assertEqual(
            manager._manager_state_dict(),
            {
                "user": {
                    "default": {},
                },
                "torchft": {
                    "step": 0,
                    "batches_committed": 0,
                },
            },
        )

        manager.register_state_dict_fn(
            "state",
            self.load_state_dict,
            lambda: {"new_state": 1},
        )

        self.assertEqual(
            manager._manager_state_dict(),
            {
                "user": {
                    "default": {},
                    "state": {"new_state": 1},
                },
                "torchft": {
                    "step": 0,
                    "batches_committed": 0,
                },
            },
        )

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_happy(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False

        client_mock()._quorum.return_value = quorum

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)
        self.assertEqual(manager.batches_committed(), 0)

        manager.start_quorum()
        manager.allreduce(torch.tensor([1.0])).wait()
        self.assertTrue(manager.should_commit())

        self.assertEqual(manager._quorum_id, 123)
        self.assertEqual(manager.current_step(), 1)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.call_count, 1)

        manager.start_quorum()
        self.assertEqual(manager.batches_committed(), 2)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_heal_sync(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(use_async_quorum=False)
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 20
        quorum.max_replica_rank = None
        quorum.max_world_size = 2
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        # forcible increment checkpoint server to compute correct address
        manager._checkpoint_transport.send_checkpoint(
            dst_ranks=[],
            step=quorum.max_step,
            state_dict=manager._manager_state_dict(),
            timeout=timedelta(seconds=10),
        )
        client_mock()._checkpoint_metadata.return_value = (
            manager._checkpoint_transport.metadata()
        )

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)

        self.assertEqual(manager.num_participants(), 0)
        self.assertEqual(manager.participating_rank(), None)

        manager.start_quorum()
        manager.allreduce(torch.tensor([1.0])).wait()
        self.assertFalse(manager._healing)
        self.assertTrue(manager.is_participating())
        self.assertEqual(manager.num_participants(), 2)
        self.assertTrue(manager.should_commit())

        self.assertEqual(manager._quorum_id, 123)
        self.assertEqual(manager.current_step(), 21)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.call_count, 1)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.return_value.get_future.call_count, 1)

        self.assertEqual(self.load_state_dict.call_count, 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_heal_async_not_enough_participants(
        self, client_mock: MagicMock
    ) -> None:
        manager = self._create_manager(use_async_quorum=True, min_replica_size=2)
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 20
        quorum.max_replica_rank = None
        quorum.max_world_size = 1
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        # forcible increment checkpoint server to compute correct address
        manager._checkpoint_transport.send_checkpoint(
            dst_ranks=[],
            step=quorum.max_step,
            state_dict=manager._manager_state_dict(),
            timeout=timedelta(seconds=10),
        )
        client_mock()._checkpoint_metadata.return_value = (
            manager._checkpoint_transport.metadata()
        )

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)

        manager.start_quorum()
        assert manager._quorum_future is not None
        manager._quorum_future.result()
        self.assertTrue(manager._healing)
        self.assertFalse(manager.is_participating())
        self.assertEqual(manager.num_participants(), 1)

        grad = torch.tensor([1.0])
        manager.allreduce(grad).wait()
        torch.testing.assert_close(grad, torch.zeros_like(grad))
        # don't commit since num_max < min_replica_size
        self.assertFalse(manager.should_commit())
        self.assertEqual(manager.current_step(), 20)

        self.assertEqual(manager._quorum_id, 123)
        self.assertEqual(manager.current_step(), 20)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.call_count, 1)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.return_value.get_future.call_count, 1)

        self.assertEqual(self.load_state_dict.call_count, 1)

        # failed to commit so no step
        quorum.heal = False
        manager.start_quorum()
        self.assertEqual(manager.current_step(), 20)
        self.assertEqual(manager.batches_committed(), 0)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_heal_async_zero_grad(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(use_async_quorum=True, min_replica_size=1)
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 20
        quorum.max_replica_rank = None
        quorum.max_world_size = 1
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        # forceable increment checkpoint server to compute correct address
        manager._checkpoint_transport.send_checkpoint(
            dst_ranks=[],
            step=quorum.max_step,
            state_dict=manager._manager_state_dict(),
            timeout=timedelta(seconds=10),
        )
        client_mock()._checkpoint_metadata.return_value = (
            manager._checkpoint_transport.metadata()
        )

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)

        manager.start_quorum()
        assert manager._quorum_future is not None
        manager._quorum_future.result()
        self.assertTrue(manager._healing)

        grad = torch.tensor([1.0])
        manager.allreduce(grad).wait()
        torch.testing.assert_close(grad, torch.zeros_like(grad))
        # don't commit since num_max < min_replica_size
        self.assertTrue(manager.should_commit())
        self.assertEqual(manager.num_participants(), 1)
        self.assertTrue(manager.current_step(), 21)

        self.assertEqual(manager._quorum_id, 123)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.call_count, 1)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.return_value.get_future.call_count, 1)

        self.assertEqual(self.load_state_dict.call_count, 1)

        # healed
        quorum.heal = False
        manager.start_quorum()
        self.assertEqual(manager.current_step(), 21)
        self.assertEqual(manager.batches_committed(), 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_init_sync_async_quorum(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(
            use_async_quorum=True, init_sync=True, min_replica_size=2
        )
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 0
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        manager._checkpoint_transport.send_checkpoint(
            dst_ranks=[],
            step=quorum.max_step,
            state_dict=manager._manager_state_dict(),
            timeout=timedelta(seconds=10),
        )
        client_mock()._checkpoint_metadata.return_value = (
            manager._checkpoint_transport.metadata()
        )

        # Step-0 init_sync must apply eagerly before forward so this replica
        # participates in step 0 without zeroing its gradients.
        manager.start_quorum()
        self.assertFalse(manager._healing)
        self.assertTrue(manager.is_participating())
        self.assertEqual(manager.num_participants(), 2)
        self.assertEqual(self.load_state_dict.call_count, 1)

        grad = torch.tensor([2.0])
        manager.allreduce(grad, reduce_op=ReduceOp.AVG).wait()
        torch.testing.assert_close(grad, torch.tensor([2.0]))

        self.assertTrue(manager.should_commit())
        self.assertEqual(manager.current_step(), 1)
        self.assertEqual(self.load_state_dict.call_count, 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_init_sync_async_quorum_recv_error(
        self, client_mock: MagicMock
    ) -> None:
        manager = self._create_manager(
            use_async_quorum=True, init_sync=True, min_replica_size=2
        )
        client_mock().should_commit = mock_should_commit

        transport = MagicMock(spec=CheckpointTransport)
        transport.recv_checkpoint.side_effect = RuntimeError("recv failure")
        manager._checkpoint_transport = transport

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 0
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        manager.start_quorum()
        self.assertTrue(manager._healing)
        self.assertFalse(manager.is_participating())
        self.assertIsNotNone(manager.errored())
        self.load_state_dict.assert_not_called()

        grad = torch.tensor([2.0])
        manager.allreduce(grad).wait()
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.call_count, 0)
        self.assertFalse(manager.should_commit())

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_init_sync_async_quorum_spare(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(
            use_async_quorum=True,
            init_sync=True,
            min_replica_size=2,
            world_size_mode=WorldSizeMode.FIXED_WITH_SPARES,
        )
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 2
        quorum.replica_world_size = 3
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 0
        quorum.max_replica_rank = 2
        quorum.max_world_size = 3
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        manager._checkpoint_transport.send_checkpoint(
            dst_ranks=[],
            step=quorum.max_step,
            state_dict=manager._manager_state_dict(),
            timeout=timedelta(seconds=10),
        )
        client_mock()._checkpoint_metadata.return_value = (
            manager._checkpoint_transport.metadata()
        )

        # Spare replicas (max_replica_rank >= min_replica_size) do not
        # participate and keep deferred async healing.
        manager.start_quorum()
        self.assertTrue(manager._healing)
        self.assertFalse(manager.is_participating())
        self.assertEqual(manager.num_participants(), 2)
        self.load_state_dict.assert_not_called()

        grad = torch.tensor([2.0])
        manager.allreduce(grad).wait()
        torch.testing.assert_close(grad, torch.zeros_like(grad))

        self.assertTrue(manager.should_commit())
        self.assertEqual(self.load_state_dict.call_count, 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_allreduce_error(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False

        client_mock()._quorum.return_value = quorum

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)

        manager.start_quorum()
        manager.allreduce(torch.tensor([1.0])).wait()
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.call_count, 1)

        # inject failure when work queued
        # pyrefly: ignore [missing-attribute]
        manager._pg.allreduce.side_effect = RuntimeError("injected failure")
        manager.allreduce(torch.tensor([1.0])).wait()
        self.assertTrue(manager._errored)
        # this should be skipped due to error
        manager.allreduce(torch.tensor([1.0])).wait()
        self.assertEqual(manager._pg.allreduce.call_count, 2)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.return_value.get_future.call_count, 1)

        self.assertFalse(manager.should_commit())
        self.assertTrue(manager._errored)

        # cleanup
        # pyrefly: ignore [missing-attribute]
        manager._pg.allreduce.side_effect = None

        # inject failure when worked waited
        quorum.max_step = 2

        manager.start_quorum()

        self.assertFalse(manager._errored)

        bad_fut = torch.futures.Future()
        bad_fut.set_exception(RuntimeError("injected failure"))
        # pyrefly: ignore [missing-attribute]
        manager._pg.allreduce.return_value.get_future.return_value = bad_fut
        manager.allreduce(torch.tensor([1.0])).wait()
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.allreduce.return_value.get_future.call_count, 2)
        self.assertTrue(manager._errored)
        self.assertFalse(manager.should_commit())
        self.assertTrue(manager._errored)

        # cleanup
        # pyrefly: ignore [missing-attribute]
        manager._pg.allreduce.reset_mock(return_value=True)

        # recover on next step
        quorum.max_step = 3

        manager.start_quorum()
        manager.allreduce(torch.tensor([1.0])).wait()
        self.assertTrue(manager.should_commit())

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_pg_errored(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False

        client_mock()._quorum.return_value = quorum

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)

        manager.start_quorum()

        injected_failure = RuntimeError("injected failure")

        # pyrefly: ignore [missing-attribute]
        manager._pg.errored.return_value = injected_failure

        self.assertFalse(manager.should_commit())
        assert manager._errored is not None
        self.assertEqual(manager._errored.original_exception, injected_failure)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(manager._pg.errored.call_count, 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_fixed_world_size(self, client_mock: MagicMock) -> None:
        # test active and spares
        for rank in [1, 2]:
            manager = self._create_manager(
                min_replica_size=2,
                world_size_mode=WorldSizeMode.FIXED_WITH_SPARES,
            )
            client_mock().should_commit = mock_should_commit

            quorum = QuorumResult()
            quorum.quorum_id = 123
            quorum.replica_rank = rank
            quorum.replica_world_size = 3
            quorum.recover_src_manager_address = "manager address"
            quorum.store_address = f"localhost:{self.store.port}"
            quorum.max_step = 1
            quorum.max_replica_rank = rank
            quorum.max_world_size = 3
            quorum.heal = False

            client_mock()._quorum.return_value = quorum

            self.assertEqual(manager._quorum_id, -1)
            self.assertEqual(manager.current_step(), 0)
            self.assertEqual(manager.batches_committed(), 0)

            manager.start_quorum()
            manager.allreduce(torch.tensor([1.0])).wait()

            self.assertEqual(manager.is_participating(), rank != 2)
            self.assertEqual(manager.num_participants(), 2)

            self.assertTrue(manager.should_commit())
            self.assertEqual(manager.batches_committed(), 2)
            self.assertEqual(manager.current_step(), 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_no_healing(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(
            min_replica_size=2,
        )
        client_mock().should_commit = mock_should_commit

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 0
        quorum.replica_world_size = 3
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 1
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = None
        quorum.max_world_size = 2
        quorum.heal = True
        client_mock()._quorum.return_value = quorum

        self.assertEqual(manager._quorum_id, -1)
        self.assertEqual(manager.current_step(), 0)
        self.assertEqual(manager.batches_committed(), 0)

        manager.start_quorum(allow_heal=False)
        manager.allreduce(torch.tensor([1.0])).wait()

        self.assertFalse(manager.is_participating())
        self.assertEqual(manager.num_participants(), 2)

        self.assertTrue(manager.should_commit())
        self.assertEqual(manager.batches_committed(), 2)
        self.assertEqual(manager.current_step(), 1)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_manager_report_error(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()

        self.assertIsNone(manager.errored())
        e = RuntimeError("some error")
        manager.report_error(e)
        error = manager.errored()
        assert error is not None
        self.assertIs(error.original_exception, e)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_manager_wrap_future(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()

        self.assertIsNone(manager.errored())

        fut = torch.futures.Future()
        wrapped_fut = manager.wrap_future(fut, 2)
        self.assertIsNone(manager.errored())

        e = RuntimeError("injected failure")
        # pyrefly: ignore [bad-argument-type]
        fut.set_exception(e)
        error = manager.errored()
        assert error is not None
        self.assertIs(error.original_exception, e)
        self.assertEqual(wrapped_fut.value(), 2)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_manager_wrap_future_timeout(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(timeout=timedelta(seconds=0.01))

        self.assertFalse(manager.errored())

        fut = torch.futures.Future()
        wrapped_fut = manager.wrap_future(fut, 2)
        wrapped_fut.wait()
        error = manager.errored()
        assert error is not None
        with self.assertRaisesRegex(
            TimeoutError, "future did not complete within.*0.01"
        ):
            raise error.original_exception

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_manager_numerics(self, client_mock: MagicMock) -> None:
        manager = self._create_manager()

        manager._quorum_future = quorum_future = MagicMock(
            spec=concurrent.futures.Future
        )
        manager._participating_replica_rank = 1
        manager._participating_replica_world_size = 5
        self.assertEqual(manager.num_participants(), 5)
        self.assertEqual(quorum_future.result.call_count, 1)
        self.assertEqual(manager.participating_rank(), 1)
        self.assertEqual(quorum_future.result.call_count, 2)

        # pyrefly: ignore [missing-attribute]
        manager._pg.allreduce.return_value = _DummyWork(None)

        self.assertTrue(manager.is_participating())

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.long):
            orig = torch.tensor([10], dtype=dtype)

            if torch.is_floating_point(orig):
                tensor = orig.clone()
                manager.allreduce(tensor).wait()
                torch.testing.assert_close(tensor, orig / 5)

                tensor = orig.clone()
                manager.allreduce(tensor, reduce_op=ReduceOp.AVG).wait()
                torch.testing.assert_close(tensor, orig / 5)

            for reduce_op in [
                ReduceOp.SUM,
                ReduceOp.MAX,
                ReduceOp.MIN,
                ReduceOp.PRODUCT,
            ]:
                tensor = orig.clone()
                manager.allreduce(tensor, reduce_op=reduce_op).wait()
                torch.testing.assert_close(tensor, orig)

        # check healing numerics
        manager._healing = True
        self.assertFalse(manager.is_participating())
        tensor = torch.tensor([1.0])
        work = manager.allreduce(tensor)
        work.wait()
        torch.testing.assert_close(tensor, torch.tensor([0.0]))

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_happy_timeouts(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(use_async_quorum=False)

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False

        client_mock()._quorum.return_value = quorum

        manager.start_quorum(timeout=timedelta(seconds=12))
        self.assertEqual(
            client_mock()._quorum.call_args.kwargs["timeout"], timedelta(seconds=12)
        )

        self.assertTrue(manager.should_commit(timeout=timedelta(seconds=23)))
        self.assertEqual(
            client_mock().should_commit.call_args.kwargs["timeout"],
            timedelta(seconds=23),
        )

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_skip_init(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(
            use_async_quorum=False,
            init_sync=False,
        )

        self.assertFalse(manager._init_sync)

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False

        client_mock()._quorum.return_value = quorum

        manager.start_quorum()
        self.assertEqual(client_mock()._quorum.call_args.kwargs["init_sync"], False)

        manager._init_sync = True
        manager.start_quorum()
        self.assertEqual(client_mock()._quorum.call_args.kwargs["init_sync"], True)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_checkpoint_errors(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(use_async_quorum=True)
        client_mock().should_commit = MagicMock(return_value=False)

        transport = MagicMock(spec=CheckpointTransport)
        transport.send_checkpoint.side_effect = RuntimeError("send failure")
        transport.recv_checkpoint.side_effect = RuntimeError("recv failure")
        manager._checkpoint_transport = transport

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 20
        quorum.max_replica_rank = None
        quorum.max_world_size = 2
        quorum.heal = True

        client_mock()._quorum.return_value = quorum

        manager.start_quorum()
        manager.wait_quorum()
        self.assertFalse(manager.should_commit())

        error = manager.errored()
        assert error is not None
        with self.assertRaisesRegex(RuntimeError, "recv failure"):
            raise error.original_exception

        # a worker that sends its checkpoint is at max_step
        quorum.max_step = manager.current_step()
        quorum.recover_dst_replica_ranks = [0]
        manager.start_quorum()
        manager.wait_quorum()
        self.assertFalse(manager.should_commit())

        error = manager.errored()
        assert error is not None
        with self.assertRaisesRegex(RuntimeError, "send failure"):
            raise error.original_exception

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_recovery_send_waits_for_the_training_stream(
        self, client_mock: MagicMock
    ) -> None:
        # The checkpoint for a recovering peer is sent from the quorum thread on
        # the recovery stream, while the state dict was written on the training
        # thread's stream. start_quorum records an event on the training stream
        # and the recovery stream waits on it before the send.
        manager = self._create_manager(use_async_quorum=True)
        recovery_stream = MagicMock()
        manager._recovery_stream = recovery_stream
        transport = MagicMock(spec=CheckpointTransport)
        manager._checkpoint_transport = transport
        order = MagicMock()
        order.attach_mock(recovery_stream.wait_event, "wait_event")
        order.attach_mock(transport.send_checkpoint, "send_checkpoint")

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 0
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        # a worker that sends its checkpoint is at max_step
        quorum.max_step = manager.current_step()
        quorum.max_replica_rank = 0
        quorum.max_world_size = 2
        quorum.heal = False
        quorum.recover_dst_replica_ranks = [1]
        client_mock()._quorum.return_value = quorum

        training_stream = MagicMock()
        accelerator = MagicMock()
        accelerator.is_available.return_value = True
        accelerator.current_device_index.return_value = 0
        accelerator.current_stream.return_value = training_stream
        with (
            patch("torchft.manager.torch.accelerator", accelerator),
            patch("torchft.manager.get_stream_context", return_value=nullcontext()),
        ):
            manager.start_quorum()
            manager.wait_quorum()

        self.assertIsNone(manager.errored())
        state_dict_ready = training_stream.record_event.return_value
        self.assertEqual(
            [c[0] for c in order.mock_calls], ["wait_event", "send_checkpoint"]
        )
        recovery_stream.wait_event.assert_called_once_with(state_dict_ready)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_send_checkpoint_step(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(use_async_quorum=True)
        client_mock().should_commit = mock_should_commit

        transport = MagicMock(spec=CheckpointTransport)
        manager._checkpoint_transport = transport

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 0
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False
        quorum.recover_dst_replica_ranks = [0]

        client_mock()._quorum.return_value = quorum

        # this worker is at max_step, its state is the checkpoint for max_step
        manager.start_quorum()
        manager.wait_quorum()
        self.assertEqual(transport.send_checkpoint.call_count, 1)
        self.assertEqual(transport.send_checkpoint.call_args.kwargs["step"], 0)
        self.assertTrue(manager.should_commit())
        self.assertEqual(manager.current_step(), 1)

        # A worker that is ahead of or behind max_step must not send its state
        # as the checkpoint for max_step.
        for max_step in (0, 2):
            quorum.max_step = max_step
            manager.start_quorum()
            manager.wait_quorum()
            self.assertEqual(transport.send_checkpoint.call_count, 1)
            self.assertFalse(manager.should_commit())

            error = manager.errored()
            assert error is not None
            with self.assertRaisesRegex(RuntimeError, "this worker is at step 1"):
                raise error.original_exception

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_state_dict_fn_calling_manager_errors(self, client_mock: MagicMock) -> None:
        """A state_dict fn that waits on the quorum (e.g. via the Optimizer
        wrapper's step()) reports an error instead of deadlocking the quorum
        thread."""
        for method_name, call_fn in [
            ("should_commit", lambda m: m.should_commit()),
            ("start_quorum", lambda m: m.start_quorum()),
            ("wait_quorum", lambda m: m.wait_quorum()),
            ("_apply_pending_state_dict", lambda m: m._apply_pending_state_dict()),
        ]:
            with self.subTest(method=method_name):
                manager = self._create_manager(use_async_quorum=True)
                self.addCleanup(manager.shutdown, wait=False)
                client_mock().should_commit = MagicMock(return_value=False)
                manager._checkpoint_transport = MagicMock(spec=CheckpointTransport)
                sentinel_event = MagicMock()
                manager._recovery_event = sentinel_event
                manager.register_state_dict_fn(
                    "calls_manager",
                    load_state_dict=lambda _: None,
                    state_dict=lambda fn=call_fn, m=manager: fn(m),
                )

                quorum = QuorumResult()
                quorum.quorum_id = 123
                quorum.replica_rank = 0
                quorum.replica_world_size = 2
                quorum.recover_src_manager_address = "manager address"
                quorum.store_address = f"localhost:{self.store.port}"
                quorum.max_step = manager.current_step()
                quorum.max_replica_rank = 0
                quorum.max_world_size = 2
                quorum.heal = False
                quorum.recover_dst_replica_ranks = [1]
                client_mock()._quorum.return_value = quorum

                manager.start_quorum()
                assert manager._quorum_future is not None
                done, _ = concurrent.futures.wait([manager._quorum_future], timeout=10)
                self.assertEqual(len(done), 1, "quorum thread deadlocked")
                self.assertIsNone(manager._quorum_thread_id)
                # should_commit must fail before touching recovery_event or RPCs
                if method_name == "should_commit":
                    sentinel_event.synchronize.assert_not_called()
                    client_mock().should_commit.assert_not_called()

                error = manager.errored()
                assert error is not None
                with self.assertRaisesRegex(
                    RuntimeError,
                    rf"Manager\.{method_name}\(\) was called from the quorum thread",
                ):
                    raise error.original_exception

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_configure_errors(self, client_mock: MagicMock) -> None:
        manager = self._create_manager(use_async_quorum=True)
        client_mock().should_commit = MagicMock(return_value=False)

        cast(MagicMock, manager._reconfigure_pg).side_effect = RuntimeError(
            "configure failure"
        )

        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.recover_src_replica_rank = 0
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 20
        quorum.max_replica_rank = None
        quorum.max_world_size = 2

        client_mock()._quorum.return_value = quorum

        manager.start_quorum()
        manager.wait_quorum()
        self.assertFalse(manager.should_commit())

        error = manager.errored()
        assert error is not None
        with self.assertRaisesRegex(RuntimeError, "configure failure"):
            raise error.original_exception

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_quorum_no_step(self, client_mock: MagicMock) -> None:
        # No replica group has all of its workers at one step (max_step is
        # -1): nothing participates, the collectives are skipped and every
        # commit fails until max_retries.
        for use_async_quorum in [True, False]:
            manager = self._create_manager(
                use_async_quorum=use_async_quorum, max_retries=1
            )
            client_mock().should_commit = mock_should_commit
            transport = MagicMock(spec=CheckpointTransport)
            manager._checkpoint_transport = transport

            quorum = QuorumResult()
            quorum.quorum_id = 123
            quorum.replica_rank = 1
            quorum.replica_world_size = 2
            quorum.store_address = f"localhost:{self.store.port}"
            quorum.max_step = -1
            quorum.max_replica_rank = None
            quorum.max_world_size = 0
            quorum.heal = False
            client_mock()._quorum.return_value = quorum

            for attempt in range(2):
                manager.start_quorum()
                manager.allreduce(torch.tensor([1.0])).wait()

                self.assertFalse(manager.is_participating())
                self.assertEqual(manager.num_participants(), 0)
                # pyrefly: ignore [missing-attribute]
                self.assertEqual(manager._pg.allreduce.call_count, 0)
                error = manager.errored()
                assert error is not None
                with self.assertRaisesRegex(
                    RuntimeError, "no replica group has all of its workers at one step"
                ):
                    raise error.original_exception

                if attempt == 0:
                    self.assertFalse(manager.should_commit())
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "exceeding max_retries=1"
                    ):
                        manager.should_commit()

            self.assertEqual(manager.current_step(), 0)
            self.assertEqual(manager._commit_failures, 2)
            transport.send_checkpoint.assert_not_called()
            transport.recv_checkpoint.assert_not_called()
            self.load_state_dict.assert_not_called()

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_max_retries(self, client_mock: MagicMock) -> None:
        # Create a manager with max_retries=2
        manager = self._create_manager(max_retries=2)

        # Setup quorum for testing
        quorum = QuorumResult()
        quorum.quorum_id = 123
        quorum.replica_rank = 1
        quorum.replica_world_size = 2
        quorum.recover_src_manager_address = "manager address"
        quorum.store_address = f"localhost:{self.store.port}"
        quorum.max_step = 1
        quorum.max_replica_rank = 1
        quorum.max_world_size = 2
        quorum.heal = False
        client_mock()._quorum.return_value = quorum

        # Make should_commit always return False to simulate failures
        client_mock().should_commit = MagicMock(return_value=False)

        # Start quorum
        manager.start_quorum()

        # First failure
        self.assertFalse(manager.should_commit())
        self.assertEqual(manager._commit_failures, 1)

        # Second failure
        self.assertFalse(manager.should_commit())
        self.assertEqual(manager._commit_failures, 2)

        # Third failure - should raise exception
        with self.assertRaises(RuntimeError) as context:
            manager.should_commit()

        self.assertIn("exceeding max_retries=2", str(context.exception))
        self.assertEqual(manager._commit_failures, 3)

        # Now test that success resets the counter
        manager._commit_failures = 2  # Reset to just before failure threshold
        client_mock().should_commit = MagicMock(return_value=True)  # Now succeed

        # This should succeed and reset the counter
        self.assertTrue(manager.should_commit())
        self.assertEqual(manager._commit_failures, 0)

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_state_dict_lock_allow_disallow(self, client_mock: MagicMock) -> None:
        """Test that allow_state_dict_read and disallow_state_dict_read methods work correctly."""
        manager = self._create_manager()

        # Initially, state dict read should be allowed
        self.assertTrue(manager._is_state_dict_read_allowed)

        # Test disallow_state_dict_read
        manager.disallow_state_dict_read()
        self.assertFalse(manager._is_state_dict_read_allowed)
        self.assertTrue(manager._state_dict_lock.w_locked())

        # Calling disallow_state_dict_read again should be a no-op
        manager.disallow_state_dict_read()
        self.assertFalse(manager._is_state_dict_read_allowed)
        self.assertTrue(manager._state_dict_lock.w_locked())

        # Test allow_state_dict_read
        manager.allow_state_dict_read()
        self.assertTrue(manager._is_state_dict_read_allowed)
        self.assertFalse(manager._state_dict_lock.w_locked())

        # Calling allow_state_dict_read again should be a no-op
        manager.allow_state_dict_read()
        self.assertTrue(manager._is_state_dict_read_allowed)
        self.assertFalse(manager._state_dict_lock.w_locked())

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_state_dict_lock_concurrent_access(self, client_mock: MagicMock) -> None:
        """Test that _state_dict_lock properly protects concurrent access to the state dictionary."""
        manager: Manager = self._create_manager()

        # Create flags for thread synchronization
        access_attempted: threading.Event = threading.Event()
        can_proceed: threading.Event = threading.Event()
        access_result: dict[str, bool] = {"succeeded": False}

        def try_access_state_dict() -> None:
            # Wait until the main thread signals it's ready
            nonlocal access_attempted, can_proceed, access_result, manager
            access_attempted.set()
            can_proceed.wait(timeout=1.0)

            # Try to access the state dict
            if manager._is_state_dict_read_allowed:
                access_result["succeeded"] = True

        # Start a thread that will try to access the state dict
        thread = threading.Thread(target=try_access_state_dict)
        thread.daemon = True
        thread.start()

        # Disallow state dict read
        manager.disallow_state_dict_read()
        self.assertFalse(manager._is_state_dict_read_allowed)

        # Wait for the thread to be ready
        access_attempted.wait(timeout=1.0)

        # Signal the thread to proceed while state dict read is disallowed
        can_proceed.set()
        thread.join(timeout=1.0)

        # The thread should not have been able to access the state dict
        self.assertFalse(access_result["succeeded"])

        # Reset for the second part of the test
        access_attempted.clear()
        can_proceed.clear()

        # Start another thread
        thread = threading.Thread(target=try_access_state_dict)
        thread.daemon = True
        thread.start()

        # Allow state dict read
        manager.allow_state_dict_read()
        self.assertTrue(manager._is_state_dict_read_allowed)

        # Wait for the thread to be ready
        access_attempted.wait(timeout=1.0)

        # Signal the thread to proceed while state dict read is allowed
        can_proceed.set()
        thread.join(timeout=1.0)

        # The thread should now have been able to access the state dict
        self.assertTrue(access_result["succeeded"])

    @patch("torchft.manager.ManagerClient", autospec=True)
    def test_manager_state_dict_with_lock(self, client_mock: MagicMock) -> None:
        """Test that _manager_state_dict properly uses the read lock."""
        manager = self._create_manager()

        # Replace the real RWLock with a mock to track lock acquisition
        original_lock = manager._state_dict_lock
        mock_lock = create_autospec(RWLock)
        mock_context = MagicMock()
        mock_lock.r_lock.return_value.__enter__ = lambda _: mock_context
        mock_lock.r_lock.return_value.__exit__ = lambda *args: None
        manager._state_dict_lock = mock_lock

        # Call _manager_state_dict
        result = manager._manager_state_dict()

        # Verify that r_lock was called
        mock_lock.r_lock.assert_called_once()

        # Restore the original lock
        manager._state_dict_lock = original_lock


class TestManagedWork(TestCase):
    """`_ManagedWork`'s callback chain when the underlying future completes only
    after the chain is built, e.g. from another thread as ProcessGroupBabyNCCL does."""

    class _PendingWork(dist._Work):
        """A `Work` whose future nobody has completed yet."""

        def __init__(self, fut: torch.futures.Future[object]) -> None:
            super().__init__()
            self._fut = fut

        def wait(self, timeout: Optional[timedelta] = None) -> bool:
            return True

        def block_current_stream(self, timeout: Optional[timedelta] = None) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def get_future(self) -> torch.futures.Future[object]:
            return self._fut

    def _manager(self) -> MagicMock:
        manager = create_autospec(Manager)
        # pass futures through unchanged so callback errors surface in the test
        manager.wrap_future = lambda fut, default, timeout=None: fut
        return manager

    def test_callback_runs_when_the_future_completes_after_the_chain_is_built(
        self,
    ) -> None:
        """Regression test: callbacks used to read the loop variable and hit the
        tail node, whose `_callback` is None."""
        pending: torch.futures.Future[object] = torch.futures.Future()
        work = _ManagedWork(self._manager(), self._PendingWork(pending), "initial")

        ran: list[object] = []

        def callback(fut: torch.futures.Future[object]) -> object:
            ran.append(fut.value())
            return "reduced"

        tail = work.get_future().then(callback)

        # builds the chain; `pending` is not complete so nothing can have run yet
        work.block_current_stream()
        self.assertEqual(ran, [])

        completer = threading.Thread(
            target=lambda: pending.set_result("from the process group")
        )
        completer.start()
        completer.join()

        self.assertEqual(ran, ["initial"], "the chained callback never ran")
        self.assertEqual(tail.wait(), "reduced")

    def test_a_two_callback_chain_runs_in_order(self) -> None:
        """Same as above, with a chain of two callbacks."""
        pending: torch.futures.Future[object] = torch.futures.Future()
        work = _ManagedWork(self._manager(), self._PendingWork(pending), 0)

        order: list[str] = []

        def first(fut: torch.futures.Future[object]) -> object:
            order.append("first")
            return 1

        def second(fut: torch.futures.Future[object]) -> object:
            order.append("second")
            return 2

        tail = work.get_future().then(first).then(second)
        work.block_current_stream()

        pending.set_result(None)

        self.assertEqual(order, ["first", "second"])
        self.assertEqual(tail.wait(), 2)

    def test_wait_passes_timeout_to_the_work(self) -> None:
        for timeout in (timedelta(milliseconds=100), timedelta(0)):
            with self.subTest(timeout=timeout):
                manager = self._manager()
                inner_work = MagicMock(spec=dist._Work)
                future: torch.futures.Future[object] = torch.futures.Future()
                future.set_result(None)
                inner_work.get_future.return_value = future
                work = _ManagedWork(manager, inner_work, None)

                self.assertTrue(work.wait(timeout=timeout))
                inner_work.wait.assert_called_once_with(timeout)
                manager.report_error.assert_not_called()

    def test_wait_without_timeout_omits_the_argument(self) -> None:
        manager = self._manager()
        inner_work = MagicMock(spec=dist._Work)
        future: torch.futures.Future[object] = torch.futures.Future()
        future.set_result(None)
        inner_work.get_future.return_value = future
        work = _ManagedWork(manager, inner_work, None)

        self.assertTrue(work.wait())
        inner_work.wait.assert_called_once_with()
        manager.report_error.assert_not_called()

    def _synchronize_on(self, device_type: Optional[str]) -> MagicMock:
        """Calls `synchronize()` with `device_type` as the current accelerator
        and returns the underlying work."""
        inner_work = MagicMock(spec=dist._Work)
        future: torch.futures.Future[object] = torch.futures.Future()
        future.set_result(None)
        inner_work.get_future.return_value = future
        # created without a stream so the mocked accelerator is never queried
        # for a real one
        work = _ManagedWork(self._manager(), inner_work, None)
        work._stream = None

        with (
            patch(
                "torchft.utils.torch.accelerator.is_available",
                return_value=device_type is not None,
            ),
            patch(
                "torchft.utils.torch.accelerator.current_accelerator",
                return_value=torch.device(device_type) if device_type else None,
            ),
        ):
            work.synchronize()

        self.assertTrue(work._is_set_future_callback_called)
        return inner_work

    def test_synchronize_blocks_stream_on_cuda(self) -> None:
        inner_work = self._synchronize_on("cuda")
        inner_work.block_current_stream.assert_called_once_with()

    def test_synchronize_uses_future_callback_on_other_devices(self) -> None:
        # Only CUDA implements the default Work.block_current_stream(); any
        # other accelerator, and CPU, only set up the future callback chain.
        for device_type in ("xpu", _PRIVATEUSE1, None):
            with self.subTest(device_type=device_type):
                inner_work = self._synchronize_on(device_type)
                inner_work.block_current_stream.assert_not_called()

    def test_wait_reports_timeout_error(self) -> None:
        manager = self._manager()
        manager._logger = MagicMock()
        inner_work = MagicMock(spec=dist._Work)
        error = RuntimeError("timed out")
        inner_work.wait.side_effect = error
        work = _ManagedWork(manager, inner_work, None)
        timeout = timedelta(milliseconds=100)

        self.assertFalse(work.wait(timeout=timeout))
        inner_work.wait.assert_called_once_with(timeout)
        manager.report_error.assert_called_once_with(error)
