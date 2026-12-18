# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import logging
import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
from datetime import timedelta
from enum import auto, Enum
from typing import (
    Any,
    cast,
    Dict,
    Generator,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    TypeVar,
)
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.distributed as dist
from parameterized import parameterized
from torch import nn, optim
from torch._dynamo.utils import timed
from torchft._torchft import LighthouseServer
from torchft.checkpointing import HTTPTransport
from torchft.ddp import DistributedDataParallel
from torchft.local_sgd import DiLoCo, LocalSGD
from torchft.manager import Manager
from torchft.optim import OptimizerWrapper
from torchft.process_group import (
    FakeProcessGroupWrapper,
    ProcessGroupBabyNCCL,
    ProcessGroupDummy,
    ProcessGroupGloo,
)

logging.basicConfig(level=logging.INFO)
logger: logging.Logger = logging.getLogger(__name__)


class MyModel(nn.Module):
    def __init__(self, in_dim: int = 3, out_dim: int = 4) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.layers = nn.ModuleList(
            [
                nn.Linear(in_dim, 8),
                nn.ReLU(),
                nn.Linear(8, out_dim),
                nn.ReLU(),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def get_rand_inputs(
        self, batch_size: int, device: torch.device = torch.device("cpu")
    ) -> torch.Tensor:
        return torch.rand(batch_size, self.in_dim, device=device)

    def get_rand_labels(
        self, batch_size: int, device: torch.device = torch.device("cpu")
    ) -> torch.Tensor:
        return torch.randint(3, (batch_size,), device=device)


def _same_init_model() -> "MyModel":
    """A MyModel with the same weights in every replica, so tests with
    init_sync=False start in sync.

    The weights come from a generator of its own, not torch's global RNG.
    Replicas are threads in one process, so seeding the global RNG and then
    building the model is not enough: any other thread drawing from it in
    between (another replica's training loop, or a thread a previous test left
    running) gives this replica different weights.
    """
    m = MyModel()
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for p in m.parameters():
            p.uniform_(-0.5, 0.5, generator=generator)
    return m


class InjectedFailure(Exception):
    pass


class EventInjectorEvent(Enum):
    # Crashes a rank
    Failure = auto()
    # Used to wait for a rank to reach a certain step before continuing.
    # Users need to make sure the size of the barrier is appropriately set.
    Barrier = auto()
    # Fails the allreduce call made by a rank
    AllreduceFailure = auto()


class EventInjectorInfo:
    def __init__(self, event: EventInjectorEvent, data: object) -> None:
        self.event = event
        self.data = data


class EventInjector:
    def __init__(self) -> None:
        self._pg: Optional[FakeProcessGroupWrapper] = None
        self._lock = threading.Lock()
        self._events: Dict[Tuple[int, int], EventInjectorInfo] = {}
        self.count: dict[EventInjectorEvent, int] = defaultdict(int)

    def set_pg(self, pg: FakeProcessGroupWrapper) -> None:
        with self._lock:
            self._pg = pg

    def fail_at(self, rank: int, step: int) -> "EventInjector":
        with self._lock:
            assert (rank, step) not in self._events
            self._events[(rank, step)] = EventInjectorInfo(
                EventInjectorEvent.Failure, None
            )
            return self

    def fail_allreduce_at(self, rank: int, step: int) -> "EventInjector":
        with self._lock:
            assert (rank, step) not in self._events
            self._events[(rank, step)] = EventInjectorInfo(
                EventInjectorEvent.AllreduceFailure, None
            )
            return self

    def barrier_at(
        self, rank: int, step: int, barrier: threading.Barrier
    ) -> "EventInjector":
        with self._lock:
            assert (rank, step) not in self._events
            self._events[(rank, step)] = EventInjectorInfo(
                EventInjectorEvent.Barrier, barrier
            )
            return self

    def check(self, rank: int, step: int) -> None:
        with self._lock:
            key = (rank, step)
            if key in self._events:
                event_info = self._events.pop(key)

                self.count[event_info.event] += 1

                if event_info.event == EventInjectorEvent.Failure:
                    print(f"injecting failure {rank=} {step=}")
                    raise InjectedFailure(f"injected failure {rank=} {step=}")

                if event_info.event == EventInjectorEvent.AllreduceFailure:
                    print(f"injecting allreduce failure {rank=} {step=}")
                    assert self._pg is not None
                    self._pg.report_future_error(
                        RuntimeError("injected allreduce error")
                    )
                    return

                if event_info.event == EventInjectorEvent.Barrier:
                    print(f"waiting for barrier {rank=} {step=}")
                    cast(threading.Barrier, event_info.data).wait()
                    return

                raise RuntimeError(f"unknown event {event_info.event}")


# R for an arbitrary return type
R = TypeVar("R", covariant=True)


class TrainLoop(Protocol[R]):
    def __call__(
        self,
        rank: int,
        store_port: int,
        device: torch.device,
        runner: "Runner",
        train_loop_args: dict[str, Any] = field(default_factory=dict),
    ) -> R: ...


@dataclass
class Runner:
    replica_id: int
    num_replicas: int
    lighthouse_address: str
    event_injector: EventInjector
    train_loop: TrainLoop[object]

    use_cuda: bool = False
    world_size: int = 1
    attempts: int = 3
    manager_args: Dict[str, Any] = field(default_factory=dict)
    train_loop_args: Dict[str, Any] = field(default_factory=dict)

    def _replica_main(self) -> List[object]:
        store = dist.TCPStore(
            host_name="localhost",
            port=0,
            is_master=True,
            wait_for_workers=False,
        )

        with ThreadPoolExecutor(
            max_workers=self.world_size, thread_name_prefix=f"replica{self.replica_id}"
        ) as executor:
            futures = []
            for rank in range(self.world_size):
                if self.use_cuda:
                    num_cuda_devices = torch.cuda.device_count()
                    assert num_cuda_devices >= self.num_replicas
                    device_index = (
                        num_cuda_devices // self.num_replicas
                    ) * self.replica_id + rank
                    device = torch.device(f"cuda:{device_index}")
                else:
                    device = torch.device("cpu")

                futures.append(
                    executor.submit(
                        self.train_loop,
                        rank=rank,
                        store_port=store.port,
                        device=device,
                        runner=self,
                        train_loop_args=self.train_loop_args,
                    )
                )

            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    logger.exception(f"worker {self.replica_id=} threw exception: {e}")
                    raise

            return [fut.result() for fut in futures]

    def run_replica(self) -> List[object]:
        for i in range(self.attempts):
            try:
                print(
                    f"starting replica group {self.replica_id=} {self.world_size=} attempt {i}"
                )
                return self._replica_main()
            except InjectedFailure as e:
                print("got injected failure", i, e)
                if i == self.attempts - 1:
                    raise
                continue

        raise RuntimeError("ran out of attempts")


def ddp_train_loop(
    rank: int,
    store_port: int,
    device: torch.device,
    runner: Runner,
    train_loop_args: dict[str, Any] = {},
) -> Dict[str, Dict[str, object]]:
    with ExitStack() as stack:

        def load_state_dict(state_dict: Dict[str, Dict[str, object]]) -> None:
            m.load_state_dict(state_dict["model"])
            optimizer.load_state_dict(state_dict["optim"])

        def state_dict() -> Dict[str, Dict[str, object]]:
            return {
                "model": m.state_dict(),
                "optim": optimizer.state_dict(),
            }

        print(f"worker {runner.replica_id=} {rank=} {runner.world_size=} starting")

        pg: dist.ProcessGroup
        native_store = train_loop_args.get("native_store")
        if native_store is None:
            pg = ProcessGroupGloo(
                timeout=train_loop_args.get("pg_timeout", timedelta(seconds=60))
            )
        else:
            # Independent connections are needed for concurrent Store waits.
            native_store = dist.TCPStore(
                "localhost", native_store.port, is_master=False, wait_for_workers=False
            )
            native_store = dist.PrefixStore(f"native/{rank}", native_store)
            pg = dist.ProcessGroup(native_store, runner.replica_id, runner.num_replicas)
            backend = dist.ProcessGroupGloo(
                native_store,
                runner.replica_id,
                runner.num_replicas,
                enable_reconfigure=True,
            )
            pg._set_default_backend(dist.ProcessGroup.BackendType.GLOO)
            pg._register_backend(
                torch.device("cpu"), dist.ProcessGroup.BackendType.GLOO, backend
            )
            stack.callback(pg.shutdown)
        manager = Manager(
            pg=pg,
            min_replica_size=2,
            load_state_dict=load_state_dict,
            state_dict=state_dict,
            replica_id=str(runner.replica_id),
            store_addr="localhost",
            store_port=store_port,
            rank=rank,
            world_size=runner.world_size,
            lighthouse_addr=runner.lighthouse_address,
            port=19530 + runner.replica_id,
            **runner.manager_args,
        )
        stack.callback(lambda: manager.shutdown(wait=False))

        m: nn.Module = _same_init_model()

        m: nn.Module = DistributedDataParallel(manager, m)
        optimizer: optim.Optimizer = OptimizerWrapper(
            manager, optim.Adam(m.parameters())
        )
        criterion = nn.CrossEntropyLoss()

        while True:
            inputs = torch.rand(2, 3)
            labels = torch.randint(4, (2,))

            optimizer.zero_grad()
            out = m(inputs)
            loss = criterion(out, labels)

            loss.backward()

            optimizer.step()

            if manager.current_step() >= 4:
                break

            runner.event_injector.check(rank, manager.current_step())

        # return state_dict so we can check consistency
        return state_dict()


class CountingWorker:
    """
    A worker without a model. Its state is the number of steps that it
    committed. That is the step of its manager, unless the worker recovered
    from the state of another step.
    """

    def __init__(
        self,
        replica_id: int,
        rank: int,
        world_size: int,
        store_port: int,
        lighthouse_address: str,
        use_async_quorum: bool,
    ) -> None:
        self.commits = 0
        self.manager = Manager(
            pg=ProcessGroupDummy(0, 1),
            min_replica_size=1,
            load_state_dict=self._load_state_dict,
            state_dict=self._state_dict,
            replica_id=str(replica_id),
            store_addr="localhost",
            store_port=store_port,
            rank=rank,
            world_size=world_size,
            lighthouse_addr=lighthouse_address,
            use_async_quorum=use_async_quorum,
            # A fetch from a rank that doesn't send its checkpoint fails after
            # the timeout of the transport. That must be before the commit
            # vote of the other rank of the replica group times out.
            timeout=timedelta(seconds=30),
            checkpoint_transport=HTTPTransport(
                timeout=timedelta(seconds=5), num_chunks=0
            ),
        )

    def _load_state_dict(self, state_dict: Dict[str, int]) -> None:
        self.commits = state_dict["commits"]

    def _state_dict(self) -> Dict[str, int]:
        return {"commits": self.commits}

    def step(self, quorums: threading.Barrier, error: bool = False) -> None:
        self.manager.start_quorum()
        # This stands in for the collectives of a step: no rank votes to
        # commit before all ranks have their quorum and finished recovering.
        self.manager.wait_quorum()
        quorums.wait(timeout=60)
        if error:
            self.manager.report_error(RuntimeError("injected error"))
        if self.manager.should_commit():
            self.commits += 1


class ManagerIntegTest(TestCase):
    @contextmanager
    def assertElapsedLessThan(
        self, timeout: float, msg: str = ""
    ) -> Generator[None, None, None]:
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, timeout, msg)

    def test_ddp_healthy(self) -> None:
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        num_replicas = 2
        futures = []

        with ThreadPoolExecutor(max_workers=num_replicas) as executor:
            for replica_id in range(num_replicas):
                event_injector = EventInjector()
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=event_injector,
                    train_loop=ddp_train_loop,
                )
                futures.append(executor.submit(runner.run_replica))

        state_dicts = []

        for fut in as_completed(futures):
            state_dicts.append(fut.result())

        lighthouse.shutdown()

        for state_dict in state_dicts:
            torch.testing.assert_close(state_dict, state_dicts[0])

    @parameterized.expand(
        [
            (
                "async_quorum",
                True,
                False,
            ),
            (
                "sync_quorum",
                False,
                False,
            ),
            ("native_async_quorum", True, True),
            ("native_sync_quorum", False, True),
        ]
    )
    def test_ddp_recovery(
        self,
        name: str,
        use_async_quorum: bool,
        native: bool,
    ) -> None:
        if native and not hasattr(dist.ProcessGroup, "reconfigure"):
            self.skipTest("requires native process group reconfiguration")
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        num_replicas = 2
        native_store = (
            dist.TCPStore("localhost", 0, is_master=True, wait_for_workers=False)
            if native
            else None
        )
        futures = []

        event_injectors = [
            EventInjector(),
            EventInjector().fail_at(0, 2),
        ]

        with ThreadPoolExecutor(max_workers=num_replicas) as executor:
            for replica_id, event_injector in zip(range(num_replicas), event_injectors):
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=event_injector,
                    manager_args={
                        "use_async_quorum": use_async_quorum,
                    },
                    train_loop=ddp_train_loop,
                    train_loop_args={"native_store": native_store},
                )
                futures.append(executor.submit(runner.run_replica))

            state_dicts = []

            for fut in as_completed(futures):
                try:
                    state_dicts.append(fut.result())
                except Exception as e:
                    print(e)
                    raise

        lighthouse.shutdown()

        for state_dict in state_dicts:
            torch.testing.assert_close(state_dict, state_dicts[0])

        self.assertEqual(event_injectors[1].count[EventInjectorEvent.Failure], 1)

    def test_ddp_skip_init_sync(
        self,
    ) -> None:
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        num_replicas = 2
        futures = []

        # no failures
        event_injectors = [
            EventInjector(),
            EventInjector(),
        ]

        with ThreadPoolExecutor(max_workers=num_replicas) as executor:
            for replica_id, event_injector in zip(range(num_replicas), event_injectors):
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=event_injector,
                    manager_args={
                        "use_async_quorum": False,
                        "init_sync": False,
                    },
                    train_loop=ddp_train_loop,
                )
                futures.append(executor.submit(runner.run_replica))

            state_dicts = []

            for fut in as_completed(futures):
                try:
                    state_dicts.append(fut.result())
                except Exception as e:
                    print(e)
                    raise

        lighthouse.shutdown()

        for state_dict in state_dicts:
            torch.testing.assert_close(state_dict, state_dicts[0])

    def test_ddp_recovery_multi_rank(self) -> None:
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        num_replicas = 2
        world_size = 2
        futures = []

        event_injectors = [
            EventInjector(),
            EventInjector().fail_at(0, 2).fail_at(1, 2),
        ]

        with ThreadPoolExecutor(max_workers=num_replicas) as executor:
            for replica_id, event_injector in zip(range(num_replicas), event_injectors):
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=event_injector,
                    world_size=world_size,
                    train_loop=ddp_train_loop,
                )
                futures.append(executor.submit(runner.run_replica))

            state_dicts = []

            for fut in as_completed(futures):
                try:
                    state_dicts.append(fut.result())
                except Exception as e:
                    print(e)
                    raise

        lighthouse.shutdown()

        for state_dict in state_dicts:
            torch.testing.assert_close(state_dict, state_dicts[0])

    @parameterized.expand(
        [
            ("async_quorum", True),
            ("sync_quorum", False),
        ]
    )
    def test_ddp_recovery_multi_rank_recv_failure(
        self, name: str, use_async_quorum: bool
    ) -> None:
        """
        End to end check that a replica group never commits with its ranks at
        different steps. Without the step checks of the ManagerServer this
        only fails when the healed rank requests the next quorum last, which
        is a race. The checks that don't depend on that order are
        test_get_quorum_different_steps and test_should_commit_different_steps
        in src/manager.rs.
        """
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        self.addCleanup(lighthouse.shutdown)
        num_replicas = 2
        world_size = 2
        futures = []

        event_injectors = [
            EventInjector(),
            EventInjector().fail_at(0, 2).fail_at(1, 2),
        ]

        # Fail the first checkpoint that the restarted replica group fetches,
        # so only one of its two ranks can heal. The checkpoints fetched for
        # init_sync are at step 0.
        recv_checkpoint = HTTPTransport.recv_checkpoint
        recv_lock = threading.Lock()
        recv_failures = []

        def recv_checkpoint_fail_once(
            self: HTTPTransport[object],
            src_rank: int,
            metadata: str,
            step: int,
            timeout: timedelta,
        ) -> object:
            with recv_lock:
                fail = step > 0 and len(recv_failures) == 0
                if fail:
                    recv_failures.append(step)
            if fail:
                raise RuntimeError("injected recv_checkpoint failure")
            return recv_checkpoint(self, src_rank, metadata, step, timeout)

        with (
            patch.object(HTTPTransport, "recv_checkpoint", recv_checkpoint_fail_once),
            self.assertLogs("torchft_commits", level="INFO") as commit_logs,
            ThreadPoolExecutor(max_workers=num_replicas) as executor,
        ):
            for replica_id, event_injector in zip(range(num_replicas), event_injectors):
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=event_injector,
                    world_size=world_size,
                    manager_args={
                        "use_async_quorum": use_async_quorum,
                    },
                    train_loop=ddp_train_loop,
                    # A rank that knows it failed to heal skips the allreduce,
                    # its peer in the other replica group then waits this long.
                    train_loop_args={"pg_timeout": timedelta(seconds=5)},
                )
                futures.append(executor.submit(runner.run_replica))

            state_dicts = []

            for fut in as_completed(futures):
                try:
                    state_dicts.append(fut.result())
                except Exception as e:
                    print(e)
                    raise

        self.assertEqual(len(recv_failures), 1)

        # Only one rank of the restarted replica group heals at first, so its
        # ranks are at different steps. The replica group must not commit like
        # that and must recover as a whole instead.
        commits: Dict[Tuple[str, int], List[Tuple[int, bool]]] = defaultdict(list)
        for record in commit_logs.records:
            # pyrefly: ignore [missing-attribute]
            key = (record.replica_id, record.rank)
            # pyrefly: ignore [missing-attribute]
            commits[key].append((record.step, record.commit_result))
        for replica_id in range(num_replicas):
            rank0, rank1 = commits[(str(replica_id), 0)], commits[(str(replica_id), 1)]
            self.assertEqual(len(rank0), len(rank1))
            for (step0, committed), (step1, _) in zip(rank0, rank1):
                if committed:
                    self.assertEqual(step0, step1)

        for state_dict in state_dicts:
            torch.testing.assert_close(state_dict, state_dicts[0])

    @parameterized.expand(
        [
            ("async_quorum", True),
            ("sync_quorum", False),
        ]
    )
    def test_recovery_from_ranks_at_different_steps(
        self, name: str, use_async_quorum: bool
    ) -> None:
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        self.addCleanup(lighthouse.shutdown)
        world_size = 2
        stores: List[dist.TCPStore] = []

        def start_replica(replica_id: int) -> List[CountingWorker]:
            stores.append(
                dist.TCPStore(
                    host_name="localhost",
                    port=0,
                    is_master=True,
                    wait_for_workers=False,
                )
            )
            workers = []
            for rank in range(world_size):
                worker = CountingWorker(
                    replica_id=replica_id,
                    rank=rank,
                    world_size=world_size,
                    store_port=stores[-1].port,
                    lighthouse_address=lighthouse.address(),
                    use_async_quorum=use_async_quorum,
                )
                self.addCleanup(worker.manager.shutdown, wait=False)
                workers.append(worker)
            return workers

        def step(
            workers: List[CountingWorker], errors: Tuple[CountingWorker, ...] = ()
        ) -> None:
            quorums = threading.Barrier(len(workers))
            with ThreadPoolExecutor(max_workers=len(workers)) as executor:
                futures = [
                    executor.submit(worker.step, quorums, error=worker in errors)
                    for worker in workers
                ]
                for fut in futures:
                    fut.result()

        def steps(workers: List[CountingWorker]) -> List[int]:
            return [worker.manager.current_step() for worker in workers]

        replica0 = start_replica(0)
        replica1 = start_replica(1)

        # Replica group 1 falls one step behind.
        step(replica0 + replica1)
        step(replica0 + replica1, errors=(replica1[1],))
        self.assertEqual(steps(replica0), [2, 2])
        self.assertEqual(steps(replica1), [1, 1])

        # Replica group 1 recovers, but the checkpoint fetch of its rank 1
        # fails, so its ranks are at different steps.
        with patch.object(
            replica1[1].manager._checkpoint_transport,
            "recv_checkpoint",
            side_effect=RuntimeError("injected recv_checkpoint failure"),
        ):
            step(replica0 + replica1)
        self.assertEqual(steps(replica1), [2, 1])

        # Replica group 0 restarts from scratch. It must not recover from
        # replica group 1, whose rank 0 is ahead of its rank 1. Replica group
        # 1 recovers from it instead, and both commit that step.
        for worker in replica0:
            worker.manager.shutdown(wait=False)
        replica0 = start_replica(0)
        with self.assertLogs("torchft.manager", level="ERROR") as logs:
            step(replica0 + replica1)

        # both ranks of replica group 1 say that they go back to step 0, as
        # an error since they lose steps
        self.assertEqual(
            sum("recovering to an older step" in line for line in logs.output), 2
        )
        for worker in replica0 + replica1:
            # the state of a rank is the state of its step
            self.assertEqual(worker.commits, worker.manager.current_step())
        self.assertEqual(steps(replica0), [1, 1])
        self.assertEqual(steps(replica1), [1, 1])

    def test_quorum_timeout(self) -> None:
        with ExitStack() as stack:
            lighthouse = LighthouseServer(
                bind="[::]:0",
                min_replicas=2,
            )
            stack.callback(lighthouse.shutdown)

            store = dist.TCPStore(
                host_name="localhost",
                port=0,
                is_master=True,
                wait_for_workers=False,
            )

            pg = ProcessGroupGloo()
            manager = Manager(
                pg=pg,
                min_replica_size=2,
                load_state_dict=lambda x: None,
                state_dict=lambda: None,
                store_addr="localhost",
                store_port=store.port,
                rank=0,
                world_size=2,
                lighthouse_addr=lighthouse.address(),
                port=19530,
                use_async_quorum=False,
            )
            stack.callback(lambda: manager.shutdown(wait=False))

            with self.assertElapsedLessThan(1.0):
                with self.assertRaisesRegex(
                    TimeoutError,
                    "status: Cancelled, message.*Timeout expired",
                ):
                    manager.start_quorum(timeout=timedelta(seconds=0.01))

            with self.assertElapsedLessThan(1.0):
                with self.assertRaisesRegex(
                    TimeoutError,
                    "status: Cancelled, message.*Timeout expired",
                ):
                    manager.should_commit(timeout=timedelta(seconds=0.01))

    @parameterized.expand(
        [
            (True,),  # Test with CUDA
            (False,),  # Test without CUDA (CPU)
        ]
    )
    def test_manager_allreduce(self, use_cuda: bool) -> None:
        # Skip the test if use_cuda is True and there are not enough GPUs
        if use_cuda and torch.cuda.device_count() < 2:
            self.skipTest("Not enough GPUs for CUDA test")

        # manager supports allreduce but we found an issue where the future callback is getting called
        # before the allreduce is complete. This test is to ensure that the callback has stream synchronization
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        num_replicas = 2
        futures = []

        with ThreadPoolExecutor(max_workers=num_replicas) as executor:
            for replica_id in range(num_replicas):
                event_injector = EventInjector()
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=event_injector,
                    train_loop=all_reduce_callback,
                    use_cuda=use_cuda,
                )
                futures.append(executor.submit(runner.run_replica))

        results = []
        for fut in as_completed(futures):
            try:
                results.append(fut.result()[0])
            except Exception as e:
                print(e, flush=True)
                traceback.print_exc()
                raise

        lighthouse.shutdown()

        print(results)
        r0, r1 = results
        torch.testing.assert_close(r0, r1, check_device=False)

    @parameterized.expand(
        [
            ("async_quorum", True),
            ("sync_quorum", False),
        ]
    )
    def test_init_sync_multi_rank_source_and_step0_grads(
        self, name: str, use_async_quorum: bool
    ) -> None:
        lighthouse = LighthouseServer(
            bind="[::]:0",
            min_replicas=2,
        )
        self.addCleanup(lighthouse.shutdown)
        num_replicas = 2
        world_size = 2

        with ThreadPoolExecutor(max_workers=num_replicas) as executor:
            futures = {}
            for replica_id in range(num_replicas):
                runner = Runner(
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                    lighthouse_address=lighthouse.address(),
                    event_injector=EventInjector(),
                    world_size=world_size,
                    manager_args={
                        "use_async_quorum": use_async_quorum,
                        "init_sync": True,
                    },
                    train_loop=init_sync_step0_loop,
                )
                futures[replica_id] = executor.submit(runner.run_replica)

            for replica_id, fut in futures.items():
                rank_results = cast(
                    List[Tuple[Dict[str, int], Dict[str, int], torch.Tensor]],
                    fut.result(),
                )
                self.assertEqual(len(rank_results), world_size)
                for rank, (state_before, state_after, reduced) in enumerate(
                    rank_results
                ):
                    expected_state = {"origin": 0, "rank": rank}
                    self.assertEqual(
                        state_before,
                        expected_state,
                        f"{replica_id=} {rank=} mixed or deferred init_sync state",
                    )
                    self.assertEqual(state_after, expected_state)
                    torch.testing.assert_close(reduced, torch.tensor([15.0]))


def init_sync_step0_loop(
    rank: int,
    store_port: int,
    device: torch.device,
    runner: Runner,
    train_loop_args: Optional[dict[str, Any]] = None,
) -> Tuple[Dict[str, int], Dict[str, int], torch.Tensor]:
    with ExitStack() as stack:
        state = {"origin": runner.replica_id, "rank": rank}

        def load_state_dict(sd: Dict[str, int]) -> None:
            state.clear()
            state.update(sd)

        manager = Manager(
            pg=ProcessGroupGloo(),
            min_replica_size=2,
            load_state_dict=load_state_dict,
            state_dict=lambda: dict(state),
            replica_id=str(runner.replica_id),
            store_addr="localhost",
            store_port=store_port,
            rank=rank,
            world_size=runner.world_size,
            lighthouse_addr=runner.lighthouse_address,
            timeout=timedelta(seconds=10),
            quorum_timeout=timedelta(seconds=10),
            **runner.manager_args,
        )
        stack.callback(lambda: manager.shutdown(wait=False))

        manager.start_quorum()
        state_before = dict(state)
        grad = torch.tensor([10.0 * (runner.replica_id + 1)], dtype=torch.float32)
        manager.allreduce(grad, reduce_op=dist.ReduceOp.AVG).wait()
        assert manager.should_commit()
        return state_before, dict(state), grad
    raise AssertionError("unreachable")


def all_reduce_callback(
    rank: int,
    store_port: int,
    device: torch.device,
    runner: Runner,
    train_loop_args: dict[str, Any] = {},
) -> Optional[torch.Tensor]:
    with ExitStack() as stack:
        print(f"worker {runner.replica_id=} {rank=} {runner.world_size=} starting")

        if device.type == "cuda":
            # Manager and the baby PG worker bind to the caller's current device.
            torch.cuda.set_device(device)
            pg = ProcessGroupBabyNCCL()
        else:
            pg = ProcessGroupGloo()
        manager = Manager(
            pg=pg,
            min_replica_size=2,
            use_async_quorum=False,
            load_state_dict=lambda x: None,
            state_dict=lambda: None,
            replica_id=str(runner.replica_id),
            store_addr="localhost",
            store_port=store_port,
            rank=rank,
            world_size=runner.world_size,
            lighthouse_addr=runner.lighthouse_address,
            port=19530 + runner.replica_id,
            timeout=timedelta(seconds=10),
            quorum_timeout=timedelta(seconds=10),
            **runner.manager_args,
        )
        stack.callback(lambda: manager.shutdown(wait=False))

        manager.start_quorum()
        t1 = torch.ones((1, 3), device=device)
        work = manager.allreduce(t1)
        work.wait()
        return t1
    return None


if __name__ == "__main__":
    import unittest

    unittest.main()
