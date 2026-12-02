# torchft Review Checklist

Adapted from PyTorch's review checklist. It covers what CI cannot check.
Report only items the diff violates. Items marked (diff check) are
mechanical: search the added lines for them on every review.

## 1. Fault Tolerance

The step lifecycle is: `Manager.start_quorum()` -> forward/backward ->
managed collectives (`Manager.allreduce`, `wrap_future`) ->
`Manager.should_commit()` -> optimizer step only if it returns `True`.

- [ ] **Failure at every point.** For each new network call, collective,
  wait, or subprocess interaction: what happens if the peer dies, the
  lighthouse is unreachable, or the call times out? The error must reach
  `Manager.report_error` (directly or through a managed future/work) and
  make `should_commit` return `False` on every rank of that replica group.
  It must not hang, crash the process, or be swallowed silently. The
  existing designed raises (quorum after `quorum_retries`, `should_commit`
  after `max_retries` consecutive failures) are not findings.
- [ ] **Bounded waits.** Every blocking wait is bounded somewhere in its
  chain. A `.wait()` or `.result()` with no argument is fine on a managed
  work or future: the process group timeout, `Manager.wrap_future`'s
  timeout, `opts.timeout`, or the quorum timeout bounds it. Flag only waits
  with no bound anywhere: raw `threading`, `queue`, or socket calls, or
  futures that are not wrapped by the `Manager`. Trace the bound before you
  report one. A wait with no bound turns a dead peer into a hung job.
- [ ] **Commit consistency.** The `should_commit` vote is per replica group:
  all ranks of a group commit or all discard. Different replica groups can
  decide differently by design; a group that discards heals at the next
  quorum. State changes (parameters, optimizer, step counters,
  `batches_committed`, data loader position) happen only after a successful
  `should_commit`, or are rolled back when it fails.
- [ ] **Healing and recovery.** A replica that rejoins receives a complete
  and consistent state: everything registered with
  `register_state_dict_fn` (`set_state_dict_fns` is deprecated), at the step the quorum
  agreed on. New training state that is not part of the recovered state
  dict silently diverges after a heal.
- [ ] **State dict access.** The `Manager` calls the user state dict
  functions under `_state_dict_lock`. A transport that keeps serving after
  `send_checkpoint` returns serves its own copy and stops at
  `disallow_checkpoint()` (called from `should_commit`). Code that mutates
  registered state while no `should_commit` gates it (the LocalSGD/DiLoCo
  inner steps) brackets the mutation with `disallow_state_dict_read` /
  `allow_state_dict_read`. Do not ask for these calls on DDP or
  `OptimizerWrapper` paths.
- [ ] **Process group lifecycle.** After an error the process group is
  aborted and reconfigured, not reused. `abort()` / `shutdown()` cannot
  hang (NCCL abort must not wait on a stuck kernel; `ProcessGroupBaby*`
  must kill or reap its subprocess). Old communicators, stores, and
  threads are released on reconfigure, so repeated failures do not leak
  resources.
- [ ] **Errored state.** Errors are cleared only at the start of the next
  quorum. A new path that resets or ignores `errored()` mid-step lets a bad
  step commit.
- [ ] **Retries.** New retry loops are bounded, back off, and do not retry
  an operation that is not idempotent.

## 2. Distributed Correctness

- [ ] **Same decisions on every rank.** For collectives on an unmanaged or
  inner process group, the decision to issue a collective comes from quorum
  results or values all ranks agree on, not from local timers,
  `time.time()`, random state, or set/dict iteration order. Otherwise some
  ranks issue it and others do not, and the job hangs. Exception: managed
  collectives skip work after a local error by design
  (`Manager.allreduce` returns a dummy work when `errored()`); peers
  recover through the timeout, abort, and the next quorum. That is not a
  finding.
- [ ] **Collective order.** All ranks issue the same collectives in the
  same order with matching shapes and dtypes. Check new loops over
  parameters, fragments, or buckets: the iteration order must be
  deterministic and equal across ranks.
- [ ] **Replica vs. local ranks.** Replica rank/world size
  (`participating_rank`, `num_participants`) are not mixed with the rank and
  world size inside a replica group. With `WorldSizeMode.DYNAMIC` the
  participant count changes between steps; averaging divides by the number
  of participants in that step.
- [ ] **Non-participating replicas.** Healing or spare replicas
  (`is_participating() == False`) still issue the same collectives with
  zeroed contributions, so participants do not hang.
- [ ] **LocalSGD/DiLoCo.** Fragment sync schedules are identical on every
  replica; outer optimizer state, original parameters, and pseudo-gradients
  stay consistent through a failed sync; streaming fragments do not overlap
  a sync with the next fragment's update of the same tensors.
- [ ] **DTensor/FSDP.** Collectives operate on local shards correctly
  (`extract_local_tensor`); HSDP/FSDP composition keeps the replicate
  dimension managed by torchft and the shard dimension by the inner group.

## 3. Rust Lighthouse and Manager (`src/`, `proto/`)

- [ ] **Quorum logic.** Changes to quorum computation in `src/lighthouse.rs`
  keep it deterministic: every manager that receives a quorum gets the same
  membership, ordering, and quorum id. Check join timeouts, minimum
  replicas, heartbeat expiry, and the fast quorum path.
- [ ] **Locks and async.** No lock held across an `.await`; no blocking call
  on a tokio worker thread; no new lock order that can deadlock with an
  existing one.
- [ ] **Timeouts and errors.** New blocking gRPC calls have deadlines; errors map to a
  `Status` and then to a Python exception, not a panic (diff check:
  `unwrap()`, `expect(` on network or user input in non-test code).
- [ ] **Protocol compatibility.** Changes to `proto/torchft.proto` keep field
  numbers stable and add fields instead of reusing them. Mixed-version
  managers and lighthouses during a rolling upgrade must still work, or the
  break is called out.
- [ ] **Python bindings.** Changes to the pyo3 surface update
  `torchft/_torchft.pyi`; blocking Rust calls release the GIL
  (`py.detach`), as the existing bindings do.

## 4. Security

torchft listens on the network (lighthouse, manager gRPC, HTTP checkpoint
transport, TCPStore) with no authentication. It is for trusted networks only.

- [ ] **Deserialization.** No new `pickle.loads`, `torch.load` without
  `weights_only=True`, or similar on data from a peer, the network, or a
  checkpoint (diff check). Do not weaken an existing `weights_only=True`
  default.
- [ ] **Network surface.** New listeners follow the nearest existing
  listener's bind behavior and do not add endpoints that execute code, read arbitrary
  files, or expose state without need.
- [ ] **Input validation.** Sizes, lengths, and indices received from peers
  are validated before allocation or indexing.
- [ ] **CI and workflows.** Third-party Actions and dependencies pinned by
  commit SHA (`actions/*`, `pytorch/*`, and `meta-pytorch/*` exempt, as the
  existing workflows do); no
  secrets in workflow files; `pull_request_target` and comment triggers do
  not run untrusted code with write tokens.

## 5. Concurrency and Performance

- [ ] **Threads.** Shared state touched by the manager's background threads,
  future callbacks, and the training thread is guarded by the existing lock
  or documented as single-threaded. Prefer an existing lock over a new one.
- [ ] **Future callbacks.** Callbacks run on an arbitrary thread; they do not
  block, take locks held by the waiter, or raise without routing the error
  to the manager.
- [ ] **CUDA streams.** Work on a side stream synchronizes with the current
  stream before and after (`record_stream`, events,
  `block_current_stream`). Tensors used on another stream stay alive until
  that stream finishes.
- [ ] **Hot path.** No new host-device syncs in the step (diff check:
  `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()`), no
  per-parameter collectives that should be bucketed, no extra copies of
  model-sized tensors.
- [ ] **Hardware.** No `torch.cuda.*` in generic code where
  `torch.accelerator` or the device module works; Gloo/CPU, NCCL, and XCCL
  paths stay consistent.

## 6. Code Quality and API

- [ ] **Minimal.** Each new flag, env var, class, or helper is needed and
  used. No speculative fallbacks, version shims, or one-use wrappers.
- [ ] **Match the file.** New code follows how the same file already does
  the same thing (wrappers, error handling, logging through the manager
  logger).
- [ ] **Interface contracts.** New contracts between components (who aborts,
  who owns a future, who releases a resource) are documented in the code.
- [ ] **Public API.** New public names have docstrings. Module-local
  helpers start with `_`.
- [ ] **Errors over warnings.** New unsupported configurations raise early
  with a clear message instead of logging and continuing. Changing an
  existing warning into an error is a BC change (see bc-guidelines.md).

## 7. Testing

- [ ] **Tests can fail.** Each new test asserts the behavior it claims (for
  a bug fix, it fails without the fix). Mocks do not replace the code under test.
- [ ] **Failure paths are tested.** Fault-tolerance changes have a test that
  injects the failure (e.g. `FakeProcessGroupWrapper`,
  `ErrorSwallowingProcessGroupWrapper`, failure injection in the
  `*_integ_test.py` harness), not only the happy path.
- [ ] **Deterministic.** No `time.sleep` for synchronization; use events,
  barriers, or futures (diff check: `sleep(`). No dependence on thread
  scheduling or wall-clock timing. A sleep that lets a timeout under test
  expire (heartbeat, join) is fine. Other timeouts in tests are generous
  upper bounds.
- [ ] **Placement and cost.** Tests sit next to the code as `*_test.py`;
  multi-replica tests use the existing integration harness; GPU-only tests
  are skipped cleanly without GPUs. Changes to Rust quorum or protocol
  logic have `cargo test` coverage.
- [ ] **Deleted tests.** A test removed without explanation is a finding.

## 8. Scope and Description

- [ ] One concern per PR; no unrelated renames or reformatting.
- [ ] When the PR has a description, it matches the code. Export PRs from
  Meta's internal repository (meta-codesync) can have no body; that is not a
  finding.
- [ ] Workarounds for PyTorch or NCCL issues have a TODO with an issue link.
