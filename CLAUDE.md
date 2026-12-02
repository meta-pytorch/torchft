# torchft

Per-step fault tolerance for PyTorch. Python package `torchft/`; Rust core in
`src/` (lighthouse, manager server, gRPC via `proto/torchft.proto`) built into
`torchft._torchft` with maturin. Type stubs for the Rust module live in
`torchft/_torchft.pyi`.

## Layout

- `torchft/manager.py`: `Manager` (quorum, `should_commit`, managed allreduce,
  error reporting, live checkpoint recovery).
- `torchft/process_group.py`: reconfigurable process groups, wrappers, and
  `ProcessGroupBaby*` (collectives in a subprocess so they can be killed).
- `torchft/local_sgd.py`: `LocalSGD`, `DiLoCo` and streaming DiLoCo fragments.
- `torchft/checkpointing/`: HTTP and process group checkpoint transports.
- `torchft/ddp.py`, `optim.py`, `data.py`, `collectives.py`, `coordination.py`.
- Tests sit next to the code as `*_test.py`; `*_integ_test.py` run multiple
  replica groups in one process.

## Commands

```sh
pip install -e '.[dev]'          # builds the Rust extension
pytest torchft/manager_test.py   # one test file
cargo test                       # Rust tests
scripts/test.sh                  # everything
lintrunner -a && cargo +nightly fmt
pyrefly check --config pyrefly.toml
```

Rebuild (`pip install -e .`) after changing `src/` or `proto/`.

## Rules

- torchft is a released library: public APIs need deprecation before removal.
- Code runs on every replica and rank. Every rank issues the same
  collectives in the same order with the same shapes; rank-dependent
  control flow can hang the job. Exception: managed collectives skip work
  after `Manager.errored()`.
- Failures must be reported to the `Manager` (`report_error`) and surface at
  `should_commit` (per replica group), not crash or hang the step.
- New code must not deserialize peer data with `pickle` or `torch.load` without
  `weights_only=True`.
- Tests must not use sleeps for synchronization; use events, barriers or
  futures.
