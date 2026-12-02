# Backward Compatibility Guidelines

Adapted from PyTorch's BC guidelines. torchft is published on PyPI
(`torchft`, `torchft-nightly`) and used by downstream trainers such as
torchtitan. Any user-visible behavior change is potentially BC-breaking: it
is a behavior nobody uses, a bug fix, or an intentional break. Make the
author classify each one.

## What Is Public

- Names in `torchft/` modules that do not start with `_`, and modules whose
  path has no `_` component.
- Anything documented in `docs/source/*.rst`.
- Constructor arguments and defaults of `Manager`, process groups,
  `LocalSGD`, `DiLoCo`, DDP/optimizer wrappers, and checkpoint transports.
- The `torchft_lighthouse` CLI flags, environment variables read by torchft
  (e.g. `TORCHFT_LIGHTHOUSE`), the gRPC protocol in `proto/torchft.proto`,
  and the lighthouse HTTP dashboard endpoints scripts may scrape.
- The format of checkpoints and of state sent between replicas during
  recovery.

For a private name that looks used outside torchft, search downstream users
(GitHub code search for the name in torchtitan and other repos) before
calling the change safe.

## Breaking Changes

| Change | Impact | Required |
|--------|--------|----------|
| Remove or rename a public function, class, argument, or CLI flag | Breaking | Deprecation first |
| Reorder positional arguments, or add a required argument | Breaking | Add new arguments at the end with defaults, or keyword-only |
| Change a default (timeouts, `use_async_quorum`, `weights_only`, world size mode) | Potentially breaking | Called out in the description; security hardening is an accepted reason |
| Change a return type or the exception type raised | Breaking | New exception types subclass the old one |
| Change `proto/torchft.proto` field numbers or semantics | Breaking for mixed versions | Add fields; never reuse numbers |
| Change the recovery or checkpoint wire format | Breaking for mixed versions | Called out; old peers fail with a clear error, not silent corruption |
| Change when a step commits, how gradients are averaged, or the participant count | Silent numerics change | Called out and justified |

## Deprecation

- Keep the old name or argument working and emit a `FutureWarning` with
  `stacklevel=2` that names the replacement.
- Remove it no earlier than the next minor release after the warning
  shipped.

## Python Version Support

`pyproject.toml` requires Python >= 3.10. New code must run on 3.10: no 3.11+
syntax or stdlib APIs (`except*`, `tomllib`, PEP 695 type aliases).

## Questions to Ask

1. Would existing user code break silently (worst case)?
2. Would it raise a clear exception?
3. Can a replica or lighthouse on the old version still interoperate during
   a rolling restart?
4. Is the change stated in the PR description?
