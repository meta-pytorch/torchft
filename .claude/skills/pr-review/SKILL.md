---
name: pr-review
description: Review torchft pull requests for correctness under failures, distributed deadlocks, security, and backward compatibility. Use when reviewing a PR or branch, or when asked to "review", "review again", or "check this PR".
---

# torchft PR Review

Adapted from PyTorch's `pr-review` skill. Review what CI cannot check:
behavior under failures, distributed correctness, design, security, and
backward compatibility.

torchft code runs on every rank of every replica group, and any of them can
fail at any time. A change that is correct on the happy path can deadlock the
job, commit a step on one replica but not another, or leak a process group
when a peer dies. **Review every changed line as if a peer fails right
before, during, and after it.**

## Usage Modes

### No argument

If invoked as `/pr-review` with no arguments, don't review. Ask:

> What would you like me to review?
> - A PR number or URL (e.g. `/pr-review 123`)
> - A local branch (e.g. `/pr-review branch`)

### Local CLI mode: `/pr-review <PR# or URL> [detailed]`

```bash
gh pr view <N> --json title,body,author,baseRefName,headRefName,files,additions,deletions,commits
gh pr diff <N>
gh pr view <N> --json comments,reviews
```

Print the review; don't post it unless asked.

### Local branch mode: `/pr-review branch [detailed]`

```bash
git fetch origin main
git diff --stat origin/main...HEAD
git diff origin/main...HEAD
git log origin/main..HEAD
```

Use the branch name in the header. With no PR description, read the commit
messages and skip findings about the description.

### GitHub Actions mode

Detected by `<formatted_context>`, `<pr_or_issue_body>`, and `<comments>` tags
in the prompt. PR metadata, the description, and all comments are already in
the prompt. The checkout is shallow, so get the diff with `gh pr diff <N>`
rather than `git diff`. Allowed read-only commands: `gh pr view`, `gh pr diff`,
`gh pr list`, `gh issue view`. `gh api`, curl and WebFetch are blocked. Post
the result as described in "Posting".

### What was asked

Read the triggering comment first; it decides what to answer.
- **"review"**: full review.
- **"review again"**: re-review (see "Re-reviews converge").
- **A specific question**: answer it first, directly, then add only blocking
  findings the asker would want to know. Post it as `COMMENT`.

## Review Philosophy

1. **Only report problems.** No praise, no "this looks correct", no restating
   the diff. Omit sections with nothing to report.
2. **Investigate, don't guess.** Read the surrounding code, callers, the Rust
   side of a Python call, and the tests. If you cannot verify a claim (you
   cannot run multi-GPU or multi-host tests), mark it *unverified* instead of
   asserting it.
3. **Failures are the main path.** For each change, ask what happens if a
   peer, the lighthouse, or a process group fails or times out at that point.
   torchft's contract is that errors are reported to the `Manager` and the
   step is discarded at `should_commit`, not that the process crashes or
   hangs.
4. **Every rank must make the same decisions.** Rank-dependent control flow,
   different collective order, or a collective that only some ranks issue
   deadlocks the job. Check decisions derived from local state (timers,
   local errors, dict ordering, `time.time()`) that should come from the
   quorum.
5. **Review the design, not just the implementation.** Question new flags,
   env vars, side channels, and new public API. Prefer the smallest change.
6. **Skip what CI checks.** Formatting (ufmt, rustfmt, clang-format), flake8,
   pyrefly, and test pass/fail are not findings.
7. **Separate blocking from non-blocking.** Blocking: correctness or security
   bug, deadlock or hang, a BC break without deprecation, a design problem
   that needs another look, an unaddressed maintainer comment, or a test that
   cannot fail. Everything else is non-blocking; write "non-blocking" in it.
8. **Be specific.** Reference `file:line`, the problem, its consequence, and
   the smallest fix.
9. **No repetition.** Each finding appears in one section only.

### Using sub-agents

When you have the Agent tool and the PR has more than ~200 changed lines of
logic, spawn reviewers in parallel, each over the full diff with
[review-checklist.md](review-checklist.md):

- **Fault tolerance and distributed correctness:** failure at every point,
  deadlocks, rank ordering, quorum and commit semantics, process group
  lifecycle, the Rust lighthouse and manager.
- **Security, concurrency, and performance:** deserialization, network
  surfaces, threads, CUDA streams, locks, hot-path syncs.
- **Tests and API:** test quality and determinism, public API, BC per
  [bc-guidelines.md](bc-guidelines.md), docs.

Give each sub-agent the PR number or diff path and the checkout location.
Tell every sub-agent not to post anything to GitHub. Their reports are
candidates, not findings. For smaller PRs, review the diff yourself.

## Maintainer Comments

Check that every maintainer comment that asks the author for a change or an
answer is addressed at HEAD: fixed in code, or answered with no maintainer
pushback. A request marked optional ("nit", "up to you") is not required.
Report each unaddressed request as a blocking finding that names the
maintainer and what they asked.

## Re-reviews converge

When the conversation has an earlier automated review:

1. For each earlier blocking finding, check HEAD: fixed, still present, or
   answered by a claim that holds. Report one that is still present as "still
   open" in one line; drop the rest.
2. Review every change since the last review in full.
3. For code the last review covered and that did not change, raise a new
   blocking finding only for a concrete failure (wrong result, hang, crash,
   security or BC break), and say why it was not raised before.
4. Keep earlier non-blocking points non-blocking.

## Review Workflow

### Step 1: Context

1. Read the title, description, linked issues, and the diff stat.
2. Group the changes: logic, mechanical, tests, docs, CI.
3. Read the unchanged code around each significant change: the callers, the
   `Manager` step lifecycle it runs in, and the Rust side for changes to
   `torchft/_torchft.pyi`, `src/`, or `proto/`.
4. List maintainer comments and whether each is addressed.

### Step 2: Deep review

Go through every changed line against [review-checklist.md](review-checklist.md).

### Step 3: Backward compatibility

Evaluate public API and behavior changes per [bc-guidelines.md](bc-guidelines.md).

### Step 4: Consolidate

Flatten all candidates into `(file:line, one-line claim)`. Same root cause or
same fix: one finding. Same `file:line` twice: merge unless the defects are
independent.

### Step 5: Fact-check

Re-read the code for each consolidated finding and drop invalid ones. Check
the proposed fix too: it must fix the root cause, and it must not add a
deadlock or a BC break. Findings you still cannot verify are marked
*unverified* and go under Questions.

## Output Format

Keep the visible part short. No task checklists, no emoji. Put long analysis
in a collapsible section.

```markdown
**Verdict: Request changes | Needs discussion | No blocking issues** -- <one sentence: the decisive reason>

**What this PR does.** <1-3 sentences.>

### Blocking
1. `path/file.py:123` -- <problem>. <consequence>. <smallest fix>.

### Non-blocking
- `path/file.py:45` -- <problem and suggestion>.

### Questions
- <questions only the author or a maintainer can answer>

<details><summary>Details</summary>

<failure-scenario walkthroughs, alternatives, evidence>

</details>

Not verified: <claims that need a multi-GPU or multi-host run>.
```

Verdict rules:
- **Request changes**: at least one blocking finding the author must fix.
- **Needs discussion**: what is left is a maintainer decision (direction,
  ownership, a BC break) or a part you could not review.
- **No blocking issues**: only non-blocking points remain. This is not an
  approval: a maintainer still reviews.

## Posting (GitHub Actions mode)

Never approve. Post one review with event `REQUEST_CHANGES` for Request
changes and `COMMENT` otherwise.

1. `mcp__github__create_pending_pull_request_review(owner="meta-pytorch",
   repo="torchft", pullNumber=N)`. If a pending review already exists, call
   `delete_pending_pull_request_review` once and retry.
2. For each finding on a changed line,
   `add_comment_to_pending_review(..., path, body, subjectType="LINE", line,
   side="RIGHT")`. `line` is on the new side of `gh pr diff` and must be in a
   hunk; if rejected, keep the finding in the body. One finding per comment.
   At most ~10 comments. Findings with no specific line go only in the body.
   On a re-review, don't re-comment on findings that are still open.
3. `submit_pending_pull_request_review(..., event, body)`. In the body, list
   inline findings as one-line pointers (`path:line` -- claim); put the full
   explanation only in the inline comment.

With no inline comments, `create_and_submit_pull_request_review` posts the
review in one call. Only if the review tools fail: delete any pending review,
post inline comments with `mcp__github_inline_comment__create_inline_comment`
(`confirmed: true`), and post the body with `gh pr review <N>
--request-changes|--comment --body-file review_body.md` written in the
working directory (never commit it).

Then replace your tracking comment with one line: the verdict and a link to
the review.
