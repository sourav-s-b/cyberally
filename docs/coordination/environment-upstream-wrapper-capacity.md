# Proposal: environment-upstream-wrapper-capacity

- Status: draft (note to Environment; no Blue-side dependency)
- Author role and branch: Blue (`blue/research`, from `phase-one-final-review`)
- Producer and affected consumers: Producer: Environment (upstream simulator
  wrappers). Consumer: Blue wrapper + G0-min (Phase 2, needs host-count
  configs {3,10}×{1,6}).
- Related issue/PR and exact dependency commits: F3 in
  `docs/plans/updated-task-list-20261216.md`; reconciliation
  `docs/research/reconciliation-feasibility-waves-20261216.md` §1 F3.

## Problem and current behavior

Upstream `BlueFixedActionWrapper` indexing assumes the scenario's current
per-subnet bounds (≤10 user hosts, ≤6 server hosts). A scenario config
exceeding those bounds (the G0-min factorial's upper cells, or any future
Z2-P0 range widening) mis-indexes silently upstream. Blue's wrapper now
fails loudly first (`blue/core/wrapper.py:check_subnet_capacity`, 5 tests
in `blue/tests_blue/test_wrapper_capacity.py`), so Blue-side consumers are
protected — but any direct upstream consumer still gets silent corruption.

## Proposed contract change

None to schemas. Requested Environment action: make the upstream wrapper
raise naming the exceeded bound (MAX_USER_HOSTS / MAX_SERVER_HOSTS per
subnet) instead of mis-indexing, or document the bounds at the scenario
generator so config proposals (Z2 P0) carry them. No field/type changes.

## Required branch changes

| Role | Files/behavior to update | Dependency | Acceptance test |
|---|---|---|---|
| Environment | Upstream wrapper indexing guard (pristine-tree rules apply: propose as patch note, do not assume Blue edits `cage-challenge-4/`) | — | 11-user config raises naming the bound |
| Blue | None (assertion already landed) | — | `test_wrapper_capacity.py` green |

## Merge and migration order

Environment ships guard → Blue assertion stays as belt-and-braces (cheap,
per-reset). No checkpoint/config compatibility impact; θ₀ behaviour unchanged.

## Validation and decision

Blue side validated 2026-12-16: `test_wrapper_capacity.py` 5 passed
(11-user and 7-server synthetic lists raise naming the bound; at-capacity
and per-subnet counting pass; θ₀ shapes 510/155 unchanged in
`test_foundation.py`). Awaiting Environment owner review.
