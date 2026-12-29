# Environment handoff

## OWASP lab completion, branch `environment/owasp-lab-completion` (2026-12-29)

- Base: `main` @ `288df55`; worktree clean before branching.
- Delivered: D4 twin (`environment/owasp/`), D5–D9/S1/S3a/S3b/S5/S11 lab
  package (`environment/lab/`), S2 planner CLI in `red/attacks/planner.py`,
  S12 workflow `.github/workflows/lab-smoke.yml`, and 37 fixture tests in
  `environment/tests/`.
- Validation: `pytest environment/tests red/tests -q` -> **116 passed**;
  compileall OK; Athena loaded through `LearnedLabDefender` and mapped
  `Remove` -> `block_ip` on a fixture observation (integration smoke only).
- Live Docker checks (after starting daemon): reset/up healthy, wait-ready,
  egress denied, internal reachable, D6 SQLi success, D7 with `--approve`
  restarts, proxy block/unblock 403/200. Two live-only fixes were added:
  `/nodejs/bin/node` for distroless health/egress checks and a
  non-masquerading `edge_net` for host port publication.
- Remaining blockers: GitHub Actions workflow unrun; eBPF probe reports
  `not_root`, `missing_clang`, `missing_bpftool` and documents `proxy_access`
  fallback.
- Details and exact Docker start/run instructions:
  `docs/status/owasp-lab-completion.md` and `environment/lab/README.md`.

> Shared blockers recorded by Blue on 2026-09-30; owner to confirm or correct.
> See [`../current-state.md`](../current-state.md).
>
> - **`main` is unblocked.** BLUE-01 wrapper fixes are merged; `main` and
>   `blue/foundation` are both at `f8a9deb`. Branch from `main` and verify with
>   `blue/tests_blue/` before starting.
> - The agreed target is **Python 3.10**, not installed. The local venv is 3.12
>   with no `torch`; `torch==2.2.0` has no cp312 wheel. The historical Linux venv
>   is behind the current Windows work and should not be treated as the
>   reference.
> - Blue host capacity is **per agent**: 17 for `blue_agent_0..3`, 51 for
>   `blue_agent_4` (agent 4 owns public_access_zone + admin_network +
>   office_network; the others own one subnet each). Do not pin a shared shape
>   constant such as 155/510/2550. See
>   [`../coordination/blue-action-space.md`](../coordination/blue-action-space.md).
> - Split the dependency profile: a simulator-only set for Red/Eval, and a
>   separate training set that adds torch. `CybORG/Tests/test_cc4/test_blue_actions.py`
>   cannot collect without Ray; that is a missing optional dependency, not a
>   code failure.

- Owner: teammate to assign
- First branch: `environment/reproducible-runtime`
- Status: not started
- Completed: inherited CAGE4 source exists; exact upstream revision unknown.
- Validation: no fresh environment install validated in this setup.
- Blockers: agree minimal runtime profile and Python/platform target.
- Dependency commits/PRs: none yet.
- Contract changes: coordinate scenario factory, reset/step semantics and Red hooks.
- Next: ENV-01 isolated install + seeded reset/joint-step smoke test; record commands.
- Artifacts: none.
