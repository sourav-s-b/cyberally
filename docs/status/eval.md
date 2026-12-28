# Evaluation and loop handoff

- Branch: eval/soc-siem-auditor, based on phase-one-final-review at
  72105067dda875438301a34d58a608b8188961b5.
- Reused evaluation files from ml-anomaly-scoring at
  89577956cfbae6b766360b726c8d32801f9f8e58. Main inspected at
  926e7c3cc95384f38065377306efcb8b826ad6e8.
- Deliverable: evaluator and export compatibility, Blue-visible SOC collection,
  correlated SQLite incidents, dashboard SOC panel and evidence-grounded auditor.
- [Run and verify the demo](../soc-siem.md).
- [Review the SOC event and metric contract](../coordination/eval-soc-events.md).
- Live verification: round-robin seed 7629, configured horizon 100, ran 99
  native ticks. SQLite inserted 1,053 events and zero on replay. Search returned
  19 Blue-observable detections and 10 incidents. These numbers describe one
  development run.
- Outstanding review: Blue action completion semantics and Evaluation metric
  denominators. Verify the installed local Ollama model at the review workstation.
  The CAGE4 wrapper lacks independent containment and clearance evidence.
- PR checklist: confirm additive event compatibility, verify exact dependency
  revisions, reproduce local ingestion and read-only reports, and review the
  separation between evidence and evaluation truth before integration into main.
- Next: use the runbook to verify the review machine's local auditor model and
  review a real episode's unresolved incident report with the team.

---

## Historical evaluation handoff - 2026-09-30

The following notes are retained for historical reference and may not reflect the current implementation.


> Shared blockers and two measured facts recorded by Blue on 2026-09-30; owner to
> confirm or correct. See [`../current-state.md`](../current-state.md).
>
> - **`main` is unblocked.** BLUE-01 wrapper fixes are merged; `main` and
>   `blue/foundation` are both at `f8a9deb`. Branch from `main` normally.
> - No pinned runtime exists (Python 3.10 agreed but not installed; current venv
>   is 3.12 with no torch). You can draft metric tests against fixtures now.
> - **`TrueStateWrapper` is broken against this CAGE4 snapshot.**
>   `SimulationController.get_true_state(info)` returns an `Observation` object,
>   not a dict, so `TrueStateWrapper.py:62`'s `.pop("success")` raises
>   `AttributeError`; and `import CybORG.Agents.Wrappers` pulls in Ray. Build the
>   privileged-label extractor on
>   `env.environment_controller.get_true_state(info).data`, which returns
>   `{host: {...}}` after dropping the `success` key. Under masked-random Blue
>   at seed 7629, true state reached 34 Red sessions by step 100 while
>   `host_ground_truth()` over `blue_agent_4`'s own observation view returned 0
>   for every host at every one of 399 steps — the two must never be merged into
>   one channel, and neither figure is a like-for-like ratio of the other.
> - Blue observation and action widths are **per agent** (17/51 host capacity),
>   so records must carry per-agent widths rather than one shared shape.
> - Measured reference points, seed 7629 masked-random, 400 steps: 44 ms per
>   joint step; 162/399 steps carry reward and the first ~135 do not; mission
>   phases `(134, 133, 133)`; episode ends natively at `steps-1` with
>   `terminated=True`, so `truncated` never fires on the default scenario.

- Owner: teammate to assign
- First branch: `eval/baseline-harness`
- Status: not started
- Completed: proposed metrics and logging contract documented.
- Validation: no unified evaluator or baseline suite executed.
- Blockers: ENV-01 runtime; coordinate Blue policy/reset interface for integration.
- Dependency commits/PRs: none yet.
- Contract changes: metric denominators, horizon, event schema and artifact manifest.
- Next: EVAL-01 fixture-based metric tests + Sleep evaluator; then paired baselines.
- Artifacts: no new evaluation report.
