# Proposal: Evaluation SOC events v1

- Status: implemented locally, pending Blue and Evaluation review.
- Branch: eval/soc-siem-auditor.
- Producer: evaluation and dashboard adapters around the existing Blue wrapper.
- Consumers: local SQLite SIEM, dashboard, bulk export and evidence auditor.
- Base: phase-one-final-review at 72105067dda875438301a34d58a608b8188961b5.
- Legacy producer source: ml-anomaly-scoring at 89577956cfbae6b766360b726c8d32801f9f8e58.

## Event contract

One JSON object per event in SOC NDJSON. Required fields include schema version,
origin, episode ID, event ID, simulator tick, time unit, agent, host, event
type, outcome, action, evidence and recorded-at time. Host can be null for
agent-scoped decisions. Action and UTC recorded-at time may be null. An ingest
timestamp is not substituted for the simulator observation tick.

Events are keyed by a hash of the canonical event content excluding the
recording timestamp. Live runs generate episode UUIDs. Legacy snapshot imports
namespace episode IDs with their artifact hash. The source observation tick
survives repeated exports of retained rows. SQLite ingestion is transactional,
including incident table updates, and ignores exact replays.

Incident IDs use the opening event ID. Correlation is by episode and host from
the first detection or completed remediation. Investigation and response
outcomes are recorded as the wrapper consumes them. Observable verification
may report no current indicator. Closure requires a separate explicit verified
clearance event from a trusted producer. The current native wrapper supplies
no such independent clearance event. Reappearance after verified clearance
opens a separate incident.

The T1046 rule uses a process image named nmap and observations for at least
three destination ports on one address, with the same source host, tick and
PID. The resulting event records a suspected technique signal and cites the
observations. This narrow local rule was checked against the technique
description and exercised with synthetic observations. Generic observations
remain unclassified. [MITRE ATT&CK T1046](https://attack.mitre.org/techniques/T1046/)

## Metrics and migration

- MTTD averages observed compromise-onset to detection in sampled simulator
  ticks. It excludes onset intervals already present at reset and undetected
  intervals. Counters disclose these exclusions.
- MTTR averages detection to the first sample without Red sessions. This
  privileged measure does not identify the cause of recovery. Detected
  intervals still active at the end remain visible in the denominators.
- Detection rate is detected compromise intervals over all sampled intervals
  on Blue-owned hosts. False-positive rate is clean host-ticks with an
  observed detection transition over sampled clean host-ticks.
- Containment uses incidents with explicit containment assessments. Remediation
  success uses unique completed attempts with an independent clearance assessment
  that references the completion event ID. Unassessed denominators are null.
- Wall runtime is recorded separately in seconds. The legacy availability
  percentage represents compromise-free ticks, a proxy for service availability.

The changes are additive to Blue telemetry. No change to masks, rewards,
actions, or terminal signals. Legacy audit exports continue to report requests,
and the separate SOC file supplies event completions and detections. Old SIEM
timing results used different definitions and must retain their original
version label. The dashboard supports existing episode exports alongside SOC
exports. Review Blue pending-action reads and Eval metric semantics before merge.
