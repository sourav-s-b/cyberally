# SOC, SIEM and reasoning auditor

Use the simulator and dashboard environment in the [project README](../README.md).
The SOC store and auditor client add no Python packages. The evaluator needs the
same simulator dependencies as Blue. For a fresh simulator environment, use
Python 3.10 and the applicable CAGE4 runtime requirements from the README.
The React dashboard uses the existing package lock and build.

From the project root in PowerShell, with the simulator Python active:

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
python -m blue.dashboard_server
```

Open [the local dashboard](http://127.0.0.1:8765), start a local simulation
and open **Logs**. The SOC panel shows incident histories and recorded
events. Use exact episode, host, agent, event type or status filters. Clearing
the episode field searches across stored runs. The metrics summarize the
current episode and use simulation ticks. Incident reports and filtered
Elasticsearch Bulk NDJSON download from this panel. The existing dashboard
episode export and log export are also available.

SQLite writes to `results/soc.sqlite3` by default. Set
`CYBERALLY_SIEM_DB` to choose a different local database.

## Reproduce and query an evaluation

```powershell
python -m loop_eval.eval_siem_metrics --policy round-robin --seeds 7629 --steps 100 --output results/soc-demo
python -m loop_eval.siem --db results/soc.sqlite3 --ingest results/soc-demo/soc_events.ndjson
python -m loop_eval.siem --db results/soc.sqlite3 --event-type detection
python -m loop_eval.siem --db results/soc.sqlite3 --incidents --status awaiting_verification
python -m loop_eval.run_baseline_eval --seeds 7629 --steps 100 --output results/baselines
```

The evaluator writes the legacy decision audit, normalized SOC NDJSON, and a
separate metrics/provenance summary. Only import SOC event files from trusted
local producers. The dashboard can browse imported events and incidents after
restart. Historical evaluation KPIs remain in the separate evaluator summary.
Use different directories for separate evaluation runs.

For old Blue snapshot collections, use
`python -m loop_eval.siem_export_ndjson --input PATH/telemetry.jsonl --output PATH/siem.ndjson`.
Bulk format alternates an index header and event document. Stable IDs are
used as Elasticsearch document IDs. SQLite is the local SIEM used here.

## Local auditor

Start the existing local Ollama service using `red/start_ollama.ps1`, or use
your installed loopback Ollama service with cloud features disabled. Choose an
already installed local model before starting the dashboard:

```powershell
$env:CYBERALLY_SOC_OLLAMA_MODEL = 'qwen2.5:3b'
python -m blue.dashboard_server
```

The auditor sends only proposed, evidence-backed report facts to the loopback
service. It accepts a list of known fact IDs and rejects arbitrary prose,
invented references and duplicate IDs. The server renders the report from
recorded outcomes, linked decisions and observations. An unavailable service or
invalid model response leaves the evidence report accessible. The episode
history carries the decision and outcome even when the policy never recorded
its internal rationale.

## Verify

```powershell
python -m pytest -q loop_eval blue/tests_blue/test_dashboard_control.py blue/tests_blue/test_dashboard_blue_trace.py blue/tests_blue/test_dashboard_llm_trace.py blue/tests_blue/test_telemetry.py blue/tests_blue/test_metric_semantics.py blue/tests_blue/test_recorder_live.py
```

Synthetic tests exercise duplicates, unsuccessful responses, absent evidence,
and rejected Ollama output. The live dashboard test starts a native CAGE4
episode, then queries and exports its recorded data over loopback HTTP.
