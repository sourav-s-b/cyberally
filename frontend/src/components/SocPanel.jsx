import { useEffect, useState } from 'react';
import { downloadFile, request } from '../api.js';
import { FieldLabel, inputClass, Panel, PanelHeader, PanelNote, SecondaryButton } from '../ui.jsx';

const fields = [
  ['episode_id', 'Episode'],
  ['host', 'Host'],
  ['agent', 'Agent'],
  ['event_type', 'Event type'],
  ['status', 'Incident status'],
];

const metrics = [
  ['mttd_ticks', 'Mean time to detect', 'ticks'],
  ['mttr_ticks', 'Mean time to recover', 'ticks'],
  ['detection_rate', 'Detection rate', '%'],
  ['false_positive_rate', 'False-positive rate', '%'],
  ['containment_rate', 'Containment rate', '%'],
  ['remediation_success_rate', 'Verified remediation rate', '%'],
  ['observable_unresolved_incidents', 'Unresolved incidents', ''],
  ['failed_responses', 'Failed responses', ''],
];

function format(value, unit) {
  if (value == null) return 'Unavailable';
  if (unit === '%') return (value * 100).toFixed(1) + '%';
  if (unit === 'ticks') return value.toFixed(1) + ' ticks';
  return String(value);
}

export default function SocPanel({ episodeId }) {
  const [filters, setFilters] = useState({});
  const [data, setData] = useState(null);
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const query = new URLSearchParams(Object.entries({
    episode_id: episodeId || '',
    ...filters,
  }).filter(([, value]) => value.trim())).toString();

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        setData(await request('/api/soc?' + query, { signal: controller.signal }));
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message);
      }
    }
    load();
    const timer = setInterval(load, 3000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [query]);

  async function openReport(incidentId) {
    setError(null);
    setBusy(true);
    setReport(null);
    try {
      setReport(await request('/api/soc/report', {
        method: 'POST',
        body: JSON.stringify({ incident_id: incidentId }),
      }));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Panel className="mb-6">
      <PanelHeader title="SOC incidents and SIEM" actions={
        <a className="text-sm font-medium text-ink underline" download="cyberally-soc.ndjson"
          href={'/api/soc/export?' + query}>Export filtered NDJSON</a>
      } />
      <div className="space-y-4 p-4">
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          {fields.map(([key, label]) => (
            <div key={key}>
              <FieldLabel htmlFor={'soc-' + key}>{label}</FieldLabel>
              <input id={'soc-' + key} className={inputClass}
                value={filters[key] ?? (key === 'episode_id' ? episodeId || '' : '')}
                onChange={(e) => {
                  setError(null);
                  setFilters({ ...filters, [key]: e.target.value });
                }} />
            </div>
          ))}
        </div>
        {error && <p role="alert" className="text-sm text-alert">{error}</p>}
        {data?.evaluation_only && (
          <div>
            <h3 className="mb-2 text-sm font-semibold">Current episode evaluation</h3>
            <dl className="grid gap-2 text-sm sm:grid-cols-2 xl:grid-cols-4">
              {metrics.map(([key, label, unit]) => (
                <div key={key} className="rounded border border-line p-2">
                  <dt className="text-muted">{label}</dt>
                  <dd>{format(data.evaluation_only[key], unit)}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-2 text-xs text-muted">
              {data.evaluation_only.mttd_samples} detection delay samples · {data.evaluation_only.mttr_samples}{' '}
              recovery samples · {data.evaluation_only.undetected_intervals} undetected intervals
            </p>
          </div>
        )}
        <div>
          <h3 className="mb-2 text-sm font-semibold">Incidents</h3>
          {!data?.incidents.length && <PanelNote>No matching incidents recorded.</PanelNote>}
          <ul className="space-y-2">
            {data?.incidents.map((incident) => (
              <li key={incident.incident_id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-line p-2 text-sm">
                <span>{incident.host} · {incident.status.replaceAll('_', ' ')} · opened at tick {incident.opened_tick}</span>
                <SecondaryButton disabled={busy} onClick={() => openReport(incident.incident_id)}>
                  {busy ? 'Generating…' : 'View report'}
                </SecondaryButton>
              </li>
            ))}
          </ul>
          {report && (
            <article className="mt-3 space-y-2 rounded border border-line p-3 text-sm" aria-live="polite">
              <h4 className="font-semibold">{report.host} · {report.status.replaceAll('_', ' ')}</h4>
              <p className="text-muted">{report.auditor_status.replaceAll('_', ' ')} · {report.failed_responses} failed responses</p>
              <ul className="space-y-2">
                {(report.highlights.length ? report.highlights : report.facts).map((fact) => (
                  <li key={fact.event_ids[0]}>
                    {fact.text}
                    <code className="block break-all text-xs text-muted">{fact.event_ids.join(' · ')}</code>
                  </li>
                ))}
              </ul>
              {report.uncertainties.map((text) => <p key={text} className="text-muted">{text}</p>)}
              <SecondaryButton onClick={() => downloadFile(
                'cyberally-incident-' + report.incident_id.slice(0, 12) + '.json',
                JSON.stringify(report, null, 2), 'application/json',
              )}>Export incident report</SecondaryButton>
            </article>
          )}
        </div>
        <div>
          <h3 className="mb-2 text-sm font-semibold">Recorded events</h3>
          {!data?.events.length && <PanelNote>No matching events recorded.</PanelNote>}
          <ul className="max-h-96 space-y-1 overflow-auto text-sm">
            {data?.events.map((row) => (
              <li key={row.event_id}>
                <details className="rounded border border-line p-2">
                  <summary className="cursor-pointer">
                    Tick {row.tick} · {row.host || row.agent} · {row.event_type} · {row.outcome}
                  </summary>
                  <pre className="overflow-auto whitespace-pre-wrap break-all text-xs text-muted">{JSON.stringify(row, null, 2)}</pre>
                </details>
              </li>
            ))}
          </ul>
          {data?.events.length === 250 && <PanelNote>Showing 250 events. Narrow the filters or export all matches.</PanelNote>}
        </div>
      </div>
    </Panel>
  );
}
