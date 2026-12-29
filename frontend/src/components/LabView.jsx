import { useEffect, useState } from 'react';
import { FlaskConical, RefreshCw, Shield, Network, AppWindow } from 'lucide-react';
import { request } from '../api.js';
import { Badge, Panel, PanelHeader, SecondaryButton } from '../ui.jsx';

function fmtTs(ts) {
  if (!ts) return '—';
  try {
    const n = Number(ts);
    if (Number.isFinite(n) && n > 1000000000) return new Date(n * 1000).toLocaleString();
    return new Date(ts).toLocaleString();
  } catch { return String(ts); }
}

function toneForAction(action) {
  if (!action) return 'neutral';
  if (['block_ip', 'block_request', 'restart', 'pause', 'revoke_session'].includes(action)) return 'bad';
  if (action === 'throttle' || action === 'detect') return 'warn';
  return 'neutral';
}

export default function LabView() {
  const [records, setRecords] = useState([]);
  const [defense, setDefense] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const [lab, soc] = await Promise.all([
        request('/api/lab-log'),
        request('/api/lab-defense'),
      ]);
      setRecords(lab.records || []);
      setDefense(soc || null);
      setError('');
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  const incidents = defense?.incidents || [];
  const summary = defense?.summary || {};

  return (
    <div className="space-y-6">
      <Panel className="overflow-hidden">
        <PanelHeader
          title="Two-tier SOC defense (network + application)"
          subtitle="Network proxy detects bursts/scans and enforces IP controls. Application defender inspects request payloads/paths and blocks app attacks. Signals connect both tiers; incidents are correlated below."
          actions={(
            <SecondaryButton onClick={load} className="px-3 py-1.5 text-xs" disabled={loading}>
              <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
              Refresh
            </SecondaryButton>
          )}
        />
        {error ? <div className="px-4 py-3 text-sm text-brand-red">{error}</div> : null}
        <div className="grid gap-3 border-b border-line px-4 py-4 sm:grid-cols-4">
          <div className="rounded-md border border-line bg-surface-2 px-3 py-2">
            <div className="text-xs text-muted">Defense events</div>
            <div className="mt-1 text-lg font-semibold text-ink">{summary.events ?? 0}</div>
          </div>
          <div className="rounded-md border border-line bg-surface-2 px-3 py-2">
            <div className="text-xs text-muted">Incidents</div>
            <div className="mt-1 text-lg font-semibold text-ink">{summary.incidents ?? 0}</div>
          </div>
          <div className="rounded-md border border-line bg-surface-2 px-3 py-2">
            <div className="text-xs text-muted">Contained</div>
            <div className="mt-1 text-lg font-semibold text-ink">{summary.contained_incidents ?? 0}</div>
          </div>
          <div className="rounded-md border border-line bg-surface-2 px-3 py-2">
            <div className="text-xs text-muted">Cross-layer</div>
            <div className="mt-1 text-lg font-semibold text-ink">{summary.cross_layer_incidents ?? 0}</div>
          </div>
        </div>

        <div className="divide-y divide-line">
          {incidents.length === 0 ? (
            <div className="px-4 py-8 text-sm text-muted">
              No two-tier defense events yet. Run the isolated lab and trigger attacks through the proxy, or generate events by running the defense fixture flow. Events are read from <code className="text-xs">runs/lab_logs/network_events.jsonl</code> and <code className="text-xs">runs/lab_logs/app_events.jsonl</code>.
            </div>
          ) : incidents.map((inc) => (
            <div key={inc.incident_id} className="px-4 py-4">
              <div className="flex flex-wrap items-center gap-2">
                <Shield size={15} className="text-brand-cyan" />
                <span className="text-sm font-medium text-ink">{inc.client_ip}</span>
                <Badge tone={inc.status === 'contained' ? 'good' : inc.status === 'detected' ? 'warn' : 'neutral'}>
                  {inc.status}
                </Badge>
                {inc.cross_layer ? <Badge tone="accent">cross-layer</Badge> : <Badge tone="neutral">single-layer</Badge>}
                <span className="text-xs text-muted">{fmtTs(inc.first_seen)} → {fmtTs(inc.last_seen)}</span>
              </div>
              <div className="mt-2 flex flex-wrap gap-2 text-xs">
                {(inc.layers || []).map((layer) => (
                  <span key={layer} className="inline-flex items-center gap-1 rounded-md border border-line bg-surface-2 px-2 py-1 text-muted">
                    {layer === 'network' ? <Network size={12} /> : <AppWindow size={12} />}
                    {layer}
                  </span>
                ))}
                {(inc.rules || []).map((rule) => (
                  <span key={rule} className="rounded-md border border-line px-2 py-1 text-muted">{rule}</span>
                ))}
              </div>
              <div className="mt-3 grid gap-2 sm:grid-cols-2">
                {(inc.actions || []).slice(0, 6).map((a, i) => (
                  <div key={i} className="rounded-md border border-line bg-surface-2 px-3 py-2 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-ink">{a.layer} · {a.action}</span>
                      <Badge tone={toneForAction(a.action)}>{a.executed ? 'executed' : 'not executed'}</Badge>
                    </div>
                    <div className="mt-1 text-muted">{a.rule || '—'} {a.target ? `· target ${a.target}` : ''}</div>
                  </div>
                ))}
              </div>
              <details className="mt-3">
                <summary className="cursor-pointer text-xs text-muted">Events ({inc.event_count || (inc.events || []).length})</summary>
                <div className="mt-2 space-y-1">
                  {(inc.events || []).slice(0, 20).map((e) => (
                    <div key={e.event_id} className="rounded border border-line px-2 py-1 text-[11px] text-muted">
                      <span className="text-ink">{e.layer}</span> {e.event_type} {e.rule ? `· ${e.rule}` : ''} {e.action ? `· ${e.action}` : ''} {e.path ? `· ${e.path}` : ''} {e.source_event_id ? `· src ${e.source_event_id}` : ''}
                    </div>
                  ))}
                </div>
              </details>
            </div>
          ))}
        </div>
      </Panel>

      <Panel className="overflow-hidden">
        <PanelHeader
          title="Lab audit (real attacks)"
          subtitle="Scripted D6 attack runs against a real lab target (e.g. Juice Shop). Decisions are rule-based; containment requires --approve."
        />
        <div className="divide-y divide-line">
          {records.length === 0 ? (
            <div className="px-4 py-8 text-sm text-muted">
              No lab records yet. Run: <code className="text-xs">python -m blue.lab_demo --base-url http://127.0.0.1:3000 --log runs/lab_demo.jsonl</code>
            </div>
          ) : records.map((r, i) => {
            const decision = r.decision || {};
            const exec = r.execution || {};
            const events = r.events || [];
            const tone = decision.action === 'contain' ? 'warn' : 'neutral';
            return (
              <div key={i} className="px-4 py-4">
                <div className="flex flex-wrap items-center gap-2">
                  <FlaskConical size={15} className="text-brand-cyan" />
                  <span className="text-sm font-medium text-ink">{r.target || 'lab target'}</span>
                  <Badge tone={tone}>{decision.action || 'unknown'}</Badge>
                  <span className="text-xs text-muted">{fmtTs(r.ts)}</span>
                  {exec.executed ? <Badge tone="good">executed</Badge>
                    : <Badge tone="neutral">not executed</Badge>}
                </div>
                <div className="mt-2 text-sm text-muted">{decision.reason || '—'}</div>
                {decision.proposed ? (
                  <div className="mt-1 text-xs text-muted">proposed: <span className="text-ink">{decision.proposed}</span> · {exec.reason || ''}</div>
                ) : null}
                <div className="mt-3 grid gap-2 sm:grid-cols-2">
                  {events.map((e, j) => (
                    <div key={j} className="rounded-md border border-line bg-surface-2 px-3 py-2 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-ink">{e.attack_id}</span>
                        <span className={e.success ? 'text-brand-red' : e.skipped ? 'text-muted' : 'text-brand-green'}>
                          {e.success ? 'success' : e.skipped ? 'skipped' : 'no-confirm'}
                        </span>
                      </div>
                      {e.reason ? <div className="mt-1 text-muted">{String(e.reason).slice(0, 100)}</div> : null}
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
}
