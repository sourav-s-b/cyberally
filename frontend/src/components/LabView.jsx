import { useEffect, useState } from 'react';
import { FlaskConical, RefreshCw, ShieldAlert } from 'lucide-react';
import { request } from '../api.js';
import { Badge, Panel, PanelHeader, SecondaryButton } from '../ui.jsx';

function fmtTs(ts) {
  if (!ts) return '—';
  try { return new Date(ts * 1000).toLocaleString(); } catch { return String(ts); }
}

export default function LabView() {
  const [records, setRecords] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const data = await request('/api/lab-log');
      setRecords(data.records || []);
      setError('');
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(); }, []);

  return (
    <Panel className="overflow-hidden">
      <PanelHeader
        title="Lab audit (real attacks)"
        subtitle="Scripted D6 attack runs against a real lab target (e.g. Juice Shop). Decisions are rule-based; containment requires --approve."
        actions={(
          <SecondaryButton onClick={load} className="px-3 py-1.5 text-xs" disabled={loading}>
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
            Refresh
          </SecondaryButton>
        )}
      />
      {error ? <div className="px-4 py-3 text-sm text-brand-red">{error}</div> : null}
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
  );
}
