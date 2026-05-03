import { useCallback, useEffect, useState } from 'react'
import { api, type ModelInfo } from '../api'
import PageHeader from '../components/PageHeader'
import StatusBadge from '../components/StatusBadge'
import { Server, Hash, Clock, Tag, Sliders, BarChart2, Copy, Check } from 'lucide-react'

export default function ModelRegistry() {
  const [info, setInfo]       = useState<ModelInfo | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState<string | null>(null)
  const [copied, setCopied]   = useState(false)

  const load = useCallback(async () => {
    setLoading(true); setError(null)
    try { setInfo(await api.modelInfo()) }
    catch { setError('Could not fetch model info.') }
    finally { setLoading(false) }
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => { void load() }, 0)
    return () => window.clearTimeout(timer)
  }, [load])

  const copyRunId = () => {
    if (info?.run_id) { navigator.clipboard.writeText(info.run_id); setCopied(true); setTimeout(() => setCopied(false), 2000) }
  }

  const fmt = (ts?: number) => ts ? new Date(ts).toLocaleString() : '—'
  const pct = (v?: number) => v != null ? `${(v * 100).toFixed(2)}%` : '—'

  return (
    <div className="p-6 space-y-6 fade-in">
      <PageHeader title="Model Registry" subtitle="Champion model details and hyperparameters" onRefresh={load} loading={loading} />

      {error && <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-xl text-sm">{error}</div>}

      {loading && !info && (
        <div className="card p-8 text-center text-slate-400 text-sm">Loading model info...</div>
      )}

      {info && Object.keys(info).length > 0 && (
        <div className="space-y-5">
          {/* Header card */}
          <div className="card p-6">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-4">
                <div className="w-12 h-12 rounded-xl bg-indigo-50 flex items-center justify-center">
                  <Server size={22} className="text-indigo-600" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-lg font-bold text-slate-800">{info.name}</h2>
                    <StatusBadge status={info.stage} size="md" />
                  </div>
                  <p className="text-sm text-slate-500 mt-0.5">Version {info.version} · {info.run_name || 'Unnamed run'}</p>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mt-6">
              {[
                { icon: Hash,  label: 'Version',    value: `v${info.version}` },
                { icon: Tag,   label: 'Stage',      value: info.stage },
                { icon: Clock, label: 'Registered', value: fmt(info.created_at) },
                { icon: Clock, label: 'Updated',    value: fmt(info.updated_at) },
              ].map(({ icon: Icon, label, value }) => (
                <div key={label} className="bg-slate-50 rounded-xl p-4">
                  <div className="flex items-center gap-1.5 text-xs text-slate-500 mb-1">
                    <Icon size={12} /> {label}
                  </div>
                  <p className="text-sm font-semibold text-slate-700">{value}</p>
                </div>
              ))}
            </div>

            {/* Run ID */}
            <div className="mt-4 flex items-center gap-2 bg-slate-50 rounded-xl px-4 py-3">
              <span className="text-xs text-slate-500 font-medium">Run ID:</span>
              <code className="text-xs text-indigo-600 font-mono flex-1">{info.run_id}</code>
              <button
                onClick={copyRunId}
                aria-label="Copy run ID"
                className="text-slate-400 hover:text-slate-600 transition-colors"
              >
                {copied ? <Check size={14} className="text-emerald-500" /> : <Copy size={14} />}
              </button>
            </div>
          </div>

          {/* Metrics + Params */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Metrics */}
            <div className="card p-5">
              <div className="flex items-center gap-2 mb-4">
                <BarChart2 size={16} className="text-indigo-600" />
                <h3 className="text-sm font-semibold text-slate-700">Evaluation Metrics</h3>
              </div>
              <div className="space-y-3">
                {Object.entries(info.metrics).map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between">
                    <span className="text-sm text-slate-600 capitalize">{k.replace('_', ' ')}</span>
                    <div className="flex items-center gap-3">
                      <div className="w-32 bg-slate-100 rounded-full h-1.5">
                        <div className="h-1.5 rounded-full bg-indigo-500" style={{ width: `${Math.min(v * 100, 100)}%` }} />
                      </div>
                      <span className="text-sm font-semibold text-slate-800 w-14 text-right">{pct(v)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Hyperparams */}
            <div className="card p-5">
              <div className="flex items-center gap-2 mb-4">
                <Sliders size={16} className="text-violet-600" />
                <h3 className="text-sm font-semibold text-slate-700">Hyperparameters</h3>
              </div>
              {Object.keys(info.params).length === 0 ? (
                <p className="text-sm text-slate-400">No parameters logged.</p>
              ) : (
                <div className="space-y-2">
                  {Object.entries(info.params).map(([k, v]) => (
                    <div key={k} className="flex items-center justify-between py-1.5 border-b border-slate-50 last:border-0">
                      <span className="text-sm text-slate-500 font-mono">{k}</span>
                      <span className="text-sm font-semibold text-slate-800 bg-slate-50 px-2 py-0.5 rounded">{v}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {!loading && (!info || Object.keys(info).length === 0) && !error && (
        <div className="card p-10 text-center">
          <Server size={32} className="mx-auto text-slate-300 mb-3" />
          <p className="text-slate-500 text-sm">No Production model found in the registry.</p>
          <p className="text-slate-400 text-xs mt-1">Run <code className="text-indigo-500">python src/evaluate.py</code> to register a champion model.</p>
        </div>
      )}
    </div>
  )
}
