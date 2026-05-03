import { useCallback, useEffect, useState, useMemo } from 'react'
import { api, type Run } from '../api'
import PageHeader from '../components/PageHeader'
import StatusBadge from '../components/StatusBadge'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, LineChart, Line,
} from 'recharts'
import { ArrowUpDown, Search, Trophy } from 'lucide-react'

type SortKey = 'run_name' | 'f1' | 'accuracy' | 'roc_auc' | 'start_time'
const METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
const COLORS  = ['#4f46e5', '#7c3aed', '#0891b2', '#059669', '#d97706']

function SortHeader({
  sortKey,
  label,
  onToggle,
}: {
  sortKey: SortKey
  label: string
  onToggle: (key: SortKey) => void
}) {
  return (
    <th
      onClick={() => onToggle(sortKey)}
      className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider cursor-pointer hover:text-slate-800 select-none whitespace-nowrap"
    >
      <span className="flex items-center gap-1">{label} <ArrowUpDown size={10} /></span>
    </th>
  )
}

export default function Experiments() {
  const [runs, setRuns]       = useState<Run[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState<string | null>(null)
  const [sortKey, setSortKey] = useState<SortKey>('f1')
  const [sortAsc, setSortAsc] = useState(false)
  const [search, setSearch]   = useState('')
  const [chart, setChart]     = useState<'bar' | 'line'>('bar')
  const [selected, setSelected] = useState<Run | null>(null)

  const load = useCallback(async () => {
    setLoading(true); setError(null)
    try { setRuns(await api.runs()) }
    catch { setError('Could not fetch runs from /runs endpoint.') }
    finally { setLoading(false) }
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => { void load() }, 0)
    return () => window.clearTimeout(timer)
  }, [load])

  const bestF1 = useMemo(() => Math.max(...runs.map(r => r.metrics.f1 ?? 0)), [runs])

  const sorted = useMemo(() => {
    const filtered = runs.filter(r =>
      (r.run_name ?? '').toLowerCase().includes(search.toLowerCase()) ||
      r.run_id.includes(search)
    )
    return [...filtered].sort((a, b) => {
      const av = sortKey === 'run_name' ? a.run_name : sortKey === 'start_time' ? a.start_time : (a.metrics[sortKey] ?? 0)
      const bv = sortKey === 'run_name' ? b.run_name : sortKey === 'start_time' ? b.start_time : (b.metrics[sortKey] ?? 0)
      if (typeof av === 'string') return sortAsc ? av.localeCompare(bv as string) : (bv as string).localeCompare(av)
      return sortAsc ? (av as number) - (bv as number) : (bv as number) - (av as number)
    })
  }, [runs, sortKey, sortAsc, search])

  const chartData = runs.map(r => ({
    name: r.run_name || r.run_id.slice(0, 8),
    ...Object.fromEntries(METRICS.map(k => [k, +((r.metrics[k] ?? 0) * 100).toFixed(2)])),
  }))

  const toggleSort = (k: SortKey) => { if (sortKey === k) setSortAsc(p => !p); else { setSortKey(k); setSortAsc(false) } }

  return (
    <div className="p-6 space-y-6 fade-in">
      <PageHeader title="Experiments" subtitle="Compare all MLflow runs across model variants" onRefresh={load} loading={loading} />

      {error && <div className="bg-amber-50 border border-amber-200 text-amber-700 px-4 py-3 rounded-xl text-sm">{error}</div>}

      {/* Chart */}
      {chartData.length > 0 && (
        <div className="card p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-slate-700">Metrics Comparison</h3>
            <div className="flex gap-1 bg-slate-100 rounded-lg p-0.5">
              {(['bar', 'line'] as const).map(t => (
                <button key={t} onClick={() => setChart(t)}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition-colors capitalize
                    ${chart === t ? 'bg-white text-slate-800 shadow-sm' : 'text-slate-500 hover:text-slate-700'}`}>
                  {t}
                </button>
              ))}
            </div>
          </div>
          <ResponsiveContainer width="100%" height={260}>
            {chart === 'bar' ? (
              <BarChart data={chartData} barGap={2}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, fontSize: 12 }} formatter={(v) => [`${v}%`]} />
                <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, color: '#64748b' }} />
                {METRICS.map((k, i) => <Bar key={k} dataKey={k} fill={COLORS[i]} radius={[3, 3, 0, 0]} />)}
              </BarChart>
            ) : (
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, fontSize: 12 }} formatter={(v) => [`${v}%`]} />
                <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, color: '#64748b' }} />
                {METRICS.map((k, i) => <Line key={k} type="monotone" dataKey={k} stroke={COLORS[i]} strokeWidth={2} dot={{ r: 4 }} />)}
              </LineChart>
            )}
          </ResponsiveContainer>
        </div>
      )}

      {/* Table */}
      <div className="card overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex items-center gap-3">
          <div className="relative">
            <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input value={search} onChange={e => setSearch(e.target.value)}
              placeholder="Search runs..."
              className="pl-8 pr-3 py-2 text-sm bg-slate-50 border border-slate-200 rounded-lg w-56 focus:outline-none focus:border-indigo-400 focus:bg-white transition-colors" />
          </div>
          <span className="text-xs text-slate-400">{sorted.length} runs</span>
        </div>

        {loading ? (
          <div className="px-5 py-10 text-center text-slate-400 text-sm">Loading runs...</div>
        ) : sorted.length === 0 ? (
          <div className="px-5 py-10 text-center text-slate-400 text-sm">No runs found.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 border-b border-slate-100">
                <tr>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider w-6"></th>
                  <SortHeader sortKey="run_name" label="Run Name" onToggle={toggleSort} />
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Run ID</th>
                  <SortHeader sortKey="accuracy" label="Accuracy" onToggle={toggleSort} />
                  <SortHeader sortKey="f1" label="F1" onToggle={toggleSort} />
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Precision</th>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Recall</th>
                  <SortHeader sortKey="roc_auc" label="ROC-AUC" onToggle={toggleSort} />
                  <SortHeader sortKey="start_time" label="Started" onToggle={toggleSort} />
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-50">
                {sorted.map(r => {
                  const isChamp = (r.metrics.f1 ?? 0) === bestF1
                  return (
                    <tr key={r.run_id}
                      onClick={() => setSelected(selected?.run_id === r.run_id ? null : r)}
                      className={`cursor-pointer transition-colors ${selected?.run_id === r.run_id ? 'bg-indigo-50' : 'hover:bg-slate-50'}`}>
                      <td className="px-4 py-3">
                        {isChamp && <Trophy size={13} className="text-amber-500" />}
                      </td>
                      <td className="px-4 py-3 font-medium text-slate-800">{r.run_name || '—'}</td>
                      <td className="px-4 py-3 font-mono text-xs text-slate-400">{r.run_id.slice(0, 12)}…</td>
                      {['accuracy', 'f1', 'precision', 'recall', 'roc_auc'].map(k => (
                        <td key={k} className="px-4 py-3 text-slate-700">
                          {r.metrics[k] != null ? `${(r.metrics[k] * 100).toFixed(2)}%` : '—'}
                        </td>
                      ))}
                      <td className="px-4 py-3 text-slate-400 text-xs whitespace-nowrap">
                        {r.start_time ? new Date(r.start_time).toLocaleString() : '—'}
                      </td>
                      <td className="px-4 py-3"><StatusBadge status={r.status} /></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Run detail drawer */}
      {selected && (
        <div className="card p-5 fade-in">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-slate-700">Run Details — {selected.run_name || selected.run_id.slice(0, 12)}</h3>
            <button
              onClick={() => setSelected(null)}
              aria-label="Close run details"
              className="text-slate-400 hover:text-slate-600 text-xs"
            >
              Close
            </button>
          </div>
          <div className="grid grid-cols-2 gap-5">
            <div>
              <p className="text-xs font-semibold text-slate-500 uppercase mb-2">Parameters</p>
              {Object.keys(selected.params).length === 0 ? <p className="text-xs text-slate-400">None</p> : (
                <div className="space-y-1">
                  {Object.entries(selected.params).map(([k, v]) => (
                    <div key={k} className="flex justify-between text-xs">
                      <span className="text-slate-500 font-mono">{k}</span>
                      <span className="font-semibold text-slate-700">{v}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <div>
              <p className="text-xs font-semibold text-slate-500 uppercase mb-2">Metrics</p>
              <div className="space-y-1">
                {Object.entries(selected.metrics).map(([k, v]) => (
                  <div key={k} className="flex justify-between text-xs">
                    <span className="text-slate-500">{k}</span>
                    <span className="font-semibold text-slate-700">{(v * 100).toFixed(3)}%</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
