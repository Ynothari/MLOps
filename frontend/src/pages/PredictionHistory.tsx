import { Fragment, useCallback, useEffect, useState, useMemo } from 'react'
import { api, getApiErrorMessage, type PredictionLog } from '../api'
import PageHeader from '../components/PageHeader'
import StatusBadge from '../components/StatusBadge'
import { Search, Download } from 'lucide-react'

export default function PredictionHistory() {
  const [logs, setLogs]       = useState<PredictionLog[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState<string | null>(null)
  const [search, setSearch]   = useState('')
  const [filter, setFilter]   = useState<'all' | 'High' | 'Medium' | 'Low'>('all')
  const [limit, setLimit]     = useState(50)
  const [expanded, setExpanded] = useState<number | null>(null)

  const load = useCallback(async () => {
    setLoading(true); setError(null)
    try { setLogs(await api.predictionLogs(limit)) }
    catch (err) { setError(getApiErrorMessage(err, 'Could not fetch prediction logs.')) }
    finally { setLoading(false) }
  }, [limit])

  useEffect(() => {
    const timer = window.setTimeout(() => { void load() }, 0)
    return () => window.clearTimeout(timer)
  }, [load])

  const filtered = useMemo(() => logs.filter(l => {
    const matchRisk = filter === 'all' || l.risk_level === filter
    const matchSearch = search === '' || l.timestamp.includes(search) || l.risk_level.toLowerCase().includes(search.toLowerCase())
    return matchRisk && matchSearch
  }), [logs, filter, search])

  const exportCSV = () => {
    const header = 'id,prediction,probability,risk_level,timestamp'
    const rows = filtered.map(l => `${l.id},${l.prediction},${l.probability},${l.risk_level},${l.timestamp}`)
    const blob = new Blob([[header, ...rows].join('\n')], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a'); a.href = url; a.download = 'prediction_logs.csv'; a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="p-6 space-y-6 fade-in">
      <PageHeader
        title="Prediction Log"
        subtitle="Full audit trail of all inference requests"
        onRefresh={load}
        loading={loading}
        actions={
          <button onClick={exportCSV} className="flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors">
            <Download size={13} /> Export CSV
          </button>
        }
      />

      {error && <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-xl text-sm">{error}</div>}

      {/* Filters */}
      <div className="card p-4 flex flex-wrap items-center gap-3">
        <div className="relative">
          <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
          <input value={search} onChange={e => setSearch(e.target.value)}
            aria-label="Search prediction logs"
            placeholder="Search logs..."
            className="pl-8 pr-3 py-2 text-sm bg-slate-50 border border-slate-200 rounded-lg w-48 focus:outline-none focus:border-indigo-400 transition-colors" />
        </div>

        <div className="flex gap-1 bg-slate-100 rounded-lg p-0.5">
          {(['all', 'High', 'Medium', 'Low'] as const).map(f => (
            <button key={f} onClick={() => setFilter(f)}
              className={`px-3 py-1 text-xs font-medium rounded-md transition-colors
                ${filter === f ? 'bg-white text-slate-800 shadow-sm' : 'text-slate-500 hover:text-slate-700'}`}>
              {f === 'all' ? 'All' : f}
            </button>
          ))}
        </div>

        <select value={limit} onChange={e => setLimit(+e.target.value)}
          aria-label="Prediction log result limit"
          className="text-sm bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 focus:outline-none focus:border-indigo-400">
          {[25, 50, 100, 200].map(n => <option key={n} value={n}>Last {n}</option>)}
        </select>

        <span className="text-xs text-slate-400 ml-auto">{filtered.length} records</span>
      </div>

      {/* Table */}
      <div className="card overflow-hidden">
        {loading ? (
          <div className="p-10 text-center text-slate-400 text-sm">Loading logs...</div>
        ) : filtered.length === 0 ? (
          <div className="p-10 text-center text-slate-400 text-sm">
            No predictions logged yet. Run a prediction to see it here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 border-b border-slate-100">
                <tr>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">ID</th>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Prediction</th>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Probability</th>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Risk Level</th>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Timestamp</th>
                  <th className="px-4 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Features</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-50">
                {filtered.map(l => (
                  <Fragment key={l.id}>
                    <tr key={l.id} className="hover:bg-slate-50 transition-colors">
                      <td className="px-4 py-3 text-slate-400 font-mono text-xs">#{l.id}</td>
                      <td className="px-4 py-3">
                        <span className={`font-semibold ${l.prediction === 1 ? 'text-red-600' : 'text-emerald-600'}`}>
                          {l.prediction === 1 ? 'Churn' : 'Retain'}
                        </span>
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <div className="w-16 bg-slate-100 rounded-full h-1.5">
                            <div className={`h-1.5 rounded-full ${l.risk_level === 'High' ? 'bg-red-500' : l.risk_level === 'Medium' ? 'bg-amber-500' : 'bg-emerald-500'}`}
                              style={{ width: `${l.probability * 100}%` }} />
                          </div>
                          <span className="text-slate-700 text-xs">{(l.probability * 100).toFixed(1)}%</span>
                        </div>
                      </td>
                      <td className="px-4 py-3"><StatusBadge status={l.risk_level} /></td>
                      <td className="px-4 py-3 text-slate-400 text-xs whitespace-nowrap">{new Date(l.timestamp).toLocaleString()}</td>
                      <td className="px-4 py-3">
                        <button onClick={() => setExpanded(expanded === l.id ? null : l.id)}
                          className="text-xs text-indigo-600 hover:text-indigo-800 font-medium">
                          {expanded === l.id ? 'Hide' : 'View'}
                        </button>
                      </td>
                    </tr>
                    {expanded === l.id && (
                      <tr key={`${l.id}-exp`} className="bg-slate-50">
                        <td colSpan={6} className="px-4 py-3">
                          <div className="grid grid-cols-4 sm:grid-cols-8 gap-2">
                            {Object.entries(l.features).map(([k, v]) => (
                              <div key={k} className="bg-white border border-slate-200 rounded-lg px-2 py-1.5">
                                <p className="text-[10px] text-slate-400">{k}</p>
                                <p className="text-xs font-semibold text-slate-700">{(v as number).toFixed(3)}</p>
                              </div>
                            ))}
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
