import { useCallback, useEffect, useState } from 'react'
import { api, getApiErrorMessage, type MetricsResponse, type PredictionLog, type StatsResponse } from '../api'
import MetricCard from '../components/MetricCard'
import PageHeader from '../components/PageHeader'
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, ResponsiveContainer, Tooltip,
  PieChart, Pie, Cell, Legend, AreaChart, Area, XAxis, YAxis, CartesianGrid,
} from 'recharts'
import {
  Target, TrendingUp, Users, AlertTriangle, CheckCircle,
  BarChart2, ShieldCheck, Activity,
} from 'lucide-react'

const RISK_COLORS = { High: '#ef4444', Medium: '#f59e0b', Low: '#10b981' }

export default function Dashboard() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null)
  const [stats, setStats]     = useState<StatsResponse | null>(null)
  const [logs, setLogs]       = useState<PredictionLog[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true); setError(null)
    try {
      const [m, s, history] = await Promise.all([api.metrics(), api.stats(), api.predictionLogs(120)])
      setMetrics(m); setStats(s)
      setLogs(history)
    } catch (err) {
      setError(getApiErrorMessage(err, 'Cannot reach the API. Make sure FastAPI is running on port 8000.'))
    } finally { setLoading(false) }
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => { void load() }, 0)
    return () => window.clearTimeout(timer)
  }, [load])

  const radarData = metrics ? [
    { metric: 'Accuracy',  value: +((metrics.accuracy  ?? 0) * 100).toFixed(1) },
    { metric: 'Precision', value: +((metrics.precision ?? 0) * 100).toFixed(1) },
    { metric: 'Recall',    value: +((metrics.recall    ?? 0) * 100).toFixed(1) },
    { metric: 'F1',        value: +((metrics.f1        ?? 0) * 100).toFixed(1) },
    { metric: 'ROC-AUC',   value: +((metrics.roc_auc   ?? 0) * 100).toFixed(1) },
  ] : []

  const pieData = stats?.by_risk
    ? Object.entries(stats.by_risk).map(([name, value]) => ({ name, value }))
    : []

  const trendData = logs
    .slice()
    .reverse()
    .reduce<Array<{ month: string; churn: number; retain: number }>>((acc, log) => {
      const month = new Date(log.timestamp).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
      const current = acc[acc.length - 1]
      if (current?.month === month) {
        current.churn += log.prediction === 1 ? 1 : 0
        current.retain += log.prediction === 0 ? 1 : 0
        return acc
      }
      acc.push({
        month,
        churn: log.prediction === 1 ? 1 : 0,
        retain: log.prediction === 0 ? 1 : 0,
      })
      return acc
    }, [])
    .slice(-10)

  return (
    <div className="p-6 space-y-6 fade-in">
      <PageHeader
        title="Dashboard"
        subtitle="Champion model performance and prediction analytics"
        onRefresh={load}
        loading={loading}
      />

      {error && (
        <div className="flex items-center gap-2 bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-xl text-sm">
          <AlertTriangle size={15} /> {error}
        </div>
      )}

      {/* KPI row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="F1 Score"    value={metrics?.f1}        icon={Target}     iconColor="text-indigo-600" iconBg="bg-indigo-50"  loading={loading} />
        <MetricCard label="ROC-AUC"     value={metrics?.roc_auc}   icon={TrendingUp} iconColor="text-violet-600" iconBg="bg-violet-50"  loading={loading} />
        <MetricCard label="Accuracy"    value={metrics?.accuracy}  icon={ShieldCheck} iconColor="text-emerald-600" iconBg="bg-emerald-50" loading={loading} />
        <MetricCard label="Total Predictions" value={stats?.total_predictions} format="count" icon={Users} iconColor="text-blue-600" iconBg="bg-blue-50" loading={loading} />
      </div>

      {/* Second row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Precision"   value={metrics?.precision} icon={BarChart2}  iconColor="text-cyan-600"   iconBg="bg-cyan-50"    loading={loading} />
        <MetricCard label="Recall"      value={metrics?.recall}    icon={Activity}   iconColor="text-pink-600"   iconBg="bg-pink-50"    loading={loading} />
        <MetricCard label="Churn Rate"  value={stats?.churn_rate}  icon={AlertTriangle} iconColor="text-red-600" iconBg="bg-red-50"     loading={loading} sub={`${stats?.churn_count ?? 0} churned`} />
        <MetricCard label="Avg Probability" value={stats?.avg_probability} icon={CheckCircle} iconColor="text-amber-600" iconBg="bg-amber-50" loading={loading} />
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">

        {/* Radar */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-700 mb-4">Performance Radar</h3>
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#e2e8f0" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: '#64748b', fontSize: 11 }} />
              <Radar dataKey="value" stroke="#4f46e5" fill="#4f46e5" fillOpacity={0.15} strokeWidth={2} dot={{ fill: '#4f46e5', r: 3 }} />
              <Tooltip contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, fontSize: 12 }} formatter={(v) => [`${v}%`]} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Risk distribution pie */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-700 mb-4">Risk Distribution</h3>
          {pieData.length === 0 ? (
            <div className="flex items-center justify-center h-[220px] text-slate-400 text-sm">No predictions yet</div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <PieChart>
                <Pie data={pieData} cx="50%" cy="50%" innerRadius={55} outerRadius={85} paddingAngle={3} dataKey="value">
                  {pieData.map((entry) => (
                    <Cell key={entry.name} fill={RISK_COLORS[entry.name as keyof typeof RISK_COLORS] ?? '#94a3b8'} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, fontSize: 12 }} />
                <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, color: '#64748b' }} />
              </PieChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* Drift score */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-slate-700 mb-1">Data Drift Score</h3>
          <p className="text-xs text-slate-400 mb-4">Latest batch vs. training distribution</p>
          {metrics?.drift_score == null ? (
            <div className="flex flex-col items-center justify-center h-[180px] gap-2">
              <Activity size={28} className="text-slate-300" />
              <p className="text-sm text-slate-400 text-center">No drift check run yet.<br />Upload a CSV in Drift Monitor.</p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-end gap-3">
                <span className={`text-4xl font-bold ${metrics.drift_score > 0.3 ? 'text-red-600' : metrics.drift_score > 0.15 ? 'text-amber-600' : 'text-emerald-600'}`}>
                  {(metrics.drift_score * 100).toFixed(1)}%
                </span>
                <span className={`text-sm mb-1 font-medium ${metrics.drift_score > 0.3 ? 'text-red-500' : 'text-emerald-600'}`}>
                  {metrics.drift_score > 0.3 ? 'Drift detected' : 'Stable'}
                </span>
              </div>
              <div className="relative w-full bg-slate-100 rounded-full h-3">
                <div className="absolute left-[30%] top-0 bottom-0 w-px bg-amber-400 z-10" />
                <div
                  className={`h-3 rounded-full transition-all ${metrics.drift_score > 0.3 ? 'bg-red-500' : metrics.drift_score > 0.15 ? 'bg-amber-500' : 'bg-emerald-500'}`}
                  style={{ width: `${Math.min(metrics.drift_score * 100, 100)}%` }}
                />
              </div>
              <div className="flex justify-between text-xs text-slate-400">
                <span>0%</span><span className="text-amber-500">30% threshold</span><span>100%</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Trend chart */}
      <div className="card p-5">
        <h3 className="text-sm font-semibold text-slate-700 mb-4">Prediction Trend</h3>
        {trendData.length === 0 ? (
          <div className="flex h-[200px] items-center justify-center text-sm text-slate-400">
            Run some predictions to populate the timeline.
          </div>
        ) : (
        <ResponsiveContainer width="100%" height={200}>
          <AreaChart data={trendData}>
            <defs>
              <linearGradient id="churnGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#ef4444" stopOpacity={0.15} />
                <stop offset="95%" stopColor="#ef4444" stopOpacity={0} />
              </linearGradient>
              <linearGradient id="retainGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#10b981" stopOpacity={0.15} />
                <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
            <XAxis dataKey="month" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
            <Tooltip contentStyle={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, fontSize: 12 }} />
            <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, color: '#64748b' }} />
            <Area type="monotone" dataKey="churn"  stroke="#ef4444" fill="url(#churnGrad)"  strokeWidth={2} dot={false} />
            <Area type="monotone" dataKey="retain" stroke="#10b981" fill="url(#retainGrad)" strokeWidth={2} dot={false} />
          </AreaChart>
        </ResponsiveContainer>
        )}
      </div>
    </div>
  )
}
