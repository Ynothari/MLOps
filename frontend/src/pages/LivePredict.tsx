import { useState } from 'react'
import { api, getApiErrorMessage, type PredictResponse } from '../api'
import PageHeader from '../components/PageHeader'
import StatusBadge from '../components/StatusBadge'
import { Zap, AlertCircle, Shuffle, RotateCcw, TrendingUp } from 'lucide-react'

const FEATURES = Array.from({ length: 20 }, (_, i) => `feature_${i}`)

const RISK_CONFIG = {
  High:   { bg: 'bg-red-50',     border: 'border-red-200',   text: 'text-red-700',   bar: 'bg-red-500',     label: 'High Risk — Likely to Churn' },
  Medium: { bg: 'bg-amber-50',   border: 'border-amber-200', text: 'text-amber-700', bar: 'bg-amber-500',   label: 'Medium Risk — Monitor Closely' },
  Low:    { bg: 'bg-emerald-50', border: 'border-emerald-200', text: 'text-emerald-700', bar: 'bg-emerald-500', label: 'Low Risk — Likely to Retain' },
}

export default function LivePredict() {
  const [values, setValues]   = useState<Record<string, string>>(Object.fromEntries(FEATURES.map(f => [f, '0'])))
  const [result, setResult]   = useState<PredictResponse | null>(null)
  const [history, setHistory] = useState<PredictResponse[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault(); setLoading(true); setError(null); setResult(null)
    try {
      const body = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, parseFloat(v) || 0]))
      const res = await api.predict(body)
      setResult(res)
      setHistory(h => [res, ...h].slice(0, 10))
    } catch (err: unknown) {
      setError(getApiErrorMessage(err, 'Prediction failed. Make sure the API is running.'))
    } finally { setLoading(false) }
  }

  const fillRandom = () => {
    setValues(Object.fromEntries(FEATURES.map(f => [f, (Math.random() * 4 - 2).toFixed(4)])))
    setResult(null)
  }

  const reset = () => {
    setValues(Object.fromEntries(FEATURES.map(f => [f, '0'])))
    setResult(null); setError(null)
  }

  const cfg = result ? RISK_CONFIG[result.risk_level] : null

  return (
    <div className="p-6 space-y-6 fade-in">
      <PageHeader
        title="Live Prediction"
        subtitle="Submit customer features for real-time churn prediction"
        actions={
          <div className="flex gap-2">
            <button onClick={fillRandom} className="flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors">
              <Shuffle size={13} /> Random
            </button>
            <button onClick={reset} className="flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-slate-600 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors">
              <RotateCcw size={13} /> Reset
            </button>
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Form */}
        <div className="lg:col-span-2">
          <form onSubmit={handleSubmit} className="card p-5 space-y-5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-700">Feature Inputs</h3>
              <span className="text-xs text-slate-400">20 features · standardized values</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {FEATURES.map(f => (
                <div key={f}>
                  <label htmlFor={f} className="block text-xs font-medium text-slate-500 mb-1">{f}</label>
                  <input id={f} type="number" step="any" value={values[f]}
                    onChange={e => setValues(p => ({ ...p, [f]: e.target.value }))}
                    className="w-full bg-white border border-slate-200 text-slate-800 text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100 transition-all" />
                </div>
              ))}
            </div>

            {error && (
              <div className="flex items-center gap-2 bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg text-sm">
                <AlertCircle size={14} /> {error}
              </div>
            )}

            <button type="submit" disabled={loading}
              className="flex items-center gap-2 px-6 py-2.5 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white font-semibold rounded-lg text-sm transition-colors shadow-sm">
              <Zap size={15} />
              {loading ? 'Predicting...' : 'Run Prediction'}
            </button>
          </form>
        </div>

        {/* Result + History */}
        <div className="space-y-4">
          {/* Result */}
          {result && cfg && (
            <div className={`card p-5 border ${cfg.border} ${cfg.bg} fade-in`}>
              <div className="flex items-center gap-2 mb-4">
                <TrendingUp size={16} className={cfg.text} />
                <span className={`text-sm font-semibold ${cfg.text}`}>{cfg.label}</span>
              </div>
              <div className="space-y-3">
                <div className="flex justify-between items-center">
                  <span className="text-xs text-slate-500">Prediction</span>
                  <span className={`text-lg font-bold ${cfg.text}`}>{result.prediction === 1 ? 'Churn' : 'Retain'}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-xs text-slate-500">Probability</span>
                  <span className="text-lg font-bold text-slate-800">{(result.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-xs text-slate-500">Risk Level</span>
                  <StatusBadge status={result.risk_level} size="md" />
                </div>
                <div className="pt-1">
                  <div className="w-full bg-white/60 rounded-full h-2">
                    <div className={`h-2 rounded-full ${cfg.bar} transition-all`} style={{ width: `${result.probability * 100}%` }} />
                  </div>
                  <div className="flex justify-between text-xs text-slate-400 mt-1">
                    <span>0%</span><span>50%</span><span>100%</span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* History */}
          {history.length > 0 && (
            <div className="card p-4">
              <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">Recent Predictions</h3>
              <div className="space-y-2">
                {history.map((h, i) => (
                  <div key={`${h.prediction}-${h.probability}-${i}`} className="flex items-center justify-between py-1.5 border-b border-slate-50 last:border-0">
                    <div className="flex items-center gap-2">
                      <div className={`w-2 h-2 rounded-full ${h.risk_level === 'High' ? 'bg-red-500' : h.risk_level === 'Medium' ? 'bg-amber-500' : 'bg-emerald-500'}`} />
                      <span className="text-xs text-slate-600">{h.prediction === 1 ? 'Churn' : 'Retain'}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-slate-400">{(h.probability * 100).toFixed(1)}%</span>
                      <StatusBadge status={h.risk_level} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
