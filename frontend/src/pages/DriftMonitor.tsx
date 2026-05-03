import { useState, useRef } from 'react'
import { api, getApiErrorMessage, type DriftCheckResponse } from '../api'
import PageHeader from '../components/PageHeader'
import { Upload, AlertTriangle, CheckCircle, RefreshCw, FileText, X } from 'lucide-react'

export default function DriftMonitor() {
  const [file, setFile]       = useState<File | null>(null)
  const [result, setResult]   = useState<DriftCheckResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState<string | null>(null)
  const [drag, setDrag]       = useState(false)
  const inputRef              = useRef<HTMLInputElement>(null)

  const handleFile = (f: File) => {
    if (!f.name.endsWith('.csv')) { setError('Please upload a .csv file.'); return }
    setFile(f); setError(null); setResult(null)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDrag(false)
    const f = e.dataTransfer.files[0]; if (f) handleFile(f)
  }

  const handleSubmit = async () => {
    if (!file) return
    setLoading(true); setError(null)
    try { setResult(await api.driftCheck(file)) }
    catch (err: unknown) { setError(getApiErrorMessage(err, 'Drift check failed.')) }
    finally { setLoading(false) }
  }

  const scoreColor = (s: number) => s > 0.3 ? 'text-red-600' : s > 0.15 ? 'text-amber-600' : 'text-emerald-600'
  const barColor   = (s: number) => s > 0.3 ? 'bg-red-500' : s > 0.15 ? 'bg-amber-500' : 'bg-emerald-500'

  return (
    <div className="p-6 space-y-6 fade-in">
      <PageHeader title="Drift Monitor" subtitle="Detect data distribution shift between training and production batches" />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload */}
        <div className="space-y-4">
          <div className="card p-5">
            <h3 className="text-sm font-semibold text-slate-700 mb-3">Upload Batch Dataset</h3>
            <div
              role="button"
              tabIndex={0}
              onDragOver={e => { e.preventDefault(); setDrag(true) }}
              onDragLeave={() => setDrag(false)}
              onDrop={handleDrop}
              onClick={() => inputRef.current?.click()}
              onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  inputRef.current?.click()
                }
              }}
              aria-label="Upload drift monitoring CSV"
              className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all
                ${drag ? 'border-indigo-400 bg-indigo-50' : file ? 'border-emerald-300 bg-emerald-50' : 'border-slate-200 hover:border-indigo-300 hover:bg-slate-50'}`}
            >
              <input ref={inputRef} type="file" accept=".csv" className="hidden"
                onChange={e => e.target.files?.[0] && handleFile(e.target.files[0])} />
              {file ? (
                <div className="flex items-center justify-center gap-3">
                  <FileText size={20} className="text-emerald-600" />
                  <div className="text-left">
                    <p className="text-sm font-semibold text-emerald-700">{file.name}</p>
                    <p className="text-xs text-emerald-600">{(file.size / 1024).toFixed(1)} KB</p>
                  </div>
                  <button type="button" onClick={e => { e.stopPropagation(); setFile(null); setResult(null) }}
                    aria-label="Remove selected CSV"
                    className="ml-2 text-slate-400 hover:text-slate-600">
                    <X size={14} />
                  </button>
                </div>
              ) : (
                <>
                  <Upload size={24} className="mx-auto text-slate-400 mb-2" />
                  <p className="text-sm font-medium text-slate-600">Drop CSV here or click to browse</p>
                  <p className="text-xs text-slate-400 mt-1">Must match training data schema</p>
                </>
              )}
            </div>

            {error && (
              <div className="mt-3 flex items-center gap-2 bg-red-50 border border-red-200 text-red-700 px-3 py-2 rounded-lg text-sm">
                <AlertTriangle size={13} /> {error}
              </div>
            )}

            <button onClick={handleSubmit} disabled={!file || loading}
              className="mt-4 w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 text-white font-semibold rounded-lg text-sm transition-colors shadow-sm">
              <RefreshCw size={14} className={loading ? 'spin' : ''} />
              {loading ? 'Analysing...' : 'Run Drift Check'}
            </button>
          </div>

          {/* Info card */}
          <div className="card p-5 bg-slate-50">
            <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">How it works</h3>
            <div className="space-y-2 text-xs text-slate-600">
              {[
                'Upload a CSV with the same columns as training data',
                'Evidently AI compares feature distributions (DataDrift + TargetDrift)',
                'Drift score = proportion of features that drifted',
                'If score > 30%, retraining is triggered automatically',
                'An HTML report is saved to reports/',
              ].map((s, i) => (
                <div key={i} className="flex items-start gap-2">
                  <span className="w-4 h-4 rounded-full bg-indigo-100 text-indigo-600 text-[10px] font-bold flex items-center justify-center flex-shrink-0 mt-0.5">{i + 1}</span>
                  <span>{s}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Results */}
        <div className="space-y-4">
          {!result && !loading && (
            <div className="card p-10 text-center">
              <Upload size={28} className="mx-auto text-slate-300 mb-3" />
              <p className="text-sm text-slate-400">Upload a CSV and run the drift check to see results here.</p>
            </div>
          )}

          {loading && (
            <div className="card p-10 text-center">
              <RefreshCw size={24} className="mx-auto text-indigo-400 spin mb-3" />
              <p className="text-sm text-slate-500">Running Evidently AI analysis...</p>
            </div>
          )}

          {result && (
            <>
              {/* Score card */}
              <div className={`card p-5 border ${result.drift_detected ? 'border-red-200 bg-red-50' : 'border-emerald-200 bg-emerald-50'} fade-in`}>
                <div className="flex items-center gap-2 mb-4">
                  {result.drift_detected
                    ? <AlertTriangle size={18} className="text-red-600" />
                    : <CheckCircle size={18} className="text-emerald-600" />}
                  <span className={`font-semibold ${result.drift_detected ? 'text-red-700' : 'text-emerald-700'}`}>
                    {result.drift_detected ? 'Data Drift Detected' : 'No Significant Drift'}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-4 mb-4">
                  <div className="bg-white/70 rounded-xl p-3">
                    <p className="text-xs text-slate-500 mb-1">Drift Score</p>
                    <p className={`text-3xl font-bold ${scoreColor(result.drift_score)}`}>
                      {(result.drift_score * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div className="bg-white/70 rounded-xl p-3">
                    <p className="text-xs text-slate-500 mb-1">Retraining</p>
                    <p className={`text-sm font-semibold mt-1 ${result.retraining_triggered ? 'text-amber-700' : 'text-slate-500'}`}>
                      {result.retraining_triggered ? 'Auto-triggered' : 'Not triggered'}
                    </p>
                  </div>
                </div>

                <div className="relative w-full bg-white/60 rounded-full h-3">
                  <div className="absolute left-[30%] top-0 bottom-0 w-0.5 bg-amber-400 z-10 rounded" />
                  <div className={`h-3 rounded-full transition-all ${barColor(result.drift_score)}`}
                    style={{ width: `${Math.min(result.drift_score * 100, 100)}%` }} />
                </div>
                <div className="flex justify-between text-xs text-slate-400 mt-1">
                  <span>0%</span><span className="text-amber-600">30% threshold</span><span>100%</span>
                </div>
              </div>

              {/* Drifted features */}
              <div className="card p-5 fade-in">
                <h3 className="text-sm font-semibold text-slate-700 mb-3">
                  Drifted Features
                  <span className="ml-2 text-xs font-normal text-slate-400">({result.drifted_features.length} of 20)</span>
                </h3>
                {result.drifted_features.length === 0 ? (
                  <p className="text-sm text-slate-400">No individual features drifted.</p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {result.drifted_features.map(f => (
                      <span key={f} className="px-2.5 py-1 bg-red-50 border border-red-200 text-red-700 rounded-full text-xs font-medium">{f}</span>
                    ))}
                  </div>
                )}
              </div>

              {/* Report path */}
              <div className="card p-4 fade-in">
                <div className="flex items-center gap-2">
                  <FileText size={14} className="text-slate-400" />
                  <span className="text-xs text-slate-500">HTML report:</span>
                  <code className="text-xs text-indigo-600 font-mono truncate">{result.report_path}</code>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
