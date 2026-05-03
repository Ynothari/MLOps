import { useEffect, useState } from 'react'
import { api, getApiErrorMessage, type HealthResponse } from '../api'
import { Bell, Menu, Wifi, WifiOff } from 'lucide-react'
import { useLocation } from 'react-router-dom'

const titles: Record<string, string> = {
  '/':            'Dashboard',
  '/model':       'Model Registry',
  '/experiments': 'Experiments',
  '/predict':     'Live Predict',
  '/drift':       'Drift Monitor',
  '/history':     'Prediction Log',
}

interface Props {
  onOpenMenu: () => void
}

export default function Topbar({ onOpenMenu }: Props) {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [connectionLabel, setConnectionLabel] = useState('Checking API...')
  const location = useLocation()

  useEffect(() => {
    const refreshHealth = () =>
      api.health()
        .then((next) => {
          setHealth(next)
          setConnectionLabel(next.status === 'ok' ? 'API online' : 'API degraded')
        })
        .catch((error) => {
          setHealth(null)
          setConnectionLabel(getApiErrorMessage(error, 'API unavailable'))
        })

    refreshHealth()
    const t = setInterval(refreshHealth, 30000)
    return () => clearInterval(t)
  }, [])

  const title = titles[location.pathname] ?? 'MLFlowOps'

  return (
    <header className="sticky top-0 z-20 flex h-14 items-center justify-between border-b border-slate-200 bg-white px-4 sm:px-6">
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onOpenMenu}
          aria-label="Open navigation menu"
          className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 lg:hidden"
        >
          <Menu size={16} />
        </button>
        <h2 className="text-sm font-semibold text-slate-700">{title}</h2>
      </div>
      <div className="flex items-center gap-2 sm:gap-3">
        {/* API status */}
        <div aria-live="polite" className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium sm:flex
          ${health?.status === 'ok'
            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
            : health === null
              ? 'bg-slate-50 text-slate-500 border-slate-200'
              : 'bg-amber-50 text-amber-700 border-amber-200'}`}>
          {health?.status === 'ok'
            ? <><span className="w-1.5 h-1.5 rounded-full bg-emerald-500 pulse-dot" /><Wifi size={11} /> API Online</>
            : health === null
              ? <><span className="w-1.5 h-1.5 rounded-full bg-slate-400" /><WifiOff size={11} /> Connecting...</>
              : <><span className="w-1.5 h-1.5 rounded-full bg-amber-500 pulse-dot" /><WifiOff size={11} /> Degraded</>}
        </div>
        <span className="sr-only" aria-live="polite">{connectionLabel}</span>

        {health?.model_name && (
          <div className="hidden rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-500 xl:block">
            Model: <span className="font-medium text-slate-700">{health.model_name}</span>
          </div>
        )}

        <button
          aria-label="Notifications"
          className="flex h-8 w-8 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-100"
        >
          <Bell size={15} />
        </button>
      </div>
    </header>
  )
}
