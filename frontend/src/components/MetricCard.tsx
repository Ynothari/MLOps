import type { LucideIcon } from 'lucide-react'

interface Props {
  label: string
  value: number | null | undefined
  format?: 'percent' | 'decimal' | 'count' | 'raw'
  icon?: LucideIcon
  iconColor?: string
  iconBg?: string
  trend?: 'up' | 'down' | 'neutral'
  sub?: string
  loading?: boolean
}

export default function MetricCard({
  label, value, format = 'percent', icon: Icon,
  iconColor = 'text-indigo-600', iconBg = 'bg-indigo-50',
  trend, sub, loading,
}: Props) {
  const display = loading ? '...'
    : value == null ? '—'
    : format === 'percent' ? `${(value * 100).toFixed(2)}%`
    : format === 'decimal' ? value.toFixed(4)
    : format === 'count'   ? value.toLocaleString()
    : String(value)

  const trendEl = trend && trend !== 'neutral' && (
    <span className={`text-xs font-medium ${trend === 'up' ? 'text-emerald-600' : 'text-red-500'}`}>
      {trend === 'up' ? '↑' : '↓'}
    </span>
  )

  return (
    <div className="card card-hover p-5 fade-in">
      <div className="flex items-start justify-between mb-3">
        <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider">{label}</p>
        {Icon && (
          <div className={`w-8 h-8 rounded-lg ${iconBg} flex items-center justify-center`}>
            <Icon size={15} className={iconColor} />
          </div>
        )}
      </div>
      <div className="flex items-end gap-2">
        <p className={`text-2xl font-bold text-slate-800 ${loading ? 'animate-pulse' : ''}`}>{display}</p>
        {trendEl}
      </div>
      {sub && <p className="text-xs text-slate-400 mt-1">{sub}</p>}
    </div>
  )
}
