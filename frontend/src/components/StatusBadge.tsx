interface Props { status: string; size?: 'sm' | 'md' }

const map: Record<string, string> = {
  ok:       'bg-emerald-50 text-emerald-700 border-emerald-200',
  degraded: 'bg-amber-50 text-amber-700 border-amber-200',
  FINISHED: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  RUNNING:  'bg-blue-50 text-blue-700 border-blue-200',
  FAILED:   'bg-red-50 text-red-700 border-red-200',
  High:     'bg-red-50 text-red-700 border-red-200',
  Medium:   'bg-amber-50 text-amber-700 border-amber-200',
  Low:      'bg-emerald-50 text-emerald-700 border-emerald-200',
  Production: 'bg-indigo-50 text-indigo-700 border-indigo-200',
}

export default function StatusBadge({ status, size = 'sm' }: Props) {
  const cls = map[status] ?? 'bg-slate-50 text-slate-600 border-slate-200'
  return (
    <span className={`inline-flex items-center border rounded-full font-medium ${size === 'sm' ? 'px-2 py-0.5 text-xs' : 'px-3 py-1 text-sm'} ${cls}`}>
      {status}
    </span>
  )
}
