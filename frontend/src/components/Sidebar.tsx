import { NavLink } from 'react-router-dom'
import {
  LayoutDashboard, FlaskConical, Zap, Activity, History,
  Server, Brain, ChevronRight, X,
} from 'lucide-react'

const links = [
  { to: '/',            label: 'Dashboard',      icon: LayoutDashboard, end: true },
  { to: '/model',       label: 'Model Registry', icon: Server,          end: false },
  { to: '/experiments', label: 'Experiments',    icon: FlaskConical,    end: false },
  { to: '/predict',     label: 'Live Predict',   icon: Zap,             end: false },
  { to: '/drift',       label: 'Drift Monitor',  icon: Activity,        end: false },
  { to: '/history',     label: 'Prediction Log', icon: History,         end: false },
]

interface Props {
  open: boolean
  onClose: () => void
}

export default function Sidebar({ open, onClose }: Props) {
  return (
    <>
      {open && (
        <button
          className="fixed inset-0 z-30 bg-slate-900/30 lg:hidden"
          aria-label="Close navigation menu"
          onClick={onClose}
        />
      )}
      <aside
        className={`fixed top-0 left-0 z-40 flex h-screen flex-col border-r border-slate-200 bg-white transition-transform lg:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
        style={{ width: 'var(--sidebar-w)' }}
      >

      {/* Logo */}
      <div className="flex items-center justify-between gap-2.5 border-b border-slate-100 px-5 py-4">
        <div className="flex items-center gap-2.5">
        <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center">
          <Brain size={16} className="text-white" />
        </div>
        <div>
          <p className="text-sm font-bold text-slate-800 leading-none">MLFlowOps</p>
          <p className="text-[10px] text-slate-400 mt-0.5">Churn Intelligence</p>
        </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close navigation menu"
          className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 lg:hidden"
        >
          <X size={16} />
        </button>
      </div>

      {/* Nav */}
      <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto">
        <p className="px-3 text-[10px] font-semibold text-slate-400 uppercase tracking-widest mb-2">Navigation</p>
        {links.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} onClick={onClose}
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all group
               ${isActive
                 ? 'bg-indigo-50 text-indigo-700 border border-indigo-100'
                 : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'}`
            }
          >
            {({ isActive }) => (
              <>
                <Icon size={16} className={isActive ? 'text-indigo-600' : 'text-slate-400 group-hover:text-slate-600'} />
                <span className="flex-1">{label}</span>
                {isActive && <ChevronRight size={13} className="text-indigo-400" />}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div className="px-4 py-3 border-t border-slate-100">
        <p className="text-[10px] text-slate-400">v1.0.0 · MLflow + FastAPI</p>
      </div>
      </aside>
    </>
  )
}
