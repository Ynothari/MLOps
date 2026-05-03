import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { useState } from 'react'
import ErrorBoundary from './components/ErrorBoundary'
import Sidebar from './components/Sidebar'
import Topbar from './components/Topbar'
import Dashboard from './pages/Dashboard'
import ModelRegistry from './pages/ModelRegistry'
import Experiments from './pages/Experiments'
import LivePredict from './pages/LivePredict'
import DriftMonitor from './pages/DriftMonitor'
import PredictionHistory from './pages/PredictionHistory'
import NotFound from './pages/NotFound'

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false)

  return (
    <ErrorBoundary>
      <BrowserRouter>
        <div className="flex min-h-screen bg-slate-50">
          <Sidebar open={sidebarOpen} onClose={() => setSidebarOpen(false)} />
          <div className="flex min-h-screen flex-1 flex-col lg:ml-[var(--sidebar-w)]">
            <Topbar onOpenMenu={() => setSidebarOpen(true)} />
            <main className="flex-1 overflow-auto">
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/model" element={<ModelRegistry />} />
                <Route path="/experiments" element={<Experiments />} />
                <Route path="/predict" element={<LivePredict />} />
                <Route path="/drift" element={<DriftMonitor />} />
                <Route path="/history" element={<PredictionHistory />} />
                <Route path="*" element={<NotFound />} />
              </Routes>
            </main>
          </div>
        </div>
      </BrowserRouter>
    </ErrorBoundary>
  )
}
