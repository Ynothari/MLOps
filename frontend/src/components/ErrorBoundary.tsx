import { AlertTriangle } from 'lucide-react'
import { Component, type ErrorInfo, type ReactNode } from 'react'

type Props = { children: ReactNode }
type State = { hasError: boolean }

export default class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false }

  static getDerivedStateFromError() {
    return { hasError: true }
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('UI crash caught by boundary', error, errorInfo)
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-slate-50 p-6">
          <div className="mx-auto max-w-xl card p-6 text-center">
            <AlertTriangle className="mx-auto mb-3 text-red-500" size={28} />
            <h1 className="text-lg font-semibold text-slate-800">Something went wrong</h1>
            <p className="mt-2 text-sm text-slate-500">
              Refresh the page to recover. If the problem continues, restart the frontend or API.
            </p>
          </div>
        </div>
      )
    }

    return this.props.children
  }
}
