import axios from 'axios'

const client = axios.create({ baseURL: '/api', timeout: 10000 })

export interface HealthResponse { status: string; model_name: string }
export interface MetricsResponse {
  accuracy: number | null; precision: number | null; recall: number | null
  f1: number | null; roc_auc: number | null; drift_score: number | null
}
export interface PredictResponse { prediction: number; probability: number; risk_level: 'High' | 'Medium' | 'Low' }
export interface DriftCheckResponse {
  drift_detected: boolean; drift_score: number; drifted_features: string[]
  report_path: string; retraining_triggered: boolean
}
export interface Run {
  run_id: string; run_name: string; status: string; start_time: number
  metrics: Record<string, number>; params: Record<string, string>; tags: Record<string, string>
}
export interface PredictionLog {
  id: number; features: Record<string, number>; prediction: number
  probability: number; risk_level: string; timestamp: string
}
export interface ModelInfo {
  name: string; version: string; stage: string; run_id: string; run_name: string
  created_at: number; updated_at: number; params: Record<string, string>; metrics: Record<string, number>
}
export interface StatsResponse {
  total_predictions: number; churn_count: number; retain_count: number
  churn_rate: number; avg_probability: number; by_risk: Record<string, number>
}

export function getApiErrorMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    return error.response?.data?.detail ?? error.message ?? fallback
  }
  return fallback
}

export const api = {
  health:          () => client.get<HealthResponse>('/health').then(r => r.data),
  metrics:         () => client.get<MetricsResponse>('/metrics').then(r => r.data),
  runs:            () => client.get<Run[]>('/runs').then(r => r.data),
  modelInfo:       () => client.get<ModelInfo>('/model-info').then(r => r.data),
  stats:           () => client.get<StatsResponse>('/stats').then(r => r.data),
  predictionLogs:  (limit = 50) => client.get<PredictionLog[]>(`/prediction-logs?limit=${limit}`).then(r => r.data),
  predict:         (body: Record<string, number>) => client.post<PredictResponse>('/predict', body).then(r => r.data),
  driftCheck:      (file: File) => {
    const form = new FormData(); form.append('file', file)
    return client.post<DriftCheckResponse>('/drift-check', form).then(r => r.data)
  },
}
