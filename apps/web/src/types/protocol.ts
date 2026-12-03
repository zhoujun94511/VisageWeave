export const PROTOCOL_VERSION = '1.0.0'

export type SessionState =
  | 'CREATED'
  | 'NEGOTIATING'
  | 'RUNNING'
  | 'PAUSED'
  | 'STOPPING'
  | 'STOPPED'
  | 'FAILED'

export type QualityPreset = '360p15' | '480p15' | '480p30' | '720p24' | '720p30' | '720p60'

export interface FaceBox {
  index: number
  bbox: number[]
  score: number
  landmarks?: number[][]
}

export interface CapabilitiesResponse {
  protocol_version: string
  min_client_protocol: string
  available_models?: Array<Record<string, unknown>>
  active_backend: string
  available_backends: string[]
  quality_presets: QualityPreset[]
  active_sessions: number
  max_sessions: number
  models_ready: boolean
  missing_models: string[]
  ice_servers: RTCIceServer[]
  auth_valid?: boolean | null
}

export interface SourceAssetResponse {
  asset_id: string
  face_count: number
  faces: FaceBox[]
  selected_face_index: number | null
  ttl_seconds: number
  expires_at?: number
  input_count?: number
  fused_count?: number
  skipped_count?: number
}

export interface SessionMetrics {
  input_fps: number
  output_fps: number
  dropped_frames: number
  queue_depth: number
  server_process_ms: number
  decode_ms?: number
  detect_ms: number
  swap_ms: number
  enhance_ms?: number
  encode_ms?: number
  bypass_frames: number
  bypass_reason: string | null
  active_backend: string
  model_name: string
}

export interface SessionStatusResponse {
  session_id: string
  state: SessionState
  config_generation: number
  paused: boolean
  asset_id?: string
  selected_face_index?: number
  quality?: QualityPreset
  error_code: string | null
  error_message: string | null
  metrics: SessionMetrics
}

export type JobState = 'QUEUED' | 'PROCESSING' | 'COMPLETED' | 'FAILED' | 'CANCELLED'

export interface TargetAssetResponse {
  target_asset_id: string
  media_type: 'image' | 'video'
  mime_type: string
  size_bytes: number
  ttl_seconds?: number
  expires_at?: number
}

export interface JobStatusResponse {
  job_id: string
  state: JobState
  media_type: 'image' | 'video'
  progress: number
  processed_frames: number
  total_frames: number
  active_backend: string
  output_ready: boolean
  output_mime: string | null
  error_code: string | null
  error_message: string | null
  expires_at?: number
}
