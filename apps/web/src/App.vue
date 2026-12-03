<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { locale, t, toggleLocale } from './i18n'
import {
  PROTOCOL_VERSION,
  type CapabilitiesResponse,
  type FaceBox,
  type JobStatusResponse,
  type QualityPreset,
  type SessionState,
  type SessionStatusResponse,
} from './types/protocol'

type AppMode = 'live' | 'image' | 'video'

const activeMode = ref<AppMode>('image')
let hasUserPickedMode = false
type PresetItem = { name: string; url: string; thumb?: string }
const presetBlobCache = new Map<string, Blob>()

const showSettings = ref(false)
const showTuning = ref(false)
const showPresets = ref(false)
const showConsentPrompt = ref(false)
const showDiagnostics = ref(false)
const bigView = ref<'remote' | 'local'>('remote')
const mediaFitMode = ref<'fit' | 'fill'>((localStorage.getItem('vw_media_fit') as 'fit' | 'fill') || 'fit')
function toggleMediaFitMode() {
  mediaFitMode.value = mediaFitMode.value === 'fit' ? 'fill' : 'fit'
  localStorage.setItem('vw_media_fit', mediaFitMode.value)
}

const presetSources = ref<PresetItem[]>([])
const presetTargets = ref<PresetItem[]>([])
const presetPickRole = ref<'source' | 'target'>('source')
const userUploadedSource = ref(false)
const userUploadedTarget = ref(false)

// Lock internal algorithm parameters to verified optimal defaults (never load stale localStorage knobs)
const enhanceStrength = ref(35)
const swapOpacity = ref(100)
const colorMatch = ref(true)
const colorMatchMode = ref<'lab' | 'reinhard' | 'hist'>('lab')
const mouthMask = ref(localStorage.getItem('vw_mouth_mask') === 'true')
const manyFaces = ref(localStorage.getItem('vw_many_faces') === 'true')
const useOccluder = ref(true)
const detectInterval = ref(1)
const maskBlur = ref(30)
const faceScale = ref(100)

function resolveDefaultServerUrl(): string {
  const envUrl = (import.meta as ImportMeta & { env?: Record<string, string | undefined> }).env?.VITE_API_BASE_URL
  if (envUrl) return envUrl.replace(/\/$/, '')
  if (typeof window !== 'undefined' && window.location.hostname) {
    const { protocol, hostname, port, origin } = window.location
    if (port === '5173') {
      // Under HTTPS Vite dev server, use same-origin Vite proxy (/v1 -> backend) so LAN clients only trust one cert.
      return protocol === 'https:' ? origin : `${protocol}//${hostname}:8010`
    }
    return origin
  }
  return 'http://127.0.0.1:8010'
}

function loadInitialServerUrl(): string {
  const fallback = resolveDefaultServerUrl()
  const saved = localStorage.getItem('vw_server_url')
  if (!saved) return fallback
  const host = typeof window !== 'undefined' ? window.location.hostname : ''
  const protocol = typeof window !== 'undefined' ? window.location.protocol : 'http:'
  const isRemoteHost = Boolean(host) && host !== 'localhost' && host !== '127.0.0.1'
  // Ignore stale http:// or localhost/127.0.0.1 saved values when opened over HTTPS or from a remote LAN host
  if (protocol === 'https:' && saved.startsWith('http://')) {
    return fallback
  }
  if (isRemoteHost && /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(saved)) {
    return fallback
  }
  return saved
}

const serverUrl = ref(loadInitialServerUrl())
const apiToken = ref(localStorage.getItem('vw_api_token') || 'dev-local-token-change-me')
const consentAck = ref(localStorage.getItem('vw_consent_ack') === 'true')
const sourceRightsAck = ref(localStorage.getItem('vw_rights_ack') === 'true')

const serverReachable = ref(false)
const capabilities = ref<CapabilitiesResponse | null>(null)
const userNotice = ref<string>(t.value.ready)
const errorSummary = ref<string | null>(null)
const errorDetail = ref<string | null>(null)

const devices = ref<MediaDeviceInfo[]>([])
const hasCamera = ref(false)
const showLanHttpBanner = ref(false)
const selectedDeviceId = ref<string>(localStorage.getItem('vw_cam_id') || '')
const facingMode = ref<'user' | 'environment'>('user')
const quality = ref<QualityPreset>((localStorage.getItem('vw_quality') as QualityPreset) || '480p30')
const cameraState = ref<'idle' | 'requesting' | 'active' | 'denied' | 'unavailable'>('idle')

const localVideoRef = ref<HTMLVideoElement | null>(null)
const remoteVideoRef = ref<HTMLVideoElement | null>(null)
const localStream = ref<MediaStream | null>(null)
const remoteStream = ref<MediaStream | null>(null)

const sourceFile = ref<File | null>(null)
const sourceFiles = ref<File[]>([])
const sourcePreviewUrl = ref<string | null>(null)
const assetId = ref<string | null>(null)
const sourceFaces = ref<FaceBox[]>([])
const selectedFaceIndex = ref<number>(0)

const sessionId = ref<string | null>(null)
const sessionToken = ref<string | null>(null)
const sessionState = ref<SessionState | 'IDLE'>('IDLE')
const paused = ref(false)
const sessionStatus = ref<SessionStatusResponse | null>(null)
const clientRenderMs = ref<number>(0)
const isSubmittingLive = ref(false)

const isRecording = ref(false)
const includeMicAudio = ref(localStorage.getItem('vw_mic_rec') === 'true')
const recordedUrl = ref<string | null>(null)
const recordedBlob = ref<Blob | null>(null)
const recordedExt = ref<'mp4' | 'webm'>('mp4')
const canWebShare = computed(
  () => typeof navigator !== 'undefined' && typeof navigator.share === 'function'
)

const targetFile = ref<File | null>(null)
const targetFileName = ref<string>('')
const targetPreviewUrl = ref<string | null>(null)
const targetAssetId = ref<string | null>(null)
const jobStatus = ref<JobStatusResponse | null>(null)
const jobOutputUrl = ref<string | null>(null)
const jobOutputBlob = ref<Blob | null>(null)
const isSubmittingJob = ref(false)

let mediaRecorder: MediaRecorder | null = null
let recordedChunks: BlobPart[] = []
let micStream: MediaStream | null = null
let pc: RTCPeerConnection | null = null
let ws: WebSocket | null = null
let pollTimer: number | null = null
let jobPollTimer: number | null = null
let lastRemoteFrameMono = 0
let modeEpoch = 0
let sessionEpoch = 0
let jobEpoch = 0
let pendingAction: (() => void) | null = null

watch([localVideoRef, localStream], ([el, stream]) => {
  if (!el) return
  if (el.srcObject !== stream) el.srcObject = stream ?? null
  if (stream) el.play().catch(() => {})
})

watch([remoteVideoRef, remoteStream], ([el, stream]) => {
  if (!el) return
  if (el.srcObject !== stream) el.srcObject = stream ?? null
  if (stream) {
    el.play().catch(() => {})
    const rv = el as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number) => void) => void
    }
    if (rv.requestVideoFrameCallback) {
      const tick = (now: number) => {
        if (lastRemoteFrameMono > 0) clientRenderMs.value = Math.round(now - lastRemoteFrameMono)
        lastRemoteFrameMono = now
        if (remoteStream.value === stream && remoteVideoRef.value === el) {
          rv.requestVideoFrameCallback?.(tick)
        }
      }
      rv.requestVideoFrameCallback(tick)
    }
  }
})

const isSecureOrigin = computed(() => window.isSecureContext)
const modelsReady = computed(() => capabilities.value?.models_ready ?? false)

const connectionBadgeText = computed(() => {
  if (!serverReachable.value) return t.value.disconnected
  if (!modelsReady.value) return t.value.missingModels
  return capabilities.value?.active_backend?.replace('ExecutionProvider', '') || t.value.connected
})

function saveSettings() {
  localStorage.setItem('vw_server_url', serverUrl.value)
  localStorage.setItem('vw_api_token', apiToken.value)
  localStorage.setItem('vw_consent_ack', String(consentAck.value))
  localStorage.setItem('vw_rights_ack', String(sourceRightsAck.value))
  localStorage.setItem('vw_quality', quality.value)
  localStorage.setItem('vw_cam_id', selectedDeviceId.value)
  localStorage.setItem('vw_mic_rec', String(includeMicAudio.value))
  localStorage.setItem('vw_enhance', String(enhanceStrength.value))
  localStorage.setItem('vw_opacity', String(swapOpacity.value))
  localStorage.setItem('vw_color_match', String(colorMatch.value))
  localStorage.setItem('vw_color_mode', colorMatchMode.value)
  localStorage.setItem('vw_mouth_mask', String(mouthMask.value))
  localStorage.setItem('vw_many_faces', String(manyFaces.value))
  localStorage.setItem('vw_use_occluder', String(useOccluder.value))
  localStorage.setItem('vw_detect_interval', String(detectInterval.value))
  localStorage.setItem('vw_mask_blur', String(maskBlur.value))
  localStorage.setItem('vw_face_scale', String(faceScale.value))
}

function closeSettingsModal() {
  saveSettings()
  showSettings.value = false
}

async function onQualityChange() {
  saveSettings()
  if (cameraState.value === 'active') {
    await startCamera()
  }
  if (pc) {
    const targetFps = quality.value.endsWith('60')
      ? 60
      : quality.value.endsWith('30')
        ? 30
        : quality.value.endsWith('24')
          ? 24
          : 15
    const targetBitrate = quality.value.startsWith('720p')
      ? (targetFps >= 60 ? 4_500_000 : 3_000_000)
      : quality.value === '480p30'
        ? 2_000_000
        : 1_200_000
    for (const sender of pc.getSenders()) {
      if (sender.track?.kind === 'video') {
        const params = sender.getParameters()
        if (params.encodings && params.encodings.length > 0) {
          params.encodings[0].maxBitrate = targetBitrate
          params.encodings[0].maxFramerate = targetFps
          sender.setParameters(params).catch(() => {})
        }
      }
    }
  }
  await patchConfig({ quality: quality.value })
}

function setError(summary: string, detail?: string) {
  errorSummary.value = summary
  errorDetail.value = detail ?? null
}

function clearError() {
  errorSummary.value = null
  errorDetail.value = null
}

function onLocaleChange(ev: Event) {
  const val = (ev.target as HTMLSelectElement).value
  const next = val === 'en' ? 'en' : 'zh-CN'
  if (locale.value !== next) toggleLocale()
  document.documentElement.lang = next
  document.title = 'VisageWeave'
  userNotice.value = serverReachable.value && capabilities.value
    ? (capabilities.value.models_ready
        ? `${t.value.serverReady} (${capabilities.value.active_backend})`
        : `${t.value.missingModelsList}${capabilities.value.missing_models.join(', ')}`)
    : ''
}

function localizedJobState(state: string): string {
  if (locale.value !== 'zh-CN') {
    const enMap: Record<string, string> = {
      QUEUED: 'Queued',
      PROCESSING: 'Processing',
      COMPLETED: 'Completed',
      FAILED: 'Failed',
      CANCELLED: 'Cancelled',
    }
    return enMap[state] || state
  }
  const zhMap: Record<string, string> = {
    QUEUED: '排队中',
    PROCESSING: '处理中',
    COMPLETED: '已完成',
    FAILED: '失败',
    CANCELLED: '已取消',
  }
  return zhMap[state] || state
}

function apiHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return { Authorization: `Bearer ${apiToken.value}`, ...extra }
}

function clearTargetAndJob() {
  jobEpoch += 1
  isSubmittingJob.value = false
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  const activeId = jobStatus.value?.job_id
  const activeSt = jobStatus.value?.state
  if (activeId && (activeSt === 'QUEUED' || activeSt === 'PROCESSING')) {
    fetchWithTimeout(`${serverUrl.value.replace(/\/$/, '')}/v1/jobs/${activeId}`, {
      method: 'DELETE',
      headers: apiHeaders(),
    }, 5000).catch(() => { /* ignore */ })
  }
  if (targetPreviewUrl.value) { URL.revokeObjectURL(targetPreviewUrl.value); targetPreviewUrl.value = null }
  if (jobOutputUrl.value) { URL.revokeObjectURL(jobOutputUrl.value); jobOutputUrl.value = null }
  targetFile.value = null
  targetFileName.value = ''
  targetAssetId.value = null
  jobStatus.value = null
  jobOutputBlob.value = null
}

function switchMode(mode: AppMode, fromUser = true) {
  if (fromUser) hasUserPickedMode = true
  modeEpoch += 1
  if (jobStatus.value && ['QUEUED', 'PROCESSING'].includes(jobStatus.value.state)) {
    void cancelFileJob()
  } else {
    jobEpoch += 1
    isSubmittingJob.value = false
    if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
    jobStatus.value = null
  }
  activeMode.value = mode
  clearError()
  if (mode !== 'live' && (sessionState.value !== 'IDLE' || isSubmittingLive.value)) stopSession()
  if (mode === 'video') {
    const isVideoFile = Boolean(targetFile.value?.type?.startsWith('video/'))
      || /\.(mp4|mov|webm|mkv|m4v)$/i.test(targetFileName.value)
    if (targetFile.value && !isVideoFile) {
      clearTargetAndJob()
    }
  } else if (mode === 'image') {
    const isImageFile = Boolean(targetFile.value?.type?.startsWith('image/'))
      || /\.(png|jpe?g|webp)$/i.test(targetFileName.value)
    if (targetFile.value && !isImageFile) {
      clearTargetAndJob()
    }
  }
}

function runWithConsent(fn: () => void) {
  if (consentAck.value && sourceRightsAck.value) {
    fn()
  } else {
    pendingAction = fn
    showConsentPrompt.value = true
  }
}

function confirmConsentAndRun() {
  consentAck.value = true
  sourceRightsAck.value = true
  saveSettings()
  showConsentPrompt.value = false
  const act = pendingAction
  pendingAction = null
  act?.()
}

async function fetchWithTimeout(input: RequestInfo | URL, init: RequestInit = {}, timeoutMs = 15000): Promise<Response> {
  const ctrl = new AbortController()
  const timer = window.setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    return await fetch(input, { ...init, signal: ctrl.signal })
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      throw new Error(locale.value === 'zh-CN' ? '网络请求超时，请检查服务端连接' : 'Request timed out')
    }
    throw err
  } finally {
    window.clearTimeout(timer)
  }
}

async function probeServer() {
  clearError()
  const prevUrl = localStorage.getItem('vw_server_url') || ''
  const prevToken = localStorage.getItem('vw_api_token') || ''
  if (prevUrl !== serverUrl.value || prevToken !== apiToken.value) {
    assetId.value = null
    targetAssetId.value = null
    presetSources.value = []
    presetTargets.value = []
    presetBlobCache.clear()
  }
  saveSettings()
  try {
    const res = await fetchWithTimeout(`${serverUrl.value.replace(/\/$/, '')}/v1/capabilities`, {
      headers: apiHeaders(),
    }, 5000)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const data: CapabilitiesResponse = await res.json()
    if (data.auth_valid === false) {
      throw new Error(locale.value === 'zh-CN' ? '访问令牌 (API Token) 无效' : 'Invalid API Token')
    }
    capabilities.value = data
    serverReachable.value = true
    userNotice.value = data.models_ready
      ? `${t.value.serverReady} (${data.active_backend})`
      : `${t.value.missingModelsList}${data.missing_models.join(', ')}`
    await fetchPresetsAndDefaults()
  } catch (err: unknown) {
    serverReachable.value = false
    capabilities.value = null
    setError(t.value.serverUnreachable, (err as Error).message)
    userNotice.value = t.value.notConnected
  }
}

async function refreshDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) {
    devices.value = []
    hasCamera.value = false
    if (!isSecureOrigin.value) {
      showLanHttpBanner.value = true
    }
    if (activeMode.value === 'live') switchMode('image', false)
    return
  }
  showLanHttpBanner.value = false
  let list: MediaDeviceInfo[] = []
  try {
    list = await navigator.mediaDevices.enumerateDevices()
  } catch {
    list = []
  }
  devices.value = list.filter((d) => d.kind === 'videoinput')
  hasCamera.value = devices.value.length > 0
  if (hasCamera.value && !hasUserPickedMode && activeMode.value === 'image') {
    switchMode('live', false)
  } else if (!hasCamera.value && activeMode.value === 'live') {
    switchMode('image', false)
  }
  const hasSelected = devices.value.some((d) => d.deviceId === selectedDeviceId.value)
  if ((!selectedDeviceId.value || !hasSelected) && devices.value.length > 0) {
    selectedDeviceId.value = devices.value[0].deviceId
  } else if (devices.value.length === 0) {
    selectedDeviceId.value = ''
  }
}

async function startCamera() {
  clearError()
  if (!isSecureOrigin.value || !navigator.mediaDevices?.getUserMedia) {
    cameraState.value = 'unavailable'
    setError(t.value.browserNoCam)
    return
  }
  stopCamera()
  cameraState.value = 'requesting'
  const [w, h, fps] =
    quality.value === '360p15'
      ? [640, 360, 15]
      : quality.value === '480p30'
        ? [854, 480, 30]
        : quality.value === '720p24'
          ? [1280, 720, 24]
          : quality.value === '720p30'
            ? [1280, 720, 30]
            : quality.value === '720p60'
              ? [1280, 720, 60]
              : [854, 480, 15]

  const videoConstraint: MediaTrackConstraints = selectedDeviceId.value
    ? { deviceId: { exact: selectedDeviceId.value }, width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: fps } }
    : { facingMode: facingMode.value, width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: fps } }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false })
    stream.getVideoTracks().forEach((track) => {
      track.addEventListener('ended', () => {
        cameraState.value = 'unavailable'
        setError(t.value.camDisconnected)
        stopSession()
      })
    })
    localStream.value = stream
    cameraState.value = 'active'
    if (localVideoRef.value) localVideoRef.value.srcObject = stream
    if (pc) {
      const newTrack = stream.getVideoTracks()[0]
      const sender = pc.getSenders().find((s) => s.track?.kind === 'video')
      if (sender && newTrack) await sender.replaceTrack(newTrack)
    }
    await refreshDevices()
    userNotice.value = t.value.camOpened
  } catch (err: unknown) {
    const name = (err as DOMException).name
    cameraState.value = name === 'NotAllowedError' || name === 'PermissionDeniedError' ? 'denied' : 'unavailable'
    setError(
      cameraState.value === 'denied'
        ? t.value.camPermDeniedErr
        : t.value.camNotFoundErr,
      (err as Error).message
    )
  }
}

function stopCamera() {
  if (localStream.value) {
    localStream.value.getTracks().forEach((t) => t.stop())
    localStream.value = null
  }
  if (localVideoRef.value) localVideoRef.value.srcObject = null
  if (cameraState.value === 'active') cameraState.value = 'idle'
}

async function switchFacingMode() {
  selectedDeviceId.value = ''
  facingMode.value = facingMode.value === 'user' ? 'environment' : 'user'
  await startCamera()
  const activeId = localStream.value?.getVideoTracks()[0]?.getSettings().deviceId
  if (activeId) selectedDeviceId.value = activeId
}

async function compressPortraitImage(file: File, maxDim = 1024): Promise<File> {
  if (file.size <= 350 * 1024 && file.type === 'image/jpeg') return file
  const tmpUrl = URL.createObjectURL(file)
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image()
      el.onload = () => resolve(el)
      el.onerror = () => reject(new Error('Image decode failed'))
      el.src = tmpUrl
    })
    const w = img.naturalWidth || img.width
    const h = img.naturalHeight || img.height
    const scale = Math.min(1, maxDim / Math.max(w, h, 1))
    const tw = Math.max(1, Math.round(w * scale))
    const th = Math.max(1, Math.round(h * scale))
    const canvas = document.createElement('canvas')
    canvas.width = tw
    canvas.height = th
    const ctx = canvas.getContext('2d')
    if (!ctx) return file
    ctx.drawImage(img, 0, 0, tw, th)
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.88)
    )
    canvas.width = 0
    canvas.height = 0
    if (!blob) return file
    const stem = file.name.replace(/\.[^.]+$/, '') || 'source'
    return new File([blob], `${stem}.jpg`, { type: 'image/jpeg' })
  } catch {
    return file
  } finally {
    URL.revokeObjectURL(tmpUrl)
  }
}

async function onSourceFileSelected(ev: Event) {
  clearError()
  const input = ev.target as HTMLInputElement
  const allPicked = Array.from(input.files ?? [])
  const wasTruncated = allPicked.length > 6
  const pickedRaw = allPicked.slice(0, 6)
  input.value = ''
  if (pickedRaw.length === 0) return

  // Sequentially downscale one-by-one to <= 1024px JPEG so iOS Safari never hits Jetsam OOM
  userNotice.value = t.value.uploading
  const picked: File[] = []
  for (const rawFile of pickedRaw) {
    picked.push(await compressPortraitImage(rawFile, 1024))
  }
  const file = picked[0]
  if (sourcePreviewUrl.value) URL.revokeObjectURL(sourcePreviewUrl.value)
  userUploadedSource.value = true
  sourceFile.value = file
  sourceFiles.value = picked
  sourcePreviewUrl.value = URL.createObjectURL(file)
  assetId.value = null
  sourceFaces.value = []
  selectedFaceIndex.value = 0
  const maxHint = wasTruncated
    ? (locale.value === 'zh-CN' ? '（最多支持融合 6 张）' : ' (max 6 photos fused)')
    : ''
  userNotice.value =
    picked.length > 1
      ? `${t.value.sourceSelected}${file.name} (+${picked.length - 1})${maxHint}`
      : `${t.value.sourceSelected}${file.name}`
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  jobEpoch += 1
  isSubmittingJob.value = false
  if (jobOutputUrl.value) { URL.revokeObjectURL(jobOutputUrl.value); jobOutputUrl.value = null }
  jobOutputBlob.value = null
  jobStatus.value = null
  if (activeMode.value === 'live' && ['RUNNING', 'PAUSED'].includes(sessionState.value)) {
    try {
      const sid = await uploadSourceAsset()
      if (sid) await patchConfig({ asset_id: sid, selected_face_index: selectedFaceIndex.value })
    } catch (err: unknown) {
      setError(t.value.procErrorPrefix, (err as Error).message)
    }
  }
}

async function fetchPresetsAndDefaults() {
  if (presetSources.value.length > 0) return
  const base = serverUrl.value.replace(/\/$/, '')
  try {
    const res = await fetch(`${base}/v1/presets`)
    if (!res.ok) return
    const data = await res.json()
    const pool: PresetItem[] = data.presets ?? data.sources ?? []
    presetSources.value = pool
    presetTargets.value = pool
    const defSrc: PresetItem | undefined =
      data.default_source ?? pool.find((x) => x.name === 'source_02.webp') ?? pool[0]
    const defTgt: PresetItem | undefined =
      data.default_target ?? pool.find((x) => x.name.startsWith('target')) ?? pool[1] ?? pool[0]
    if (!userUploadedSource.value && !sourceFile.value && defSrc) {
      await selectPresetSource(defSrc, false)
    }
    if (!userUploadedTarget.value && !targetFile.value && defTgt && activeMode.value !== 'video') {
      await selectPresetTarget(defTgt, false)
    }
  } catch { /* ignore when offline */ }
}

async function fetchPresetBlob(item: PresetItem): Promise<Blob | null> {
  const cached = presetBlobCache.get(item.name)
  if (cached) return cached
  const base = serverUrl.value.replace(/\/$/, '')
  const resp = await fetch(`${base}${item.url}`)
  if (!resp.ok) return null
  const blob = await resp.blob()
  presetBlobCache.set(item.name, blob)
  return blob
}

async function selectPresetSource(item: PresetItem, notify = true) {
  const blob = await fetchPresetBlob(item)
  if (!blob) return
  if (sourcePreviewUrl.value) URL.revokeObjectURL(sourcePreviewUrl.value)
  userUploadedSource.value = false
  const f = new File([blob], item.name, { type: blob.type || 'image/png' })
  sourceFile.value = f
  sourceFiles.value = [f]
  sourcePreviewUrl.value = URL.createObjectURL(blob)
  assetId.value = null
  sourceFaces.value = []
  selectedFaceIndex.value = 0
  if (notify) userNotice.value = `${t.value.sourceSelected}${item.name}`
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  jobEpoch += 1
  isSubmittingJob.value = false
  if (jobOutputUrl.value) { URL.revokeObjectURL(jobOutputUrl.value); jobOutputUrl.value = null }
  jobOutputBlob.value = null
  jobStatus.value = null
  if (activeMode.value === 'live' && ['RUNNING', 'PAUSED'].includes(sessionState.value)) {
    try {
      const sid = await uploadSourceAsset()
      if (sid) await patchConfig({ asset_id: sid, selected_face_index: 0 })
    } catch (err: unknown) {
      setError(t.value.fileJobFailed, (err as Error).message)
    }
  }
}

async function selectPresetTarget(item: PresetItem, notify = true) {
  const blob = await fetchPresetBlob(item)
  if (!blob) return
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  jobEpoch += 1
  isSubmittingJob.value = false
  if (targetPreviewUrl.value) URL.revokeObjectURL(targetPreviewUrl.value)
  userUploadedTarget.value = false
  targetFile.value = new File([blob], item.name, { type: blob.type || 'image/png' })
  targetFileName.value = item.name
  targetPreviewUrl.value = URL.createObjectURL(blob)
  targetAssetId.value = null
  jobStatus.value = null
  if (jobOutputUrl.value) { URL.revokeObjectURL(jobOutputUrl.value); jobOutputUrl.value = null }
  jobOutputBlob.value = null
  if (notify) userNotice.value = t.value.demoLoaded
}

async function openPresetGallery(role: 'source' | 'target' = 'source') {
  clearError()
  await fetchPresetsAndDefaults()
  presetPickRole.value = activeMode.value === 'image' ? role : 'source'
  showPresets.value = true
}

async function uploadSourceAsset(): Promise<string | null> {
  if (!sourceFile.value) return null
  const base = serverUrl.value.replace(/\/$/, '')
  const multi = sourceFiles.value.length > 1
  const form = new FormData()
  if (multi) {
    sourceFiles.value.forEach((f) => form.append('files', f))
  } else {
    form.append('file', sourceFile.value)
  }
  const endpoint = multi ? `${base}/v1/source-assets/blend` : `${base}/v1/source-assets`
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: apiHeaders(),
    body: form,
  })
  const payload = await res.json().catch(() => null)
  if (!res.ok) throw new Error(payload?.detail?.message || `HTTP ${res.status}`)
  assetId.value = payload.asset_id
  sourceFaces.value = payload.faces
  selectedFaceIndex.value = payload.selected_face_index ?? 0
  if (multi && typeof payload.fused_count === 'number' && (payload.skipped_count ?? 0) > 0) {
    userNotice.value =
      locale.value === 'zh-CN'
        ? `已融合 ${payload.fused_count}/${payload.input_count} 张人脸（跳过 ${payload.skipped_count} 张无人脸图）`
        : `Fused ${payload.fused_count}/${payload.input_count} faces (skipped ${payload.skipped_count} without face)`
  }
  return payload.asset_id
}

function onTargetFileSelected(ev: Event) {
  clearError()
  const input = ev.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  jobEpoch += 1
  isSubmittingJob.value = false
  if (targetPreviewUrl.value) URL.revokeObjectURL(targetPreviewUrl.value)
  userUploadedTarget.value = true
  targetFile.value = file
  targetFileName.value = file.name
  targetPreviewUrl.value = URL.createObjectURL(file)
  targetAssetId.value = null
  jobStatus.value = null
  if (jobOutputUrl.value) {
    URL.revokeObjectURL(jobOutputUrl.value)
    jobOutputUrl.value = null
  }
  jobOutputBlob.value = null
}

async function handlePrimaryAction() {
  if (activeMode.value === 'live') {
    if (sessionState.value !== 'IDLE') {
      await stopSession()
      return
    }
    if (isSubmittingLive.value) return
    if (!sourceFile.value) { setError(t.value.needSourceOrDemo); return }
    if (cameraState.value !== 'active') await startCamera()
    if (cameraState.value !== 'active') return
    runWithConsent(() => startSession())
  } else {
    if (isSubmittingJob.value || (jobStatus.value && ['QUEUED', 'PROCESSING'].includes(jobStatus.value.state))) {
      await cancelFileJob()
      return
    }
    if (!sourceFile.value) { setError(t.value.needSource); return }
    if (!targetFile.value) { setError(t.value.needTarget); return }
    runWithConsent(() => startFileJob())
  }
}

async function startSession() {
  clearError()
  if (!localStream.value) return
  const epoch = modeEpoch
  const sEpoch = ++sessionEpoch
  const isStale = () => sEpoch !== sessionEpoch || epoch !== modeEpoch
  isSubmittingLive.value = true
  try {
    let sidAsset = assetId.value || (await uploadSourceAsset())
    if (!sidAsset || isStale()) return
    const base = serverUrl.value.replace(/\/$/, '')
    const buildSessionPayload = (aid: string) => JSON.stringify({
      client_protocol_version: PROTOCOL_VERSION,
      asset_id: aid,
      selected_face_index: selectedFaceIndex.value,
      quality: quality.value,
      consent_acknowledged: true,
      enhance_strength: enhanceStrength.value / 100,
      color_match: colorMatch.value,
      color_match_mode: colorMatchMode.value,
      mouth_mask: mouthMask.value,
      swap_opacity: swapOpacity.value / 100,
      detect_interval: detectInterval.value,
      mask_blur: maskBlur.value / 100,
      face_scale: faceScale.value / 100,
      target_face_policy: manyFaces.value ? 'all' : 'largest',
      use_occluder: useOccluder.value,
    })
    let createRes = await fetch(`${base}/v1/sessions`, {
      method: 'POST',
      headers: apiHeaders({ 'Content-Type': 'application/json' }),
      body: buildSessionPayload(sidAsset),
    })
    let createData = await createRes.json().catch(() => null)
    if (createRes.status === 404 && sourceFile.value && !isStale()) {
      assetId.value = null
      sidAsset = await uploadSourceAsset()
      if (!sidAsset || isStale()) return
      createRes = await fetch(`${base}/v1/sessions`, {
        method: 'POST',
        headers: apiHeaders({ 'Content-Type': 'application/json' }),
        body: buildSessionPayload(sidAsset),
      })
      createData = await createRes.json().catch(() => null)
    }
    if (!createRes.ok) throw new Error(createData?.detail?.message || `HTTP ${createRes.status}`)
    if (isStale()) {
      fetch(`${base}/v1/sessions/${createData.session_id}`, {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${createData.session_token}` },
      }).catch(() => {})
      return
    }
    sessionId.value = createData.session_id
    sessionToken.value = createData.session_token
    sessionState.value = 'NEGOTIATING'

    pc = new RTCPeerConnection({ iceServers: capabilities.value?.ice_servers ?? [] })
    pc.ontrack = (event) => {
      if (isStale()) return
      const stream = event.streams[0] ?? new MediaStream([event.track])
      remoteStream.value = stream
      if (remoteVideoRef.value) {
        remoteVideoRef.value.srcObject = stream
        remoteVideoRef.value.play().catch(() => {})
      }
    }
    pc.onicecandidate = async (event) => {
      if (event.candidate && sessionId.value && sessionToken.value && !isStale()) {
        try {
          await fetch(`${base}/v1/sessions/${sessionId.value}/ice`, {
            method: 'POST',
            headers: { Authorization: `Bearer ${sessionToken.value}`, 'Content-Type': 'application/json' },
            body: JSON.stringify({
              candidate: event.candidate.candidate,
              sdpMid: event.candidate.sdpMid,
              sdpMLineIndex: event.candidate.sdpMLineIndex,
            }),
          })
        } catch { /* ignore transient ICE trickle errors */ }
      }
    }
    pc.onconnectionstatechange = () => {
      if (!pc || isStale()) return
      if (pc.connectionState === 'connected') {
        sessionState.value = paused.value ? 'PAUSED' : 'RUNNING'
        userNotice.value = t.value.liveActive
      } else if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
        setError(t.value.rtcInterrupted, `WebRTC: ${pc.connectionState}`)
        if (pc.connectionState === 'failed') stopSession()
      }
    }

    localStream.value.getTracks().forEach((tr) => {
      const sender = pc!.addTrack(tr, localStream.value!)
      if (tr.kind === 'video') {
        const params = sender.getParameters()
        const targetFps = quality.value.endsWith('60')
          ? 60
          : quality.value.endsWith('30')
            ? 30
            : quality.value.endsWith('24')
              ? 24
              : 15
        const targetBitrate = quality.value.startsWith('720p')
          ? (targetFps >= 60 ? 4_500_000 : 3_000_000)
          : quality.value === '480p30'
            ? 2_000_000
            : 1_200_000
        if (params.encodings && params.encodings.length > 0) {
          params.encodings[0].maxBitrate = targetBitrate
          params.encodings[0].maxFramerate = targetFps
          params.degradationPreference = 'maintain-framerate'
          sender.setParameters(params).catch(() => {})
        }
      }
    })
    const offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    if (isStale()) { await stopSession(); return }

    const offerRes = await fetchWithTimeout(`${base}/v1/sessions/${sessionId.value}/offer`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${sessionToken.value}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ sdp: offer.sdp, type: 'offer' }),
    }, 30000)
    const answer = await offerRes.json().catch(() => null)
    if (!offerRes.ok) throw new Error(answer?.detail?.message || t.value.negotiationFailed)
    if (isStale()) { await stopSession(); return }
    await pc.setRemoteDescription({ type: 'answer', sdp: answer.sdp })

    const wsUrl =
      base.replace(/^http/, 'ws') +
      `/v1/sessions/${sessionId.value}/events?token=${encodeURIComponent(sessionToken.value!)}`
    ws = new WebSocket(wsUrl)
    ws.onmessage = (ev) => {
      if (isStale()) return
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'error') setError(`${t.value.procErrorPrefix}${msg.message}`, msg.error_code)
        if (msg.type === 'state' && msg.state) {
          sessionState.value = msg.state
          if (msg.state === 'FAILED' || msg.state === 'STOPPED') {
            stopSession()
          }
        }
      } catch { /* ignore malformed ws frames */ }
    }
    pollTimer = window.setInterval(fetchMetrics, 1000)
  } catch (err: unknown) {
    if (!isStale()) {
      setError(t.value.startLiveFailed, (err as Error).message)
      await stopSession()
    }
  } finally {
    if (sEpoch === sessionEpoch) isSubmittingLive.value = false
  }
}

let lastMetricsLogAt = 0

async function fetchMetrics() {
  if (!sessionId.value || !sessionToken.value) return
  try {
    const res = await fetch(`${serverUrl.value.replace(/\/$/, '')}/v1/sessions/${sessionId.value}`, {
      headers: { Authorization: `Bearer ${sessionToken.value}` },
    })
    if (res.ok) {
      const data: SessionStatusResponse = await res.json()
      sessionStatus.value = data
      const nowMs = Date.now()
      if (data.state === 'RUNNING' && data.metrics && nowMs - lastMetricsLogAt >= 3000) {
        lastMetricsLogAt = nowMs
        const m = data.metrics
        const swapRate = m.input_fps > 0 ? Math.min(100, (m.output_fps / m.input_fps) * 100) : 0
        console.info(
          `[VW-METRICS] platform=web mode=webrtc model=${m.model_name} accel=${m.active_backend} in_fps=${m.input_fps} out_fps=${m.output_fps} swap_rate=${swapRate.toFixed(1)}% server_ms=${m.server_process_ms} det_ms=${m.detect_ms} swap_ms=${m.swap_ms} bypass=${m.bypass_frames} reason=${m.bypass_reason ?? 'none'}`
        )
      }
      if (data.state === 'FAILED' || data.state === 'STOPPED') {
        sessionState.value = data.state
        await stopSession()
      }
    } else if (res.status === 401 || res.status === 404) {
      await stopSession()
    }
  } catch { /* ignore */ }
}

async function patchConfig(body: Record<string, unknown>): Promise<boolean> {
  if (!sessionId.value || !sessionToken.value) return false
  try {
    const res = await fetch(`${serverUrl.value.replace(/\/$/, '')}/v1/sessions/${sessionId.value}/config`, {
      method: 'PATCH',
      headers: { Authorization: `Bearer ${sessionToken.value}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    const data = await res.json().catch(() => null)
    if (!res.ok) {
      setError(t.value.procErrorPrefix + (data?.detail?.message || `HTTP ${res.status}`))
      return false
    }
    if (data) {
      sessionStatus.value = data
      if (data.state) {
        sessionState.value = data.state
        paused.value = data.state === 'PAUSED'
      }
    }
    return true
  } catch (err: unknown) {
    setError(t.value.procErrorPrefix + (err as Error).message)
    return false
  }
}

async function togglePause() {
  const prev = paused.value
  paused.value = !prev
  const ok = await patchConfig({ paused: paused.value })
  if (!ok) paused.value = prev
}

async function stopSession() {
  sessionEpoch += 1
  isSubmittingLive.value = false
  if (isRecording.value) stopRecording()
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null }
  if (ws) { ws.close(); ws = null }
  if (pc) {
    pc.getSenders().forEach((s) => s.track?.stop())
    pc.getReceivers().forEach((r) => r.track?.stop())
    pc.close()
    pc = null
  }
  if (remoteStream.value) {
    remoteStream.value.getTracks().forEach((tr) => tr.stop())
    remoteStream.value = null
  }
  if (remoteVideoRef.value) {
    remoteVideoRef.value.srcObject = null
    remoteVideoRef.value.load()
  }
  stopCamera()
  const prevSid = sessionId.value
  const prevTok = sessionToken.value
  // Clear local session state synchronously BEFORE awaiting DELETE so a fast restart is never clobbered
  sessionId.value = null
  sessionToken.value = null
  sessionState.value = 'IDLE'
  paused.value = false
  sessionStatus.value = null
  clientRenderMs.value = 0
  userNotice.value = t.value.stoppedNotice
  if (prevSid && prevTok) {
    try {
      await fetch(`${serverUrl.value.replace(/\/$/, '')}/v1/sessions/${prevSid}`, {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${prevTok}` },
      })
    } catch { /* ignore */ }
  }
}

async function startFileJob() {
  clearError()
  if (!targetFile.value) return
  const epoch = modeEpoch
  const jEpoch = ++jobEpoch
  const isStale = () => jEpoch !== jobEpoch || epoch !== modeEpoch
  isSubmittingJob.value = true
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  if (jobOutputUrl.value) { URL.revokeObjectURL(jobOutputUrl.value); jobOutputUrl.value = null }
  jobOutputBlob.value = null

  try {
    const base = serverUrl.value.replace(/\/$/, '')
    const uploadTarget = async (): Promise<string> => {
      const form = new FormData()
      form.append('file', targetFile.value!)
      const tRes = await fetch(`${base}/v1/target-assets`, { method: 'POST', headers: apiHeaders(), body: form })
      const tData = await tRes.json().catch(() => null)
      if (!tRes.ok) throw new Error(tData?.detail?.message || `HTTP ${tRes.status}`)
      targetAssetId.value = tData.target_asset_id
      return tData.target_asset_id
    }
    let sidAsset = assetId.value || (await uploadSourceAsset())
    if (!sidAsset || isStale()) return
    let tidAsset = targetAssetId.value || (await uploadTarget())
    if (!tidAsset || isStale()) return

    const buildJobBody = (sid: string, tid: string) => JSON.stringify({
      client_protocol_version: PROTOCOL_VERSION,
      source_asset_id: sid,
      target_asset_id: tid,
      selected_face_index: selectedFaceIndex.value,
      consent_acknowledged: true,
      enhance_strength: enhanceStrength.value / 100,
      color_match: colorMatch.value,
      color_match_mode: colorMatchMode.value,
      mouth_mask: mouthMask.value,
      swap_opacity: swapOpacity.value / 100,
      detect_interval: detectInterval.value,
      mask_blur: maskBlur.value / 100,
      face_scale: faceScale.value / 100,
      target_face_policy: manyFaces.value ? 'all' : 'largest',
      use_occluder: useOccluder.value,
    })

    let res = await fetch(`${base}/v1/jobs`, {
      method: 'POST',
      headers: apiHeaders({ 'Content-Type': 'application/json' }),
      body: buildJobBody(sidAsset, tidAsset),
    })
    let data = await res.json().catch(() => null)
    if (res.status === 404 && !isStale()) {
      const code = data?.detail?.error_code || ''
      if (code === 'SOURCE_NOT_FOUND' || !code) {
        assetId.value = null
        sidAsset = await uploadSourceAsset()
      }
      if (code === 'TARGET_NOT_FOUND' || !code) {
        targetAssetId.value = null
        tidAsset = await uploadTarget()
      }
      if (!sidAsset || !tidAsset || isStale()) return
      res = await fetch(`${base}/v1/jobs`, {
        method: 'POST',
        headers: apiHeaders({ 'Content-Type': 'application/json' }),
        body: buildJobBody(sidAsset, tidAsset),
      })
      data = await res.json().catch(() => null)
    }
    if (!res.ok) throw new Error(data?.detail?.message || `HTTP ${res.status}`)
    if (isStale()) {
      if (data?.job_id) {
        fetch(`${base}/v1/jobs/${data.job_id}`, { method: 'DELETE', headers: apiHeaders() }).catch(() => {})
      }
      return
    }
    jobStatus.value = data
    if (jobPollTimer) clearInterval(jobPollTimer)
    jobPollTimer = window.setInterval(() => pollFileJob(epoch, jEpoch), 500)
  } catch (err: unknown) {
    if (!isStale()) setError(t.value.fileJobFailed, (err as Error).message)
  } finally {
    if (jEpoch === jobEpoch) isSubmittingJob.value = false
  }
}

let pollingJobEpoch: number | null = null

async function pollFileJob(epoch: number, jEpoch: number) {
  if (!jobStatus.value || pollingJobEpoch === jEpoch || epoch !== modeEpoch || jEpoch !== jobEpoch) return
  pollingJobEpoch = jEpoch
  const base = serverUrl.value.replace(/\/$/, '')
  try {
    const res = await fetch(`${base}/v1/jobs/${jobStatus.value.job_id}`, { headers: apiHeaders() })
    if (epoch !== modeEpoch || jEpoch !== jobEpoch) return
    if (!res.ok) {
      if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
      setError(t.value.jobFailed, `HTTP ${res.status}`)
      return
    }
    const data: JobStatusResponse = await res.json()
    if (epoch !== modeEpoch || jEpoch !== jobEpoch) return
    jobStatus.value = data
    if (data.state === 'COMPLETED' && data.output_ready) {
      if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
      const outRes = await fetch(`${base}/v1/jobs/${data.job_id}/output`, { headers: apiHeaders() })
      if (outRes.ok && epoch === modeEpoch && jEpoch === jobEpoch) {
        const blob = await outRes.blob()
        if (epoch !== modeEpoch || jEpoch !== jobEpoch) return
        if (jobOutputUrl.value) URL.revokeObjectURL(jobOutputUrl.value)
        jobOutputBlob.value = blob
        jobOutputUrl.value = URL.createObjectURL(blob)
        jobOutputTimestamp.value = formatTimestamp()
        userNotice.value = t.value.jobCompleted
      } else if (!outRes.ok && epoch === modeEpoch && jEpoch === jobEpoch) {
        setError(t.value.jobFailed, `Output download HTTP ${outRes.status}`)
      }
    } else if (data.state === 'FAILED' || data.state === 'CANCELLED') {
      if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
      if (data.error_message) setError(t.value.jobFailed, `${data.error_code}: ${data.error_message}`)
    }
  } catch { /* ignore */ } finally {
    if (pollingJobEpoch === jEpoch) pollingJobEpoch = null
  }
}

async function cancelFileJob() {
  jobEpoch += 1
  isSubmittingJob.value = false
  if (jobPollTimer) { clearInterval(jobPollTimer); jobPollTimer = null }
  if (!jobStatus.value) return
  const jid = jobStatus.value.job_id
  jobStatus.value = { ...jobStatus.value, state: 'CANCELLED' }
  try {
    await fetch(`${serverUrl.value.replace(/\/$/, '')}/v1/jobs/${jid}`, {
      method: 'DELETE',
      headers: apiHeaders(),
    })
  } catch { /* ignore */ }
}

const jobOutputTimestamp = ref('')
const recordedTimestamp = ref('')
function formatTimestamp(): string {
  const d = new Date()
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`
}

async function startRecording() {
  if (!remoteStream.value) return
  recordedChunks = []
  recordedTimestamp.value = formatTimestamp()
  if (recordedUrl.value) { URL.revokeObjectURL(recordedUrl.value); recordedUrl.value = null }
  const tracks = [...remoteStream.value.getVideoTracks()]
  if (includeMicAudio.value) {
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true })
      tracks.push(...micStream.getAudioTracks())
    } catch { /* ignore */ }
  }
  const preferredMimes = [
    'video/mp4;codecs=avc1.42E01E,mp4a.40.2',
    'video/mp4;codecs=avc1.42E01E',
    'video/mp4',
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ]
  const mimeType =
    typeof MediaRecorder.isTypeSupported === 'function'
      ? preferredMimes.find((m) => MediaRecorder.isTypeSupported(m)) || ''
      : ''
  const isMp4 = mimeType.includes('mp4')
  recordedExt.value = isMp4 ? 'mp4' : 'webm'
  try {
    const stream = new MediaStream(tracks)
    mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream)
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data) }
    mediaRecorder.onstop = () => {
      const blob = new Blob(recordedChunks, { type: mimeType || (isMp4 ? 'video/mp4' : 'video/webm') })
      recordedBlob.value = blob
      recordedUrl.value = URL.createObjectURL(blob)
      micStream?.getTracks().forEach((tr) => tr.stop())
      micStream = null
    }
    mediaRecorder.start(250)
    isRecording.value = true
  } catch (err: unknown) {
    micStream?.getTracks().forEach((tr) => tr.stop())
    micStream = null
    mediaRecorder = null
    isRecording.value = false
    setError(t.value.procErrorPrefix + (err as Error).message)
  }
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop()
  isRecording.value = false
}

async function shareBlob(blob: Blob | null, filename: string, mime: string) {
  if (!blob || !canWebShare.value) return
  try {
    await navigator.share({ title: t.value.shareTitle, files: [new File([blob], filename, { type: mime })] })
  } catch { /* ignore */ }
}

function onNetworkOffline() {
  serverReachable.value = false
  setError(t.value.serverUnreachable, locale.value === 'zh-CN' ? '检测到本机网络已断开' : 'Network offline')
  if (sessionState.value !== 'IDLE') stopSession()
}

function onNetworkOnline() {
  probeServer()
}

onMounted(() => {
  refreshDevices()
  probeServer()
  navigator.mediaDevices?.addEventListener('devicechange', refreshDevices)
  window.addEventListener('offline', onNetworkOffline)
  window.addEventListener('online', onNetworkOnline)
})

onBeforeUnmount(() => {
  if (jobPollTimer) clearInterval(jobPollTimer)
  stopSession()
  stopCamera()
  if (sourcePreviewUrl.value) URL.revokeObjectURL(sourcePreviewUrl.value)
  if (targetPreviewUrl.value) URL.revokeObjectURL(targetPreviewUrl.value)
  if (jobOutputUrl.value) URL.revokeObjectURL(jobOutputUrl.value)
  if (recordedUrl.value) URL.revokeObjectURL(recordedUrl.value)
  navigator.mediaDevices?.removeEventListener('devicechange', refreshDevices)
  window.removeEventListener('offline', onNetworkOffline)
  window.removeEventListener('online', onNetworkOnline)
})
</script>

<template>
  <div class="studio">
    <!-- Compact Top Bar -->
    <header class="topbar">
      <div class="brand">
        <img src="/favicon.png" alt="VisageWeave" class="logo" />
        <strong>{{ t.brand }}</strong>
      </div>

      <nav class="mode-pills" :aria-label="t.modeAria">
        <button v-if="hasCamera" type="button" :class="{ active: activeMode === 'live' }" @click="switchMode('live')">{{ t.modeLive }}</button>
        <button type="button" :class="{ active: activeMode === 'image' }" @click="switchMode('image')">{{ t.modeImage }}</button>
        <button type="button" :class="{ active: activeMode === 'video' }" @click="switchMode('video')">{{ t.modeVideo }}</button>
      </nav>

      <div style="display:flex;gap:6px;align-items:center;">
        <button type="button" class="settings-btn" :class="{ ok: serverReachable && modelsReady }" @click="showSettings = true">
          <span class="dot"></span>
          <span>{{ connectionBadgeText }} · {{ t.settings }}</span>
        </button>
      </div>
    </header>

    <!-- LAN Plain-HTTP Camera Guidance Strip -->
    <div v-if="showLanHttpBanner" class="error-strip" role="status" style="background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.4); color: #fde68a;">
      <span>{{ t.lanHttpCamHint }}</span>
      <div class="error-actions">
        <button type="button" class="link" @click="showLanHttpBanner = false">{{ t.close }}</button>
      </div>
    </div>

    <!-- Recoverable Error Strip -->
    <div v-if="errorSummary" class="error-strip" role="alert">
      <span>{{ errorSummary }}</span>
      <div class="error-actions">
        <button v-if="errorDetail" type="button" class="link" @click="showDiagnostics = !showDiagnostics">
          {{ showDiagnostics ? t.collapse : t.diag }}
        </button>
        <button type="button" class="link" @click="clearError">{{ t.close }}</button>
      </div>
      <pre v-if="showDiagnostics && errorDetail" class="diag">{{ errorDetail }}</pre>
    </div>

    <!-- Hero Media Canvas (80%+ of viewport) -->
    <main class="canvas-area">
      <template v-if="activeMode === 'live'">
        <div class="pip-stage">
          <div
            class="canvas-card"
            :class="bigView === 'local' ? 'is-hero' : 'is-pip'"
            @click="bigView === 'remote' && (bigView = 'local')"
          >
            <span class="badge">{{ cameraState === 'active' ? t.camReady : t.origFeed }}</span>
            <video v-show="cameraState === 'active'" ref="localVideoRef" autoplay playsinline muted></video>
            <div v-if="cameraState !== 'active'" class="empty-msg">
              <p v-if="bigView === 'local'">{{ cameraState === 'denied' ? t.camDenied : t.camOff }}</p>
              <button type="button" class="btn" @click.stop="startCamera">{{ t.openCam }}</button>
            </div>
          </div>

          <div
            class="canvas-card"
            :class="bigView === 'remote' ? 'is-hero' : 'is-pip'"
            @click="bigView === 'local' && (bigView = 'remote')"
          >
            <span class="badge" :class="{ live: sessionState === 'RUNNING' && sessionStatus?.metrics?.bypass_reason !== 'no_target_face' }">
              {{
                sessionState === 'PAUSED'
                  ? t.pause
                  : sessionState === 'RUNNING'
                    ? sessionStatus?.metrics?.bypass_reason === 'no_target_face'
                      ? (locale === 'zh-CN' ? '未检测到人脸' : 'No face detected')
                      : t.liveRunning
                    : t.swappedFeed
              }}
            </span>
            <video v-show="remoteStream" ref="remoteVideoRef" autoplay playsinline muted></video>
            <div v-if="!remoteStream && bigView === 'remote'" class="empty-msg">
              <p>{{ sessionState === 'NEGOTIATING' ? t.negotiating : t.liveEmptyHint }}</p>
            </div>
          </div>
        </div>
      </template>

      <template v-else>
        <div class="split-canvas">
          <div class="canvas-card file-card">
            <div class="card-head">
              <span class="card-title">{{ activeMode === 'image' ? t.targetImage : t.targetVideo }}</span>
              <button
                v-if="activeMode === 'image'"
                type="button"
                class="fit-toggle-pill"
                @click="toggleMediaFitMode"
              >
                {{
                  mediaFitMode === 'fit'
                    ? (locale === 'zh-CN' ? '适应 · 切铺满' : 'Fit · Fill')
                    : (locale === 'zh-CN' ? '铺满 · 切适应' : 'Fill · Fit')
                }}
              </button>
            </div>
            <div class="card-media">
              <template v-if="targetPreviewUrl && activeMode === 'image'">
                <img v-if="mediaFitMode === 'fit'" class="ambient-bg" :src="targetPreviewUrl" alt="" aria-hidden="true" />
                <img class="stage-fg" :class="{ 'is-fill': mediaFitMode === 'fill' }" :src="targetPreviewUrl" :alt="t.targetImage" />
              </template>
              <video v-else-if="targetPreviewUrl && activeMode === 'video'" :src="targetPreviewUrl" controls playsinline preload="auto"></video>
              <div v-else class="empty-msg">
                <p>{{ activeMode === 'image' ? t.targetImageEmptyHint : t.targetVideoEmptyHint }}</p>
              </div>
            </div>
          </div>

          <div class="canvas-card file-card">
            <div class="card-head">
              <span class="card-title">{{ t.outputTitle }}</span>
              <span v-if="jobStatus" class="status-pill" :class="{ live: jobStatus.state === 'COMPLETED' }">
                {{ `${localizedJobState(jobStatus.state)} ${Math.round(jobStatus.progress * 100)}%` }}
              </span>
            </div>
            <div class="card-media">
              <template v-if="jobOutputUrl && jobStatus?.media_type === 'image'">
                <img v-if="mediaFitMode === 'fit'" class="ambient-bg" :src="jobOutputUrl" alt="" aria-hidden="true" />
                <img class="stage-fg" :class="{ 'is-fill': mediaFitMode === 'fill' }" :src="jobOutputUrl" :alt="t.outputTitle" />
              </template>
              <video v-else-if="jobOutputUrl && jobStatus?.media_type === 'video'" :src="jobOutputUrl" controls playsinline preload="auto"></video>
              <div v-else class="empty-msg">
                <p>{{ jobStatus ? `${t.processing} ${Math.round(jobStatus.progress * 100)}%` : t.outputEmptyHint }}</p>
              </div>
            </div>
          </div>
        </div>
      </template>
    </main>

    <!-- Clean Bottom Floating Studio Dock: 1. Original + 2. Face → Generate -->
    <footer class="dock">
      <div class="dock-pipeline">
        <!-- Step 1: Original image / video / live camera (aligned under left canvas) -->
        <div v-if="activeMode === 'image'" class="slot-card">
          <label class="slot-thumb-btn" for="target-file" :title="t.stepImageTitle">
            <img v-if="targetPreviewUrl" :src="targetPreviewUrl" :alt="t.stepImageTitle" />
            <span v-else class="avatar-empty">+</span>
          </label>
          <div class="slot-meta">
            <span class="slot-title">{{ t.stepImageTitle }}</span>
            <div class="slot-actions">
              <label class="slot-link" for="target-file">
                {{ t.uploadBtn }}
                <input id="target-file" name="targetFile" type="file" accept="image/jpeg,image/png,image/webp" hidden @change="onTargetFileSelected" />
              </label>
              <span class="slot-dot">·</span>
              <button type="button" class="slot-link" @click="openPresetGallery('target')">{{ t.presetMiniBtn }}</button>
            </div>
          </div>
        </div>

        <div v-else-if="activeMode === 'video'" class="slot-card">
          <label class="slot-thumb-btn" for="target-file" :title="t.stepVideoTitle">
            <span class="avatar-empty">{{ targetFile ? '▶' : '+' }}</span>
          </label>
          <div class="slot-meta">
            <span class="slot-title">{{ t.stepVideoTitle }}</span>
            <div class="slot-actions">
              <label class="slot-link" for="target-file">
                {{ targetFileName ? targetFileName.slice(0, 12) : t.uploadBtn }}
                <input id="target-file" name="targetFile" type="file" accept="video/*" hidden @change="onTargetFileSelected" />
              </label>
            </div>
          </div>
        </div>

        <div v-else class="slot-card">
          <button type="button" class="slot-thumb-btn" @click="cameraState !== 'active' && startCamera()">
            <span class="avatar-empty" :class="{ camOk: cameraState === 'active' }">◉</span>
          </button>
          <div class="slot-meta">
            <span class="slot-title">{{ t.stepCamTitle }}</span>
            <div class="slot-actions">
              <button type="button" class="slot-link" @click="startCamera">
                {{ cameraState === 'active' ? t.camReady : t.openCam }}
              </button>
            </div>
          </div>
        </div>

        <span class="flow-arrow" aria-hidden="true">+</span>

        <!-- Step 2: Face to apply -->
        <div class="slot-card">
          <label class="slot-thumb-btn" for="source-file" :title="t.stepFaceTitle" style="position: relative;">
            <img v-if="sourcePreviewUrl" :src="sourcePreviewUrl" :alt="t.stepFaceTitle" />
            <span v-else class="avatar-empty">+</span>
            <span v-if="sourceFiles.length > 1" class="thumb-count-badge">{{ sourceFiles.length }}x</span>
          </label>
          <div class="slot-meta">
            <span class="slot-title">
              {{ t.stepFaceTitle }}{{ sourceFiles.length > 1 ? ` (${sourceFiles.length}x)` : '' }}
            </span>
            <div class="slot-actions">
              <label class="slot-link" for="source-file">
                {{ t.uploadBtn }}
                <input id="source-file" name="sourceFile" type="file" multiple accept="image/*" hidden @change="onSourceFileSelected" />
              </label>
              <span class="slot-dot">·</span>
              <button type="button" class="slot-link" @click="openPresetGallery('source')">{{ t.presetMiniBtn }}</button>
            </div>
          </div>
        </div>

        <span class="flow-arrow" aria-hidden="true">→</span>
      </div>

      <!-- Frequent Creative Toggles -->
      <div class="dock-toggles">
        <label class="toggle-pill"><input type="checkbox" v-model="mouthMask" @change="saveSettings(); patchConfig({ mouth_mask: mouthMask })" /> {{ t.mouthMask }}</label>
        <label class="toggle-pill"><input type="checkbox" v-model="manyFaces" @change="saveSettings(); patchConfig({ target_face_policy: manyFaces ? 'all' : 'largest' })" /> {{ t.manyFaces }}</label>
      </div>

      <!-- Primary Execution -->
      <div class="dock-group">
        <button
          type="button"
          class="btn primary"
          :class="{ danger: sessionState !== 'IDLE' || (jobStatus && ['QUEUED', 'PROCESSING'].includes(jobStatus.state)) }"
          @click="handlePrimaryAction"
        >
          <template v-if="activeMode === 'live'">
            {{ isSubmittingLive ? t.connecting : sessionState !== 'IDLE' ? t.stop : t.startLive }}
          </template>
          <template v-else>
            {{ isSubmittingJob ? t.uploading : jobStatus && ['QUEUED', 'PROCESSING'].includes(jobStatus.state) ? t.cancel : t.startJob }}
          </template>
        </button>

        <button v-if="activeMode === 'live' && sessionState !== 'IDLE'" type="button" class="btn" @click="togglePause">
          {{ paused ? t.resume : t.pause }}
        </button>

        <button v-if="activeMode === 'live'" type="button" class="btn" @click="bigView = bigView === 'remote' ? 'local' : 'remote'">
          {{ bigView === 'remote' ? t.origFeed : t.swappedFeed }}
        </button>
      </div>

      <!-- Secondary Tools & Export (Primary Actions Only — Tuning moved into Settings) -->
      <div class="dock-group">
        <button v-if="activeMode === 'live' && sessionState !== 'IDLE'" type="button" class="btn" @click="isRecording ? stopRecording() : startRecording()">
          {{ isRecording ? t.stopRecord : t.record }}
        </button>

        <a v-if="activeMode !== 'live' && jobOutputUrl" class="btn" :href="jobOutputUrl" :download="jobStatus?.media_type === 'image' ? `visageweave_${jobOutputTimestamp || formatTimestamp()}.png` : `visageweave_${jobOutputTimestamp || formatTimestamp()}.mp4`">{{ t.save }}</a>
        <a v-if="activeMode === 'live' && recordedUrl" class="btn" :href="recordedUrl" :download="`visageweave_live_${recordedTimestamp || formatTimestamp()}.${recordedExt}`">{{ t.downloadVideo }}</a>
        <button
          v-if="((activeMode !== 'live' && jobOutputBlob) || (activeMode === 'live' && recordedBlob)) && canWebShare"
          type="button"
          class="btn"
          @click="
            activeMode !== 'live' && jobOutputBlob
              ? shareBlob(
                  jobOutputBlob,
                  jobStatus?.media_type === 'image'
                    ? `visageweave_${jobOutputTimestamp || formatTimestamp()}.png`
                    : `visageweave_${jobOutputTimestamp || formatTimestamp()}.mp4`,
                  jobStatus?.media_type === 'image' ? 'image/png' : 'video/mp4'
                )
              : shareBlob(
                  recordedBlob,
                  `visageweave_live_${recordedTimestamp || formatTimestamp()}.${recordedExt}`,
                  recordedExt === 'mp4' ? 'video/mp4' : 'video/webm'
                )
          "
        >
          {{ t.share }}
        </button>
      </div>
    </footer>

    <!-- Preset Gallery Modal -->
    <div v-if="showPresets" class="modal-backdrop" @click.self="showPresets = false">
      <section class="modal" :aria-label="t.presetsTitle">
        <div class="modal-head">
          <h2>{{ t.presetsTitle }}</h2>
          <button type="button" class="link" @click="showPresets = false">{{ t.done }}</button>
        </div>
        <div class="modal-body">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <div class="mode-pills" role="tablist">
              <button
                v-if="activeMode === 'image'"
                type="button"
                :class="{ active: presetPickRole === 'target' }"
                @click="presetPickRole = 'target'"
              >
                {{ t.stepImageTitle }}
              </button>
              <button
                type="button"
                :class="{ active: presetPickRole === 'source' }"
                @click="presetPickRole = 'source'"
              >
                {{ t.stepFaceTitle }}
              </button>
            </div>
            <span class="muted" style="font-size:0.75rem;">
              {{ locale === 'zh-CN' ? '共 ' + presetSources.length + ' 张人像互通共用' : presetSources.length + ' shared portraits' }}
            </span>
          </div>
          <div class="preset-grid">
            <button
              v-for="item in presetSources"
              :key="item.name"
              type="button"
              style="position:relative;padding:2px;border-radius:8px;border:2px solid #334155;background:#0b1120;cursor:pointer;overflow:hidden;"
              :style="{ borderColor: (presetPickRole === 'target' ? targetFile?.name : sourceFile?.name) === item.name ? '#3b82f6' : '#334155' }"
              @click="presetPickRole === 'target' && activeMode === 'image' ? selectPresetTarget(item) : selectPresetSource(item); showPresets = false"
            >
              <img :src="item.thumb || `${serverUrl.replace(/\/$/, '')}${item.url}`" :alt="item.name" style="width:100%;aspect-ratio:1/1;object-fit:cover;display:block;border-radius:6px;" />
              <span style="position:absolute;left:4px;bottom:4px;background:rgba(15,23,42,0.82);color:#e2e8f0;font-size:10px;padding:1px 5px;border-radius:4px;">{{ item.name.replace(/\.\w+$/, '') }}</span>
            </button>
          </div>
        </div>
      </section>
    </div>

    <!-- Integrated Right-Side Settings Drawer -->
    <div v-if="showSettings" class="modal-backdrop drawer-backdrop" @click.self="closeSettingsModal">
      <section class="modal settings-drawer" :aria-label="t.settings">
        <div class="modal-head">
          <h2>{{ t.settingsTitle }}</h2>
          <button type="button" class="link" @click="closeSettingsModal">{{ t.done }}</button>
        </div>
        <form class="modal-body" @submit.prevent="probeServer">
          <input type="text" name="username" value="visageweave-api" autocomplete="username" hidden aria-hidden="true" />
          <label for="server-url">{{ t.serverUrl }}
            <input id="server-url" name="serverUrl" v-model="serverUrl" type="url" />
          </label>
          <label for="api-token">{{ t.apiToken }}
            <input id="api-token" name="apiToken" v-model="apiToken" type="password" autocomplete="current-password" />
          </label>
          <label v-if="hasCamera" for="camera-device">{{ t.cameraDevice }}
            <select id="camera-device" name="cameraDevice" v-model="selectedDeviceId" @change="startCamera">
              <option value="">{{ t.defaultCam }}</option>
              <option v-for="d in devices" :key="d.deviceId" :value="d.deviceId">{{ d.label || `Cam ${d.deviceId.slice(0, 6)}` }}</option>
            </select>
          </label>
          <label for="app-locale">{{ locale === 'zh-CN' ? '界面语言' : 'Language' }}
            <select id="app-locale" name="appLocale" :value="locale" @change="onLocaleChange">
              <option value="zh-CN">简体中文</option>
              <option value="en">English</option>
            </select>
          </label>
          <label v-if="hasCamera" for="quality-preset">{{ t.qualityPreset }}
            <select id="quality-preset" name="qualityPreset" v-model="quality" @change="onQualityChange">
              <option value="360p15">{{ t.q360 }}</option>
              <option value="480p15">{{ t.q480 }}</option>
              <option value="480p30">480p · 30 FPS</option>
              <option value="720p24">{{ t.q720 }}</option>
              <option value="720p30">720p · 30 FPS</option>
              <option value="720p60">720p · 60 FPS</option>
            </select>
          </label>
          <label v-if="hasCamera" class="chk" for="mic-rec"><input id="mic-rec" name="micRec" v-model="includeMicAudio" type="checkbox" /> {{ t.micRec }}</label>
          <label class="chk" for="rights-ack"><input id="rights-ack" name="rightsAck" v-model="sourceRightsAck" type="checkbox" @change="saveSettings" /> {{ t.rightsAck }}</label>
          <label class="chk" for="consent-ack"><input id="consent-ack" name="consentAck" v-model="consentAck" type="checkbox" @change="saveSettings" /> {{ t.consentAck }}</label>

          <div v-if="sourceFaces.length > 1" style="border-top:1px solid rgba(148,163,184,0.18);padding-top:10px;margin-top:4px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            <span>{{ t.sourceFacePick }}:</span>
            <button
              v-for="f in sourceFaces"
              :key="f.index"
              type="button"
              class="btn"
              :class="{ primary: selectedFaceIndex === f.index }"
              style="min-height:30px;padding:4px 10px;"
              @click="selectedFaceIndex = f.index; patchConfig({ selected_face_index: f.index })"
            >
              #{{ f.index + 1 }}
            </button>
          </div>

          <div class="modal-actions">
            <button v-if="hasCamera" type="button" class="btn" @click="switchFacingMode">{{ t.flipCam }}</button>
            <button type="submit" class="btn primary">{{ t.saveAndTest }}</button>
          </div>
          <p class="muted">{{ userNotice }}</p>
        </form>
      </section>
    </div>

    <!-- One-time Consent Modal -->
    <div v-if="showConsentPrompt" class="modal-backdrop">
      <section class="modal" role="dialog" :aria-label="t.consentTitle">
        <h2>{{ t.consentTitle }}</h2>
        <p class="muted">{{ t.consentBody }} ({{ serverUrl }})</p>
        <div class="modal-actions">
          <button type="button" class="btn" @click="showConsentPrompt = false">{{ t.cancel }}</button>
          <button type="button" class="btn primary" @click="confirmConsentAndRun">{{ t.agreeStart }}</button>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.studio {
  height: 100vh;
  height: 100dvh;
  display: flex;
  flex-direction: column;
  background: #0b1120;
  color: #e2e8f0;
  font-family: system-ui, -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif;
  overflow: hidden;
}
.topbar {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  padding: 10px 16px; background: #131c31; border-bottom: 1px solid #1e293b; flex-shrink: 0;
}
.brand { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.logo { width: 28px; height: 28px; object-fit: contain; display: block; }
.mode-pills { display: inline-flex; background: #0b1120; padding: 3px; border-radius: 9px; gap: 3px; }
.mode-pills button { border: none; background: transparent; color: #94a3b8; padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 0.86rem; white-space: nowrap; }
.mode-pills button.active { background: #2563eb; color: #fff; font-weight: 600; }
.settings-btn { display: inline-flex; align-items: center; gap: 6px; background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 999px; padding: 6px 12px; cursor: pointer; font-size: 0.8rem; white-space: nowrap; }
.settings-btn .dot { width: 7px; height: 7px; border-radius: 50%; background: #ef4444; }
.settings-btn.ok .dot { background: #22c55e; }

.error-strip { background: #451a1a; padding: 8px 16px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.84rem; }
.error-actions { display: flex; gap: 10px; }
.diag { width: 100%; margin: 4px 0 0; padding: 6px; background: #1c1917; border-radius: 6px; font-size: 0.75rem; }

.canvas-area {
  flex: 1; min-height: 0; padding: 12px 16px;
  display: flex; flex-direction: column; gap: 8px;
  width: 100%; max-width: 1680px; margin: 0 auto; box-sizing: border-box;
}
.pip-stage { position: relative; flex: 1; min-height: 0; border-radius: 12px; overflow: hidden; background: #070b14; }
.pip-stage .is-hero { position: absolute; inset: 0; z-index: 1; border-radius: 12px; }
.pip-stage .is-pip {
  position: absolute; top: 12px; right: 12px; z-index: 5;
  width: clamp(120px, 16vw, 200px); aspect-ratio: 3 / 4; min-height: 0;
  border: 2px solid #3b82f6; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
  cursor: pointer; transition: transform 0.16s ease, border-color 0.16s ease;
}
.pip-stage .is-pip:hover { transform: scale(1.03); border-color: #60a5fa; }
.pip-stage video { object-fit: cover; }
.pip-stage .is-pip .badge { font-size: 0.68rem; padding: 2px 7px; top: 6px; left: 6px; }
.split-canvas { flex: 1; min-height: 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.canvas-card { position: relative; background: #070b14; border: 1px solid #1e293b; border-radius: 12px; overflow: hidden; display: flex; align-items: center; justify-content: center; min-height: 0; }
.canvas-card.file-card { flex-direction: column; align-items: stretch; justify-content: flex-start; }
.card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 8px 12px; background: #0f172a; border-bottom: 1px solid #1e293b; flex-shrink: 0; }
.card-title { font-size: 0.78rem; font-weight: 600; color: #cbd5e1; }
.fit-toggle-pill {
  background: rgba(30, 41, 59, 0.9); color: #cbd5e1; border: 1px solid #334155;
  border-radius: 999px; padding: 2px 9px; font-size: 0.7rem; font-weight: 600; cursor: pointer;
}
.fit-toggle-pill:hover { border-color: #60a5fa; color: #f8fafc; }
.status-pill { background: #1e293b; color: #cbd5e1; padding: 2px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; }
.status-pill.live { background: #14532d; color: #86efac; }
.card-media { position: relative; flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; overflow: hidden; }
.canvas-card video, .canvas-card img { width: 100%; height: 100%; object-fit: contain; }
.card-media .ambient-bg {
  position: absolute; inset: -18px; width: calc(100% + 36px); height: calc(100% + 36px);
  object-fit: cover; filter: blur(28px) saturate(1.15); opacity: 0.42; pointer-events: none; z-index: 0;
}
.card-media .stage-fg { position: relative; z-index: 1; width: 100%; height: 100%; object-fit: contain; }
.card-media .stage-fg.is-fill { object-fit: cover; }
.badge { position: absolute; top: 10px; left: 10px; z-index: 2; background: rgba(15, 23, 42, 0.8); padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; color: #cbd5e1; }
.badge.live { background: #14532d; color: #86efac; }
.empty-msg { text-align: center; color: #94a3b8; padding: 16px; font-size: 0.86rem; display: flex; flex-direction: column; gap: 10px; align-items: center; }
.preset-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }

.dock {
  flex-shrink: 0; display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 10px;
  padding: 10px 16px max(12px, env(safe-area-inset-bottom)); background: #131c31; border-top: 1px solid #1e293b;
}
.dock-pipeline { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: center; }
.dock-group { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: center; }
.dock-sep { width: 1px; height: 28px; background: #1e293b; margin: 0 2px; }
.flow-arrow { color: #60a5fa; font-weight: 700; font-size: 1rem; user-select: none; }
.slot-card {
  display: inline-flex; align-items: center; gap: 9px;
  background: #0f172a; border: 1px solid #334155; border-radius: 12px;
  padding: 4px 11px 4px 5px;
}
.slot-thumb-btn {
  width: 36px; height: 36px; border-radius: 9px; overflow: hidden; padding: 0; border: 1px solid #334155;
  background: #0b1120; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.slot-thumb-btn img { width: 100%; height: 100%; object-fit: cover; display: block; }
.slot-meta { display: flex; flex-direction: column; gap: 1px; line-height: 1.2; min-width: 0; }
.slot-title { font-size: 0.72rem; color: #94a3b8; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.slot-actions { display: inline-flex; align-items: center; gap: 5px; }
.slot-link {
  background: transparent; border: none; padding: 0; color: #e2e8f0;
  font-size: 0.8rem; font-weight: 500; cursor: pointer; white-space: nowrap;
}
.slot-link:hover { color: #60a5fa; text-decoration: underline; }
.slot-dot { color: #475569; font-size: 0.75rem; user-select: none; }
.avatar-empty { width: 100%; height: 100%; color: #94a3b8; font-size: 1rem; display: inline-flex; align-items: center; justify-content: center; }
.avatar-empty.camOk { color: #22c55e; }
.btn { display: inline-flex; align-items: center; justify-content: center; text-decoration: none; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 999px; padding: 8px 18px; font-size: 0.88rem; cursor: pointer; white-space: nowrap; min-height: 40px; }
.btn.primary { background: #2563eb; border-color: #2563eb; font-weight: 600; min-width: 112px; }
.btn.danger { background: #991b1b; border-color: #b91c1c; }
.link { background: transparent; border: none; color: #93c5fd; cursor: pointer; }

/* Medium screens (tablets / narrow desktop windows: 641px - 1024px) */
@media (max-width: 1024px) {
  .topbar { padding: 8px 12px; gap: 8px; }
  .canvas-area { padding: 10px 12px; }
  .pip-stage .is-pip { width: clamp(104px, 20vw, 156px); top: 10px; right: 10px; }
  .split-canvas { gap: 10px; }
  .dock { padding: 8px 12px max(10px, env(safe-area-inset-bottom)); gap: 8px; }
  .btn { padding: 7px 14px; font-size: 0.84rem; min-height: 38px; }
}

/* Small screens (mobile phones: <= 640px) */
@media (max-width: 640px) {
  .topbar { padding: 8px 10px; gap: 6px; }
  .brand strong { display: none; }
  .logo { width: 24px; height: 24px; }
  .mode-pills button { padding: 5px 10px; font-size: 0.8rem; }
  .settings-btn { padding: 5px 9px; font-size: 0.74rem; gap: 5px; }
  .error-strip { padding: 6px 10px; font-size: 0.76rem; }
  .canvas-area { padding: 8px 10px; gap: 6px; }
  .pip-stage { border-radius: 10px; }
  .pip-stage .is-pip { width: clamp(82px, 26vw, 114px); top: 8px; right: 8px; border-width: 1.5px; }
  .split-canvas { grid-template-columns: 1fr; grid-template-rows: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .card-head { padding: 6px 10px; }
  .empty-msg { padding: 10px; font-size: 0.78rem; gap: 6px; }
  .dock { flex-direction: column; align-items: stretch; padding: 8px 10px max(10px, env(safe-area-inset-bottom)); gap: 8px; }
  .dock-pipeline { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; width: 100%; }
  .flow-arrow { display: none; }
  .slot-card { width: 100%; box-sizing: border-box; padding: 4px 8px 4px 4px; gap: 7px; }
  .slot-thumb-btn { width: 32px; height: 32px; border-radius: 8px; }
  .slot-title { font-size: 0.68rem; }
  .slot-link { font-size: 0.75rem; }
  .dock-group { width: 100%; gap: 6px; }
  .dock-group .btn { flex: 1 1 auto; padding: 7px 10px; font-size: 0.82rem; min-height: 38px; min-width: 0; }
  .dock-group .btn.primary { flex: 2 1 120px; }
  .modal-backdrop { padding: 10px; }
  .modal { padding: 12px; max-height: 88dvh; border-radius: 12px; }
}

@media (max-width: 480px) {
  .preset-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
}

/* Extra-small phones / foldable cover screens (<= 390px) */
@media (max-width: 390px) {
  .topbar { padding: 6px 8px; gap: 4px; }
  .mode-pills button { padding: 4px 7px; font-size: 0.74rem; }
  .settings-btn { padding: 4px 7px; font-size: 0.7rem; max-width: 112px; overflow: hidden; text-overflow: ellipsis; }
  .dock-pipeline { grid-template-columns: 1fr; }
}

/* Short landscape phones (height <= 500px in landscape) */
@media (max-height: 500px) and (orientation: landscape) {
  .topbar { padding: 4px 10px; }
  .canvas-area { padding: 6px 10px; }
  .dock { flex-direction: row; flex-wrap: nowrap; overflow-x: auto; padding: 6px 10px; gap: 8px; }
  .dock-pipeline { display: inline-flex; width: auto; flex-shrink: 0; }
  .dock-group { width: auto; flex-shrink: 0; }
}

/* Large / ultrawide screens (>= 1440px) */
@media (min-width: 1440px) {
  .topbar { padding: 12px 24px; }
  .canvas-area { padding: 16px 24px; }
  .dock { padding: 12px 24px max(14px, env(safe-area-inset-bottom)); gap: 14px; }
}

.modal-backdrop { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.75); display: flex; align-items: center; justify-content: center; z-index: 30; padding: 16px; }
.modal-backdrop.drawer-backdrop { justify-content: flex-end; align-items: stretch; padding: 0; background: rgba(2, 6, 23, 0.55); }
.modal { width: 100%; max-width: 460px; max-height: 85dvh; overflow-y: auto; background: #131c31; border: 1px solid #334155; border-radius: 14px; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
.modal.settings-drawer { max-width: min(390px, 92vw); height: 100%; max-height: 100dvh; border-radius: 14px 0 0 14px; border-right: none; padding: 18px 16px; box-sizing: border-box; }
.dock-toggles { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.toggle-pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border-radius: 999px; background: rgba(30, 41, 59, 0.72); border: 1px solid #334155; color: #cbd5e1; font-size: 0.78rem; cursor: pointer; user-select: none; }
.toggle-pill input { accent-color: #3b82f6; margin: 0; }
.modal-head { display: flex; justify-content: space-between; align-items: center; }
.modal-head h2, .modal h2 { margin: 0; font-size: 1.02rem; }
.modal-body { display: flex; flex-direction: column; gap: 10px; }
.modal-body label:not(.chk) { display: flex; flex-direction: column; gap: 4px; font-size: 0.8rem; color: #cbd5e1; }
.modal-body input[type='url'], .modal-body input[type='password'], .modal-body select {
  background: #0b1120; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; font-size: 0.88rem;
}
.chk { display: flex; gap: 8px; align-items: center; font-size: 0.82rem; color: #cbd5e1; }
.modal-actions { display: flex; gap: 10px; justify-content: flex-end; margin-top: 6px; }
.muted { margin: 0; font-size: 0.8rem; color: #94a3b8; }
.thumb-count-badge {
  position: absolute;
  right: -4px;
  bottom: -4px;
  background: #2563eb;
  color: #fff;
  font-size: 0.62rem;
  font-weight: 700;
  line-height: 1;
  padding: 2px 4px;
  border-radius: 6px;
  border: 1.5px solid #0f172a;
}
</style>
