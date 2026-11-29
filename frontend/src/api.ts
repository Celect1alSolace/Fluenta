export const LANGUAGES = { en: 'English', ru: 'Russian', uz: 'Uzbek' } as const
export const INPUT_LANGUAGES = { default: 'Server default', en: 'English', ru: 'Russian', auto: 'Auto-detect' } as const
export const VOICES = {
  keynote_male: 'Keynote Male',
  warm_female: 'Warm Female',
  british_studio: 'British Studio',
  local_auto: 'Local Auto',
} as const
export const FAST_VOICES = {
  keynote_male: VOICES.keynote_male,
  warm_female: VOICES.warm_female,
  british_studio: VOICES.british_studio,
  clear_narrator: 'Clear Narrator',
} as const
export type FastVoice = keyof typeof FAST_VOICES
export const TONES = { natural: 'Natural', keynote: 'Keynote', simple: 'Simple' } as const
export const ENGINES = { omnivoice: 'OmniVoice Offline', edge: 'Edge-TTS (Online — slower)' } as const
export const PROFILES = { braces: 'Braces', fast_mumbled: 'Fast / Mumbled', heavy_accent: 'Heavy Accent', custom: 'Custom' } as const

export type Language = keyof typeof LANGUAGES
export type CaptureMode = 'hold' | 'toggle' | 'vad'
export type DeliveryMode = 'simultaneous' | 'turn'
export const PLAYBACK_SPEEDS = { '1': '1.0×', '1.15': '1.15×', '1.25': '1.25×' } as const
export type PlaybackSpeed = keyof typeof PLAYBACK_SPEEDS
export type Confidence = 'high' | 'medium' | 'low'
export type Timings = { ai: number; tts: number; total: number }
export type FastTimings = { asr: number; tts: number; total: number }

export type Settings = {
  language: Language
  sourceLanguage: keyof typeof INPUT_LANGUAGES
  voiceAssist: boolean
  voice: keyof typeof VOICES
  tone: keyof typeof TONES
  engine: keyof typeof ENGINES
  profile: keyof typeof PROFILES
  notes: string
  keywords: string
  capture: CaptureMode
  delivery: DeliveryMode
  playbackSpeed: PlaybackSpeed
  sensitivity: number
}

export const DEFAULT_SETTINGS: Settings = {
  voiceAssist: false,
  language: 'en',
  sourceLanguage: 'default',
  voice: 'keynote_male',
  tone: 'natural',
  engine: 'omnivoice',
  profile: 'braces',
  notes: '',
  keywords: '',
  capture: 'hold',
  delivery: 'simultaneous',
  playbackSpeed: '1.15',
  sensitivity: 60,
}

export type Phrase = {
  raw_transcript: string
  clarified_text: string | null
  translated_text: string | null
  summary_bullet: string | null
  confidence: Confidence
  echo_filtered?: boolean
  detected_language: string
  audio_base64: string | null
  audio_mime: 'audio/mpeg' | null
  latency_ms: Timings
}
export type FastPhrase = Omit<Phrase, 'latency_ms'> & { latency_ms: FastTimings }
export type FastSummary = { type: 'fast_summary'; request_id: string; bullet: string | null; bullets: string[] }

export type Repair = { raw: string; clarified: string }
export type StageSnapshot = {
  latest_sentence: string | null
  bullets: string[]
  speaking: boolean
  repair: Repair | null
  opacity: number
  compact: boolean
  hud_visible: boolean
}
export const EMPTY_STAGE: StageSnapshot = {
  latest_sentence: null,
  bullets: [],
  speaking: false,
  repair: null,
  opacity: 0.85,
  compact: false,
  hud_visible: true,
}

export type Health = {
  status: 'warming' | 'ok' | 'degraded'
  active_provider: 'local'
  edge_tts_version: string
  models_loaded: Record<'whisper' | 'qwen' | 'omnivoice', {
    status: 'pending' | 'loading' | 'ready' | 'error'
    checkpoint: string | null
  }>
    & { kokoro?: { status: 'pending' | 'loading' | 'ready' | 'fallback' | 'error'; engine: string | null } }
}
export type DemoPreset = { id: string; title: string; target_language: Language; voice_assist: boolean }

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  if (!response.ok) {
    const problem: unknown = await response.json().catch(() => null)
    if (problem && typeof problem === 'object' && 'detail' in problem && typeof problem.detail === 'string') {
      throw new Error(problem.detail)
    }
    throw new Error(response.status === 500 || response.status === 502 || response.status === 504
      ? 'The local backend is unavailable.'
      : 'ClearStage could not complete the request.')
  }
  return response.json() as Promise<T>
}

export const getHealth = (signal: AbortSignal) => request<Health>('/api/health', { signal, cache: 'no-store' })
export const warmFastVoice = (signal: AbortSignal) =>
  request<{ accepted: boolean }>('/api/fast-warmup', { method: 'POST', signal })
export const getPresets = (signal: AbortSignal) => request<DemoPreset[]>('/api/demo-presets', { signal })
export const playPreset = (id: string, signal: AbortSignal) =>
  request<Phrase>('/api/demo-presets/play/' + encodeURIComponent(id), { method: 'POST', signal })

function audioFilename(audio: Blob) {
  if (audio.type === 'audio/wav') return 'phrase.wav'
  return audio.type.startsWith('audio/mp4') ? 'phrase.mp4' : 'phrase.webm'
}

export function processAudio(audio: Blob, settings: Settings, bullets: string[], signal: AbortSignal, recentSpokenTexts: string[] = []) {
  const form = new FormData()
  form.set('audio', audio, audioFilename(audio))
  form.set('voice_assist', String(settings.voiceAssist))
  form.set('target_language', settings.language)
  if (settings.sourceLanguage !== 'default') form.set('source_language', settings.sourceLanguage)
  form.set('voice_preset', settings.voice)
  form.set('tone', settings.tone)
  form.set('tts_engine', settings.engine)
  form.set('slide_context', settings.keywords)
  form.set('speaker_profile', JSON.stringify({ preset: settings.profile, notes: settings.notes }))
  form.set('recent_bullets', JSON.stringify(bullets.slice(-5)))
  if (recentSpokenTexts.length) form.set('recent_spoken_texts', JSON.stringify(recentSpokenTexts))
  return request<Phrase>('/api/process-audio', { method: 'POST', body: form, signal })
}

export function fastRevoice(
  audio: Blob, settings: Settings, voice: FastVoice, bullets: string[], id: string, signal: AbortSignal, recentSpokenTexts: string[] = [],
) {
  const form = new FormData()
  form.set('audio', audio, audioFilename(audio))
  form.set('voice_assist', String(settings.voiceAssist))
  form.set('voice_preset', voice)
  form.set('slide_context', settings.keywords)
  form.set('recent_bullets', JSON.stringify(bullets.slice(-5)))
  if (recentSpokenTexts.length) form.set('recent_spoken_texts', JSON.stringify(recentSpokenTexts))
  return request<FastPhrase>('/api/fast-revoice', {
    method: 'POST', headers: { 'X-ClearStage-Request-Id': id }, body: form, signal,
  })
}
