import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { CaptureMode } from '../api'
import vadProcessorUrl from './vadProcessor.js?url&no-inline'

export const RETRY_MESSAGE = "Didn't catch that — please repeat phrase."
const RECORDING_LIMIT_MS = 10_500
const VAD_SAMPLE_RATE = 16_000
const ECHO_COOLDOWN_MS = 350
const MIME_TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4']

type Phase = 'idle' | 'listening' | 'recording' | 'processing' | 'playing' | 'cooldown'
type Mic = 'off' | 'requesting' | 'ready'
type RecordingSource = 'hold' | 'toggle'
type VadMode = 'off' | 'continuous' | 'single'
type VadMessage = { generation: number } & (
  { type: 'speech' } |
  { type: 'discard'; continues: boolean; retry: boolean } |
  { type: 'phrase'; continues: boolean; pcm: ArrayBuffer }
)
export type RecorderView = { phase: Phase; mic: Mic; autoArmed: boolean; queued: number; inFlight: boolean }
export type Playback = { base64: string; mime: string; setSpeaking: (speaking: boolean) => void }
type AudioJob = (signal: AbortSignal) => Promise<Playback | null>
type Options = {
  mode: CaptureMode
  sensitivity: number
  ready: boolean
  voiceAssist: boolean
  process: (audio: Blob, signal: AbortSignal) => Promise<Playback | null>
  setMessage: (message: string | null) => void
}
type Recording = {
  recorder: MediaRecorder
  source: RecordingSource
  chunks: Blob[]
  timer: number
}

const INITIAL_VIEW: RecorderView = { phase: 'idle', mic: 'off', autoArmed: false, queued: 0, inFlight: false }

function wavBlob(pcm: ArrayBuffer) {
  const header = new DataView(new ArrayBuffer(44))
  header.setUint32(0, 0x52494646) // RIFF
  header.setUint32(4, 36 + pcm.byteLength, true)
  header.setUint32(8, 0x57415645) // WAVE
  header.setUint32(12, 0x666d7420) // fmt
  header.setUint32(16, 16, true)
  header.setUint16(20, 1, true) // PCM
  header.setUint16(22, 1, true) // Mono
  header.setUint32(24, VAD_SAMPLE_RATE, true)
  header.setUint32(28, VAD_SAMPLE_RATE * 2, true)
  header.setUint16(32, 2, true)
  header.setUint16(34, 16, true)
  header.setUint32(36, 0x64617461) // data
  header.setUint32(40, pcm.byteLength, true)
  return new Blob([header, pcm], { type: 'audio/wav' })
}

class AudioRecorder {
  private view = INITIAL_VIEW
  private mode: CaptureMode
  private stream: MediaStream | null = null
  private opening: Promise<boolean> | null = null
  private context: AudioContext | null = null
  private vadModule: Promise<void> | null = null
  private vadSource: MediaStreamAudioSourceNode | null = null
  private vadNode: AudioWorkletNode | null = null
  private vadMode: VadMode = 'off'
  private vadGeneration = 0
  private vadSensitivity = 0
  private vadSpeaking = false
  private held = false
  private command = 0
  private capture: Recording | null = null
  private queue: AudioJob[] = []
  private job: { controller: AbortController; continuous: boolean } | null = null
  private playbackPhase: 'playing' | 'cooldown' | null = null
  private disposed = false

  constructor(private options: () => Options, private render: (view: RecorderView) => void) {
    this.mode = options().mode
  }

  configure() {
    if (this.mode !== this.options().mode) {
      this.mode = this.options().mode
      this.command += 1
      this.held = false
      this.discardCapture()
      this.syncCapture({ autoArmed: false })
      return
    }
    this.syncCapture()
  }

  private syncCapture({ mic = this.view.mic, autoArmed = this.view.autoArmed } = {}) {
    if (this.disposed) return
    const { ready, voiceAssist } = this.options()
    const listening = this.vadNode && this.mode === 'vad' && autoArmed && ready && !document.hidden &&
      (!this.job || (this.job.continuous && !voiceAssist)) && !this.playbackPhase
    this.configureVad(listening ? (voiceAssist ? 'single' : 'continuous') : 'off')
    const recording = this.capture?.recorder.state === 'recording'
    const phase: Phase = this.playbackPhase ?? (
      listening ? (this.vadSpeaking ? 'recording' : 'listening') :
      recording ? 'recording' : this.job || this.capture ? 'processing' : 'idle'
    )
    const enabled = !document.hidden && (phase === 'recording' || phase === 'listening')
    for (const track of this.stream?.getAudioTracks() ?? []) track.enabled = enabled
    const queued = this.queue.length
    const inFlight = this.job !== null
    if (phase !== this.view.phase || queued !== this.view.queued || inFlight !== this.view.inFlight ||
      mic !== this.view.mic || autoArmed !== this.view.autoArmed) {
      this.view = { phase, queued, inFlight, mic, autoArmed }
      this.render(this.view)
    }
  }

  private configureVad(mode: VadMode) {
    const { sensitivity } = this.options()
    if (mode === this.vadMode && sensitivity === this.vadSensitivity) return
    if (mode !== this.vadMode) {
      this.vadGeneration += 1
      this.vadSpeaking = false
    }
    this.vadMode = mode
    this.vadSensitivity = sensitivity
    this.vadNode?.port.postMessage({ mode, sensitivity, generation: this.vadGeneration })
  }

  private openMic(): Promise<boolean> {
    if (this.stream) return Promise.resolve(true)
    if (this.opening) return this.opening
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      this.options().setMessage('Open ClearStage at localhost:5173 in Chrome to use the microphone.')
      return Promise.resolve(false)
    }
    this.syncCapture({ mic: 'requesting' })
    this.options().setMessage(null)
    this.opening = navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    }).then(stream => {
      if (this.disposed) {
        stream.getTracks().forEach(track => track.stop())
        return false
      }
      this.stream = stream
      stream.getAudioTracks().forEach(track => {
        track.addEventListener('ended', () => this.onMicEnded(stream), { once: true })
      })
      this.syncCapture({ mic: 'ready' })
      return true
    }).catch((error: unknown) => {
      if (!this.disposed) {
        this.syncCapture({ mic: 'off' })
        this.options().setMessage(error instanceof DOMException && error.name === 'NotAllowedError'
          ? 'Allow microphone access in Chrome to start capture.'
          : 'The microphone could not be opened. Check the input device in macOS.')
      }
      return false
    }).finally(() => { this.opening = null })
    return this.opening
  }

  private onMicEnded(stream: MediaStream) {
    if (this.disposed || this.stream !== stream) return
    this.discardCapture()
    this.disconnectVad()
    this.stream = null
    this.syncCapture({ mic: 'off', autoArmed: false })
    this.options().setMessage('The microphone was disconnected.')
  }

  press() {
    if (this.mode === 'vad' || this.held) return
    if (this.mode === 'toggle') {
      void this.toggleManual()
      return
    }
    this.held = true
    void this.beginManual('hold')
  }

  release() {
    this.held = false
    if (this.capture?.source === 'hold') this.finishCapture()
  }

  cancelHeld() {
    this.held = false
    if (this.capture?.source === 'hold') {
      this.discardCapture()
      this.syncCapture()
    }
  }

  click() {
    if (this.mode === 'vad') void this.toggleVad()
    else void this.toggleManual()
  }

  private async toggleManual() {
    if (this.capture && this.view.phase === 'recording') {
      this.finishCapture()
      return
    }
    await this.beginManual('toggle')
  }

  private async beginManual(source: 'hold' | 'toggle') {
    if (this.disposed || this.job || this.capture || !this.options().ready || document.hidden) return
    const command = ++this.command
    if (await this.openMic() && !this.disposed && command === this.command && this.mode !== 'vad' &&
        (source === 'toggle' || this.held)) {
      if (!document.hidden) this.startCapture(source)
    }
  }

  private async toggleVad() {
    if (this.disposed) return
    if (this.view.autoArmed) {
      this.syncCapture({ autoArmed: false })
      return
    }
    if (this.job || !this.options().ready) return
    try {
      const context = this.context ??= new AudioContext({ sampleRate: VAD_SAMPLE_RATE })
      const resume = context.resume()
      const command = ++this.command
      this.vadModule ??= context.audioWorklet.addModule(vadProcessorUrl).catch((error: unknown) => {
        this.vadModule = null
        throw error
      })
      const [opened] = await Promise.all([this.openMic(), resume, this.vadModule])
      if (!opened || this.disposed || this.mode !== 'vad' || command !== this.command || !this.stream) return
      if (!this.vadNode) {
        const node = new AudioWorkletNode(context, 'clearstage-vad', {
          channelCount: 1, channelCountMode: 'explicit', outputChannelCount: [1],
        })
        this.vadNode = node
        node.port.onmessage = (event: MessageEvent<VadMessage>) => this.receiveVad(event.data)
        node.onprocessorerror = () => {
          this.disconnectVad()
          this.syncCapture({ autoArmed: false })
          this.options().setMessage('Auto-Pause stopped. Try the microphone again.')
        }
        this.vadSource = context.createMediaStreamSource(this.stream)
        this.vadSource.connect(node).connect(context.destination)
      }
      this.syncCapture({ autoArmed: true })
    } catch {
      if (!this.disposed) this.options().setMessage('Chrome could not start Auto-Pause. Try push-to-talk.')
    }
  }

  private receiveVad(message: VadMessage) {
    if (this.disposed || document.hidden || this.vadMode === 'off' || message.generation !== this.vadGeneration) return
    this.vadSpeaking = message.type === 'speech' || message.continues
    if (message.type === 'speech') this.options().setMessage(null)
    if (message.type === 'discard' && message.retry) this.options().setMessage(RETRY_MESSAGE)
    if (message.type === 'phrase') {
      const audio = wavBlob(message.pcm)
      const { process } = this.options()
      const job: AudioJob = signal => process(audio, signal)
      if (this.vadMode === 'single') {
        void this.run(job)
      } else {
        this.queue.push(job)
        this.drainQueue()
      }
    }
    this.syncCapture()
  }

  private disconnectVad() {
    this.configureVad('off')
    this.vadSource?.disconnect()
    this.vadNode?.disconnect()
    this.vadNode?.port.close()
    this.vadNode = null
    this.vadSource = null
  }

  private startCapture(source: RecordingSource) {
    if (!this.stream || this.capture || this.job || document.hidden || !this.options().ready) return
    try {
      const mimeType = MIME_TYPES.find(type => MediaRecorder.isTypeSupported(type))
      if (!mimeType) throw new Error('No supported audio format')
      const recorder = new MediaRecorder(this.stream, { mimeType, audioBitsPerSecond: 80_000 })
      const capture: Recording = { recorder, source, chunks: [], timer: 0 }
      recorder.ondataavailable = event => {
        if (this.capture === capture && event.data.size) capture.chunks.push(event.data)
      }
      recorder.onstop = () => {
        if (this.capture !== capture) return
        this.capture = null
        const audio = new Blob(capture.chunks, { type: recorder.mimeType || mimeType })
        if (audio.size) void this.run(signal => this.options().process(audio, signal))
        else {
          this.options().setMessage(RETRY_MESSAGE)
          this.syncCapture()
        }
      }
      recorder.onerror = () => {
        if (this.capture !== capture) return
        this.discardCapture()
        this.syncCapture()
        this.options().setMessage('Audio capture stopped. Try the microphone again.')
      }
      this.capture = capture
      this.options().setMessage(null)
      recorder.start()
      this.syncCapture()
      capture.timer = window.setTimeout(() => this.finishCapture(), RECORDING_LIMIT_MS)
    } catch {
      this.discardCapture()
      this.syncCapture()
      this.options().setMessage('Chrome could not start recording.')
    }
  }

  private finishCapture() {
    const capture = this.capture
    if (!capture || this.view.phase !== 'recording') return
    window.clearTimeout(capture.timer)
    capture.recorder.stop()
    this.syncCapture()
  }

  private discardCapture() {
    const capture = this.capture
    if (!capture) return
    this.capture = null
    window.clearTimeout(capture.timer)
    if (capture.recorder.state !== 'inactive') capture.recorder.stop()
  }

  run(job: AudioJob) {
    if (this.disposed || this.job) return
    this.command += 1
    this.held = false
    this.discardCapture()
    return this.process(job, false)
  }

  private drainQueue() {
    if (this.disposed || this.job) return
    const next = this.queue.shift()
    if (next) void this.process(next, true)
  }

  clearPending() {
    this.command += 1
    this.held = false
    this.queue.length = 0
    this.discardCapture()
    this.configureVad('off')
    this.syncCapture()
  }

  private async process(job: AudioJob, continuous: boolean) {
    const active = new AbortController()
    this.job = { controller: active, continuous }
    this.syncCapture()
    this.options().setMessage(null)
    try {
      const playback = await job(active.signal)
      if (playback && !active.signal.aborted) await this.play(playback, active.signal)
    } catch (error) {
      if (!active.signal.aborted) {
        this.options().setMessage(error instanceof Error ? error.message : 'ClearStage could not process the phrase.')
      }
    } finally {
      this.job = null
      this.drainQueue()
      this.syncCapture()
    }
  }

  private async play(playback: Playback, signal: AbortSignal) {
    this.discardCapture()
    this.playbackPhase = 'playing'
    this.syncCapture()
    let url: string | undefined
    let audio: HTMLAudioElement | undefined
    let speaking = false
    try {
      const bytes = Uint8Array.from(atob(playback.base64), character => character.charCodeAt(0))
      url = URL.createObjectURL(new Blob([bytes], { type: playback.mime }))
      audio = new Audio(url)
      const player = audio
      await new Promise<void>((resolve, reject) => {
        const done = (error?: Error) => {
          window.clearTimeout(timeout)
          signal.removeEventListener('abort', abort)
          if (error) reject(error)
          else resolve()
        }
        const audioError = new Error('Chrome could not play the voice. Check the audio output and try again.')
        const abort = () => done()
        const timeout = window.setTimeout(() => done(audioError), 25_000)
        signal.addEventListener('abort', abort, { once: true })
        player.onended = () => done()
        player.onerror = () => done(audioError)
        player.onplaying = () => {
          if (speaking || signal.aborted) return
          speaking = true
          playback.setSpeaking(true)
        }
        void player.play().catch(() => done(audioError))
      })
    } finally {
      if (audio) {
        audio.onplaying = audio.onended = audio.onerror = null
        audio.pause()
        audio.removeAttribute('src')
        audio.load()
      }
      if (url) URL.revokeObjectURL(url)
      if (speaking && !this.disposed) playback.setSpeaking(false)
      if (!this.disposed) {
        this.playbackPhase = 'cooldown'
        this.syncCapture()
        await new Promise<void>(resolve => window.setTimeout(resolve, ECHO_COOLDOWN_MS))
      }
      this.playbackPhase = null
    }
  }

  visibilityChanged = () => {
    if (document.hidden) {
      this.held = false
      this.discardCapture()
    }
    this.syncCapture()
  }

  dispose() {
    this.disposed = true
    this.job?.controller.abort()
    this.queue.length = 0
    this.discardCapture()
    this.disconnectVad()
    this.stream?.getTracks().forEach(track => track.stop())
    void this.context?.close().catch(() => {})
  }
}

export function useAudioRecorder(options: Options) {
  const optionsRef = useRef(options)
  const controller = useRef<AudioRecorder | null>(null)
  const [view, setView] = useState<RecorderView>(INITIAL_VIEW)
  useLayoutEffect(() => {
    optionsRef.current = options
    controller.current?.configure()
  }, [options])
  useEffect(() => {
    const session = new AudioRecorder(() => optionsRef.current, setView)
    controller.current = session
    document.addEventListener('visibilitychange', session.visibilityChanged)
    return () => {
      document.removeEventListener('visibilitychange', session.visibilityChanged)
      session.dispose()
      controller.current = null
    }
  }, [])
  return {
    ...view,
    press: () => controller.current?.press(),
    release: () => controller.current?.release(),
    cancelHeld: () => controller.current?.cancelHeld(),
    click: () => controller.current?.click(),
    clearPending: () => controller.current?.clearPending(),
    run: (job: AudioJob) => controller.current?.run(job),
  }
}
