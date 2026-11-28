import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { CaptureMode } from '../api'

export const RETRY_MESSAGE = "Didn't catch that — please repeat phrase."
const RECORDING_LIMIT_MS = 10_500
const VAD_MIN_SPEECH_MS = 700
const VAD_SILENCE_MS = 1_100
const ECHO_COOLDOWN_MS = 350
const MIME_TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4']

type Phase = 'idle' | 'listening' | 'recording' | 'processing' | 'playing' | 'cooldown'
type Mic = 'off' | 'requesting' | 'ready'
type RecordingSource = 'hold' | 'toggle' | 'vad'
export type RecorderView = { phase: Phase; mic: Mic; autoArmed: boolean }
export type Playback = { base64: string; mime: string; setSpeaking: (speaking: boolean) => void }
type AudioJob = (signal: AbortSignal) => Promise<Playback | null>
type Options = {
  mode: CaptureMode
  sensitivity: number
  ready: boolean
  process: (audio: Blob, signal: AbortSignal) => Promise<Playback | null>
  setMessage: (message: string | null) => void
}
type Recording = {
  recorder: MediaRecorder
  source: RecordingSource
  chunks: Blob[]
  timer: number
  speechMs: number
  lastSpeech: number
}

const INITIAL_VIEW: RecorderView = { phase: 'idle', mic: 'off', autoArmed: false }

class AudioRecorder {
  private view = INITIAL_VIEW
  private mode: CaptureMode
  private stream: MediaStream | null = null
  private opening: Promise<boolean> | null = null
  private context: AudioContext | null = null
  private analyser: AnalyserNode | null = null
  private samples = new Float32Array(2048)
  private frame = 0
  private lastFrame = 0
  private held = false
  private command = 0
  private capture: Recording | null = null
  private job: AbortController | null = null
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
      if (this.view.autoArmed) this.setView({ autoArmed: false })
    }
    this.syncIdle()
  }

  private setView(change: Partial<RecorderView>) {
    this.view = { ...this.view, ...change }
    this.syncTrack()
    if (!this.disposed) this.render(this.view)
  }

  private syncTrack() {
    const enabled = !this.disposed && !document.hidden && (
      this.view.phase === 'recording' || this.view.phase === 'listening'
    )
    for (const track of this.stream?.getAudioTracks() ?? []) track.enabled = enabled
  }

  private syncIdle() {
    if (this.disposed || this.job || this.capture) return
    const listening = this.mode === 'vad' && this.view.autoArmed && this.view.mic === 'ready' &&
      this.options().ready && !document.hidden
    const phase: Phase = listening ? 'listening' : 'idle'
    if (phase !== this.view.phase) this.setView({ phase })
  }

  private openMic(): Promise<boolean> {
    if (this.stream) return Promise.resolve(true)
    if (this.opening) return this.opening
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      this.options().setMessage('Open ClearStage at localhost:5173 in Chrome to use the microphone.')
      return Promise.resolve(false)
    }
    this.setView({ mic: 'requesting' })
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
      this.setView({ mic: 'ready' })
      return true
    }).catch((error: unknown) => {
      if (!this.disposed) {
        this.setView({ mic: 'off' })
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
    this.stream = null
    this.analyser = null
    this.setView({ mic: 'off', autoArmed: false })
    this.syncIdle()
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
      this.syncIdle()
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
    if (this.disposed || this.job || this.capture || !this.options().ready) return
    const command = ++this.command
    if (await this.openMic() && !this.disposed && command === this.command && this.mode !== 'vad' &&
        (source === 'toggle' || this.held)) {
      this.startCapture(source)
    }
  }

  private async toggleVad() {
    if (this.disposed || this.job || this.view.phase === 'processing' || !this.options().ready) return
    if (this.view.autoArmed) {
      this.discardCapture()
      this.setView({ autoArmed: false })
      this.syncIdle()
      return
    }
    try {
      this.context ??= new AudioContext()
      const resume = this.context.resume()
      const command = ++this.command
      const [opened] = await Promise.all([this.openMic(), resume])
      if (!opened || this.disposed || this.mode !== 'vad' || command !== this.command || !this.stream) return
      if (!this.analyser) {
        this.analyser = this.context.createAnalyser()
        this.analyser.fftSize = this.samples.length
        this.context.createMediaStreamSource(this.stream).connect(this.analyser)
      }
      this.setView({ autoArmed: true })
      this.syncIdle()
      if (!this.frame) {
        this.lastFrame = performance.now()
        this.frame = requestAnimationFrame(this.checkLevel)
      }
    } catch {
      if (!this.disposed) this.options().setMessage('Chrome could not start Auto-Pause. Try push-to-talk.')
    }
  }

  private checkLevel = (now: number) => {
    this.frame = 0
    if (this.disposed || !this.view.autoArmed || !this.analyser) return
    const tickMs = Math.min(now - this.lastFrame, 80)
    this.lastFrame = now
    if (this.view.phase === 'listening' || this.view.phase === 'recording') {
      this.analyser.getFloatTimeDomainData(this.samples)
      let sum = 0
      for (const sample of this.samples) sum += sample * sample
      const rms = Math.sqrt(sum / this.samples.length)
      const voiced = rms >= 0.054 - 0.0005 * this.options().sensitivity
      if (!this.capture && voiced) this.startCapture('vad', now)
      if (this.capture?.source === 'vad') {
        if (voiced) {
          this.capture.lastSpeech = now
          this.capture.speechMs += tickMs
        } else if (now - this.capture.lastSpeech >= VAD_SILENCE_MS) {
          this.finishCapture()
        }
      }
    }
    this.frame = requestAnimationFrame(this.checkLevel)
  }

  private startCapture(source: RecordingSource, now = performance.now()) {
    if (!this.stream || this.capture || this.job || document.hidden || !this.options().ready) return
    try {
      const mimeType = MIME_TYPES.find(type => MediaRecorder.isTypeSupported(type))
      if (!mimeType) throw new Error('No supported audio format')
      const recorder = new MediaRecorder(this.stream, { mimeType, audioBitsPerSecond: 80_000 })
      const capture: Recording = { recorder, source, chunks: [], timer: 0, speechMs: 0, lastSpeech: now }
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
          this.syncIdle()
        }
      }
      recorder.onerror = () => {
        if (this.capture !== capture) return
        this.discardCapture()
        this.syncIdle()
        this.options().setMessage('Audio capture stopped. Try the microphone again.')
      }
      this.capture = capture
      this.options().setMessage(null)
      this.setView({ phase: 'recording' })
      recorder.start()
      capture.timer = window.setTimeout(() => this.finishCapture(), RECORDING_LIMIT_MS)
    } catch {
      this.discardCapture()
      this.syncIdle()
      this.options().setMessage('Chrome could not start recording.')
    }
  }

  private finishCapture() {
    const capture = this.capture
    if (!capture || this.view.phase !== 'recording') return
    if (capture.source === 'vad' && capture.speechMs < VAD_MIN_SPEECH_MS) {
      this.discardCapture()
      this.syncIdle()
      this.options().setMessage(RETRY_MESSAGE)
      return
    }
    window.clearTimeout(capture.timer)
    capture.recorder.stop()
    this.setView({ phase: 'processing' })
  }

  private discardCapture() {
    const capture = this.capture
    if (!capture) return
    this.capture = null
    window.clearTimeout(capture.timer)
    if (capture.recorder.state !== 'inactive') capture.recorder.stop()
  }

  async run(job: AudioJob) {
    if (this.disposed || this.job) return
    this.command += 1
    this.held = false
    this.discardCapture()
    const active = new AbortController()
    this.job = active
    this.setView({ phase: 'processing' })
    this.options().setMessage(null)
    try {
      const playback = await job(active.signal)
      if (playback && !active.signal.aborted) await this.play(playback, active.signal)
    } catch (error) {
      if (!active.signal.aborted) {
        this.options().setMessage(error instanceof Error ? error.message : 'ClearStage could not process the phrase.')
      }
    } finally {
      if (this.job === active) this.job = null
      this.syncIdle()
    }
  }

  private async play(playback: Playback, signal: AbortSignal) {
    this.discardCapture()
    this.setView({ phase: 'playing' })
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
        this.setView({ phase: 'cooldown' })
        await new Promise<void>(resolve => window.setTimeout(resolve, ECHO_COOLDOWN_MS))
      }
    }
  }

  visibilityChanged = () => {
    if (document.hidden) {
      this.held = false
      if (this.view.phase === 'recording') this.discardCapture()
      this.syncTrack()
    }
    this.syncIdle()
  }

  dispose() {
    this.disposed = true
    this.job?.abort()
    this.discardCapture()
    cancelAnimationFrame(this.frame)
    this.stream?.getTracks().forEach(track => track.stop())
    void this.context?.close().catch(() => {})
  }
}

export function useAudioRecorder(options: Options) {
  const optionsRef = useRef(options)
  const controller = useRef<AudioRecorder | null>(null)
  const [view, setView] = useState<RecorderView>(INITIAL_VIEW)
  useLayoutEffect(() => { optionsRef.current = options }, [options])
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
  useEffect(() => { controller.current?.configure() }, [options.mode, options.ready])

  return {
    ...view,
    press: () => controller.current?.press(),
    release: () => controller.current?.release(),
    cancelHeld: () => controller.current?.cancelHeld(),
    click: () => controller.current?.click(),
    run: (job: AudioJob) => controller.current?.run(job),
  }
}
