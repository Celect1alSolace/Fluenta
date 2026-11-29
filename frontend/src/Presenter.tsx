import { useEffect, useRef, useState } from 'react'
import {
  DEFAULT_SETTINGS, ENGINES, FAST_VOICES, LANGUAGES, VOICES, fastRevoice, getPresets, playPreset, processAudio, warmFastVoice,
  type Confidence, type DemoPreset, type FastPhrase, type FastSummary, type FastTimings, type FastVoice,
  type Language, type Phrase, type Repair, type Settings, type Timings,
} from './api'
import { DeliveryToggle, SelectField, SetupDrawer } from './SetupDrawer'
import { RepairStrip, Waveform } from './Stage'
import { RETRY_MESSAGE, useAudioRecorder, type Playback } from './hooks/useAudioRecorder'
import { useHealth } from './hooks/useHealth'
import { useShortcuts } from './hooks/useShortcuts'
import { useStageSocket } from './hooks/useStageSocket'

const LANGUAGE_OPTIONS = Object.keys(LANGUAGES) as Language[]

function BrandMark() {
  return <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
}

function MicGlyph() {
  return <span className="mic-glyph" aria-hidden="true"><i /></span>
}

function TimingsPanel({ timings, fast }: { timings: Timings | FastTimings | null; fast: boolean }) {
  const speech = timings && ('asr' in timings ? timings.asr : fast ? null : timings.ai)
  const metrics = [[fast ? 'ASR' : 'AI', speech], ['TTS', timings?.tts], ['Total', timings?.total]] as const
  return (
    <dl className="timings" aria-label="Last phrase timings">
      {metrics.map(([metric, value]) => (
        <div key={metric}>
          <dt>{metric}</dt>
          <dd>{value?.toLocaleString() ?? '—'} <small>ms</small></dd>
        </div>
      ))}
    </dl>
  )
}

export function Presenter({ fast, switchMode }: { fast: boolean; switchMode: () => void }) {
  const pendingSummaries = useRef(new Map<string, boolean>())
  const [summarizing, setSummarizing] = useState(false)
  const [history, setHistory] = useState<string[] | null>(null)
  const [copied, setCopied] = useState(false)

  function finishSummary(id: string) {
    if (pendingSummaries.current.delete(id)) setSummarizing([...pendingSummaries.current.values()].some(Boolean))
  }

  function receiveSummary(summary: FastSummary, previousBullets: string[]) {
    if (!pendingSummaries.current.has(summary.request_id)) return false
    finishSummary(summary.request_id)
    if (summary.bullet) {
      const bullet = summary.bullet
      setHistory(previous => [...(previous ?? previousBullets), bullet])
      setCopied(false)
    }
    return true
  }

  const stage = useStageSocket('presenter', fast, receiveSummary)
  const health = useHealth()
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const simultaneous = settings.capture === 'vad' && settings.delivery === 'simultaneous'
  const [fastVoice, setFastVoice] = useState<FastVoice>('keynote_male')
  const [setup, setSetup] = useState(false)
  const [demoVisible, setDemoVisible] = useState(false)
  const [presets, setPresets] = useState<DemoPreset[]>([])
  const [demoError, setDemoError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [telemetry, setTelemetry] = useState<Timings | FastTimings | null>(null)
  const [confidence, setConfidence] = useState<Confidence | null>(null)
  const [demoTitle, setDemoTitle] = useState<string | null>(null)
  const [repairRequested, setRepairRequested] = useState(false)
  const lastRepair = useRef<Repair | null>(null)
  const sessionVersion = useRef(0)
  const bullets = history ?? stage.snapshot.bullets
  const showRepair = repairRequested || stage.snapshot.repair !== null
  const kokoro = health?.models_loaded.kokoro
  const ready = !!health && health.status !== 'warming' && health.models_loaded.whisper.status === 'ready' &&
    (fast ? stage.connected && !!kokoro && ['ready', 'fallback', 'error'].includes(kokoro.status)
      : health.models_loaded.qwen.status === 'ready')

  useEffect(() => {
    if (!fast || health?.models_loaded.kokoro?.status !== 'pending') return
    const controller = new AbortController()
    // The health poll will retry if the local server is temporarily unavailable.
    void warmFastVoice(controller.signal).catch(() => {})
    return () => controller.abort()
  }, [fast, health])

  useEffect(() => {
    if (fast && !stage.connected) {
      pendingSummaries.current.clear()
      setSummarizing(false)
    }
  }, [fast, stage.connected])

  function change<K extends keyof Settings>(key: K, value: Settings[K]) {
    setSettings(previous => ({ ...previous, [key]: value }))
  }

  function accept(result: Phrase | FastPhrase, withVoice: boolean, demo: string | null): Playback | null {
    if (result.echo_filtered) return null
    const version = sessionVersion.current
    setTelemetry(result.latency_ms)
    setConfidence(result.confidence)
    setDemoTitle(demo)
    const sentence = result.translated_text ?? result.clarified_text
    if (result.confidence === 'low' || !sentence) {
      setMessage(RETRY_MESSAGE)
      return null
    }

    const raw = result.raw_transcript.trim().slice(0, 600)
    lastRepair.current = raw && result.clarified_text ? { raw, clarified: result.clarified_text } : null
    if (result.summary_bullet) {
      const bullet = result.summary_bullet
      const existing = stage.snapshotRef.current.bullets
      setHistory(previous => [...(previous ?? existing), bullet])
      setCopied(false)
    }
    stage.update(previous => ({
      ...previous,
      latest_sentence: sentence,
      bullets: result.summary_bullet ? [...previous.bullets, result.summary_bullet].slice(-5) : previous.bullets,
      repair: showRepair ? lastRepair.current : null,
    }), { demoBullet: demo ? result.summary_bullet ?? undefined : undefined })
    if (!withVoice) return null
    if (!result.audio_base64 || !result.audio_mime) {
      setMessage('Voice is unavailable for this phrase. The text is on Stage.')
      return null
    }
    return {
      base64: result.audio_base64,
      mime: result.audio_mime,
      text: sentence,
      setSpeaking: speaking => {
        if (sessionVersion.current === version) stage.update(previous => ({ ...previous, speaking }))
      },
    }
  }

  const recorder = useAudioRecorder({
    mode: settings.capture,
    sensitivity: settings.sensitivity,
    ready,
    voiceAssist: settings.voiceAssist,
    simultaneous,
    playbackRate: Number(settings.playbackSpeed),
    process: async (audio, signal, recentSpokenTexts) => {
      const version = sessionVersion.current
      if (fast) {
        const id = crypto.randomUUID()
        pendingSummaries.current.set(id, false)
        try {
          const result = await fastRevoice(audio, settings, fastVoice, stage.snapshotRef.current.bullets, id, signal, recentSpokenTexts)
          if (signal.aborted || sessionVersion.current !== version) {
            finishSummary(id)
            return null
          }
          if (result.confidence === 'low') finishSummary(id)
          else if (pendingSummaries.current.has(id)) {
            pendingSummaries.current.set(id, true)
            setSummarizing(true)
          }
          return accept(result, settings.voiceAssist, null)
        } catch (error) {
          finishSummary(id)
          throw error
        }
      }
      const result = await processAudio(audio, settings, stage.snapshotRef.current.bullets, signal, recentSpokenTexts)
      if (signal.aborted || sessionVersion.current !== version) return null
      return accept(result, settings.voiceAssist, null)
    },
    setMessage,
  })
  const busy = recorder.phase === 'processing' || recorder.phase === 'playing' || recorder.phase === 'cooldown'
  const micMuted = recorder.phase === 'playing' || recorder.phase === 'cooldown'

  function toggleRepair() {
    const previous = stage.snapshotRef.current.repair
    if (previous) lastRepair.current = previous
    setRepairRequested(!showRepair)
    stage.update(state => ({ ...state, repair: showRepair ? null : lastRepair.current }))
  }

  useShortcuts({
    pressMic: () => { if (!setup) recorder.press() },
    releaseMic: recorder.release,
    cancelHeldMic: recorder.cancelHeld,
    toggleVoice: () => { if (!setup) setSettings(previous => ({ ...previous, voiceAssist: !previous.voiceAssist })) },
    selectLanguage: language => { if (!setup && !fast) change('language', language) },
    toggleRepair: () => { if (!setup) toggleRepair() },
    toggleDemo: () => { if (!setup) setDemoVisible(previous => !previous) },
  })

  useEffect(() => {
    if (!demoVisible) return
    const controller = new AbortController()
    void getPresets(controller.signal).then(list => {
      setPresets(list)
      setDemoError(null)
    }).catch(() => {
      if (!controller.signal.aborted) setDemoError('Could not load the offline demo presets.')
    })
    return () => controller.abort()
  }, [demoVisible])

  function demo(preset: DemoPreset) {
    void recorder.run(async signal => {
      const version = sessionVersion.current
      const result = await playPreset(preset.id, signal)
      return signal.aborted || sessionVersion.current !== version ? null : accept(result, preset.voice_assist, preset.title)
    })
  }

  function clearSession() {
    sessionVersion.current += 1
    recorder.clearPending()
    lastRepair.current = null
    setHistory([])
    setCopied(false)
    setTelemetry(null)
    setConfidence(null)
    setDemoTitle(null)
    setMessage(null)
    pendingSummaries.current.clear()
    setSummarizing(false)
    stage.update(previous => ({ ...previous, latest_sentence: null, bullets: [], repair: null, speaking: false }), { clearBullets: true })
  }

  function markdown() {
    return '# ClearStage summary\n\n' + bullets.map(bullet => '- ' + bullet.replace(/\r?\n/g, ' ')).join('\n') + '\n'
  }

  async function copySummary() {
    try {
      await navigator.clipboard.writeText(markdown())
      setCopied(true)
    } catch {
      setMessage('Could not copy the summary. You can export it as Markdown.')
    }
  }

  function exportSummary() {
    const url = URL.createObjectURL(new Blob([markdown()], { type: 'text/markdown;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'clearstage-summary.md'
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const backendLabel = health === undefined ? 'Connecting' : health === null ? 'Backend offline' :
    health.status === 'warming' || (fast && (kokoro?.status === 'loading' || kokoro?.status === 'pending'))
      ? 'Models warming' : ready ? 'Local AI ready' : 'Models unavailable'
  const captureLabel = micMuted ? 'Speaker Playing — Mic Muted' : recorder.phase === 'processing' ? 'Processing phrase' :
    recorder.phase === 'recording' ? 'Recording' : recorder.phase === 'listening' ? 'Listening for speech' :
    recorder.mic === 'requesting' ? 'Waiting for mic permission' : recorder.mic === 'ready' ? 'Mic ready' : 'Mic off'
  const captureButton = settings.capture === 'vad' ? (recorder.autoArmed ? 'Stop listening' : 'Start listening') :
    recorder.phase === 'recording' ? 'Stop recording' : 'Start recording'
  const captureHint = simultaneous ? 'Keep speaking while ClearStage plays your voice-over.' :
    settings.capture === 'vad' ? 'Speak naturally and pause to send.' :
    settings.capture === 'hold' ? 'Hold Space or use the microphone button.' : 'Press Space to start and stop.'
  const stageStatus = stage.connected ? 'Stage connected' : 'Stage reconnecting'

  return (
    <div className="presenter">
      <header className="app-header">
        <div className="layout-width flex flex-wrap items-center justify-between gap-3">
          <div className="brand"><BrandMark /><span>ClearStage</span></div>
          <div className="header-actions flex flex-wrap items-center gap-2">
            <span className={'status-chip' + (ready ? ' is-ready' : '')}><i />{backendLabel}</span>
            <button className="button secondary" type="button" onClick={switchMode}>Switch Mode</button>
            <button className="button secondary" type="button" onClick={() => setSetup(true)}>Setup</button>
            <button className="button secondary" type="button" disabled={!stage.connected}
              onClick={() => stage.setHudVisible(!stage.snapshotRef.current.hud_visible)}>
              {stage.snapshot.hud_visible ? 'Hide HUD' : 'Show HUD'}
            </button>
            <a className="button secondary" href="/stage" target="_blank" rel="noopener noreferrer">Open Stage</a>
          </div>
        </div>
      </header>

      <main className="layout-width presenter-main">
        <div className="page-heading">
          <div>
            <h1>{fast ? 'Fast Voice Clarifier' : 'Presenter'}</h1>
            <p>Keep this view on your laptop. Put Stage on the projector.</p>
          </div>
          <span className={'status-chip' + (stage.connected ? ' is-ready' : '')}><i />{stageStatus}</span>
        </div>

        <div className="work-grid">
          <div className="stack">
            <section className="panel capture-panel" aria-labelledby="capture-heading">
              <header className="card-heading">
                <h2 id="capture-heading">Microphone</h2>
                <div className="flex flex-wrap items-center justify-end gap-2">
                  {recorder.queued > 0 && <span className="status-chip muted" role="status">Queued: {recorder.queued}</span>}
                  {recorder.playing && !micMuted && <span className="status-chip" role="status">Voice-over playing</span>}
                  <span className={'status-chip capture-status phase-' + recorder.phase}><i />{captureLabel}</span>
                </div>
              </header>
              {settings.capture === 'vad' && (
                <DeliveryToggle value={settings.delivery} change={value => change('delivery', value)} />
              )}
              <div className="capture-control">
                <Waveform active={recorder.phase === 'recording' || recorder.phase === 'listening'} />
                <button className={'mic-button' + (recorder.phase === 'recording' ? ' mic-recording' : '')}
                  type="button" aria-label={captureButton} onClick={recorder.click}
                  disabled={busy || recorder.mic === 'requesting' || (!ready && recorder.phase !== 'recording' && !recorder.autoArmed)}>
                  <MicGlyph />
                </button>
                <span className="capture-action">{busy ? captureLabel : captureButton}</span>
                <p>{captureHint}</p>
              </div>
              <div className="capture-message" role="status">{message}</div>
            </section>

            <section className="panel output-panel" aria-labelledby="output-heading">
              <header className="card-heading">
                <h2 id="output-heading">{fast ? 'English voice' : 'Voice and translation'}</h2>
                <button className={'voice-switch' + (settings.voiceAssist ? ' switch-on' : '')} type="button"
                  role="switch" aria-checked={settings.voiceAssist} onClick={() => change('voiceAssist', !settings.voiceAssist)}>
                  <span className="switch-track" aria-hidden="true" /><span>Voice Assist</span>
                  <kbd aria-hidden="true">V</kbd>
                </button>
              </header>
              {fast ? (
                <div className="output-controls">
                  <SelectField label="Voice preset" value={fastVoice} choices={FAST_VOICES} change={setFastVoice} />
                </div>
              ) : <div className="output-controls">
                <div className="field">
                  <span>Output language</span>
                  <div className="language-buttons" role="group" aria-label="Output language">
                    {LANGUAGE_OPTIONS.map((language, index) => (
                      <button key={language} type="button" aria-pressed={settings.language === language}
                        aria-label={LANGUAGES[language]} onClick={() => change('language', language)}>
                        {language.toUpperCase()}<kbd aria-hidden="true">{index + 1}</kbd>
                      </button>
                    ))}
                  </div>
                </div>
                <SelectField label="Voice preset" value={settings.voice} choices={VOICES} change={value => change('voice', value)} />
              </div>}
              <div className="engine-label"><i className={!fast && settings.engine === 'edge' ? 'online' : ''} />
                {fast ? kokoro?.engine === 'omnivoice' ? 'OmniVoice Offline' : 'Kokoro Offline' : ENGINES[settings.engine]}
              </div>
            </section>
          </div>

          <div className="stack">
            <section className="panel feed-panel" aria-labelledby="feed-heading">
              <header className="card-heading">
                <h2 id="feed-heading">Stage feed</h2>
                <button className="button secondary repair-button" type="button" aria-pressed={showRepair} onClick={toggleRepair}>
                  Before / after <kbd aria-hidden="true">R</kbd>
                </button>
              </header>
              <div className="feed-preview">
                {stage.snapshot.latest_sentence ? (
                  <p className="feed-sentence" dir="auto">{stage.snapshot.latest_sentence}</p>
                ) : <p className="muted">The latest accepted phrase will appear here.</p>}
                {stage.snapshot.repair && <RepairStrip repair={stage.snapshot.repair} />}
              </div>
              <TimingsPanel timings={telemetry} fast={fast} />
              {(demoTitle || (confidence && confidence !== 'low')) && (
                <div className="feed-meta">
                  {demoTitle ? <span className="demo-tag">Demo · {demoTitle}</span> :
                    <span className="muted">{confidence === 'high' ? 'High confidence' : 'Medium confidence'}</span>}
                </div>
              )}
            </section>

            <section className="panel summary-panel" aria-labelledby="summary-heading">
              <header className="card-heading">
                <h2 id="summary-heading">Session summary</h2>
                <div className="flex flex-wrap gap-2">
                  <button className="button secondary" type="button" disabled={!bullets.length} onClick={() => { void copySummary() }}>{copied ? 'Copied' : 'Copy'}</button>
                  <button className="button secondary" type="button" disabled={!bullets.length} onClick={exportSummary}>Export .md</button>
                  <button className="button secondary" type="button" onClick={clearSession}>Clear Session</button>
                </div>
              </header>
              {fast && summarizing && <p className="muted summary-status" role="status">Summarizing…</p>}
              {bullets.length ? (
                <ul className="summary-list">{bullets.map((bullet, index) => <li key={index} dir="auto">{bullet}</li>)}</ul>
              ) : <p className="muted">Summary bullets appear as you speak.</p>}
            </section>
          </div>
        </div>

        {demoVisible && (
          <section className="panel demo-panel" aria-labelledby="demo-heading">
            <header className="card-heading"><h2 id="demo-heading">Offline Demo</h2><span className="muted">Cached playback</span></header>
            {demoError && <p role="status">{demoError}</p>}
            {!demoError && !presets.length && <p className="muted">Loading demo presets…</p>}
            <div className="demo-actions">
              {presets.map((preset, index) => (
                <button className="button secondary" type="button" key={preset.id}
                  disabled={busy || recorder.inFlight || recorder.playing || (fast && !stage.connected)} onClick={() => demo(preset)}>
                  <span>Act {index + 1}</span>{preset.title}
                </button>
              ))}
            </div>
          </section>
        )}
      </main>

      <SetupDrawer open={setup} onClose={() => setSetup(false)} settings={settings} change={change}
        stage={stage.snapshot} changeStage={changes => stage.update(previous => ({ ...previous, ...changes }))}
        repairVisible={showRepair} toggleRepair={toggleRepair} edgeVersion={health?.edge_tts_version} fast={fast} />
    </div>
  )
}
