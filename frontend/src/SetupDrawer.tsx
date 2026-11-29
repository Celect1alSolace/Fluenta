import { useEffect, useRef } from 'react'
import { ENGINES, INPUT_LANGUAGES, PLAYBACK_SPEEDS, PROFILES, TONES, VOICES, type DeliveryMode, type Settings, type StageSnapshot } from './api'

type Props = {
  open: boolean
  onClose: () => void
  settings: Settings
  change: <K extends keyof Settings>(key: K, value: Settings[K]) => void
  stage: StageSnapshot
  changeStage: (change: Partial<Pick<StageSnapshot, 'compact' | 'opacity'>>) => void
  repairVisible: boolean
  toggleRepair: () => void
  edgeVersion?: string
  fast?: boolean
}

export function SelectField<K extends string>({
  label, value, choices, change,
}: { label: string; value: K; choices: Record<K, string>; change: (value: K) => void }) {
  return (
    <label className="field">
      <span>{label}</span>
      <span className="select-wrap">
        <select value={value} onChange={event => change(event.target.value as K)}>
          {(Object.entries(choices) as [K, string][]).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select>
      </span>
    </label>
  )
}

const CAPTURE_MODES: Record<Settings['capture'], string> = {
  hold: 'Push-to-talk · Hold Space',
  toggle: 'Push-to-talk · Tap Space',
  vad: 'Auto-Pause',
}

const DELIVERY_MODES: Record<DeliveryMode, string> = {
  simultaneous: 'Simultaneous (Continuous)',
  turn: 'Turn-by-Turn (Echo Gate)',
}

export function DeliveryToggle({ value, change }: { value: DeliveryMode; change: (value: DeliveryMode) => void }) {
  return (
    <div className="delivery-toggle" role="group" aria-label="Delivery mode">
      {(Object.entries(DELIVERY_MODES) as [DeliveryMode, string][]).map(([mode, label]) => (
        <button className="button secondary" type="button" key={mode} aria-pressed={value === mode}
          onClick={() => change(mode)}>{label}</button>
      ))}
    </div>
  )
}

export function SetupDrawer({ open, onClose, settings, change, stage, changeStage, repairVisible, toggleRepair, edgeVersion, fast }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    if (open && !dialog.current?.open) dialog.current?.showModal()
    else if (!open && dialog.current?.open) dialog.current?.close()
  }, [open])
  return (
    <dialog ref={dialog} className="setup-drawer" aria-labelledby="setup-heading" onClose={onClose}
      onClick={event => { if (event.target === event.currentTarget) onClose() }}>
      <div className="drawer-inner">
        <header className="drawer-header">
          <h2 id="setup-heading">Setup</h2>
          <button className="button secondary" type="button" onClick={onClose}>Done</button>
        </header>
        <section className="drawer-section">
          <h3>Capture</h3>
          <SelectField label="Capture mode" value={settings.capture} choices={CAPTURE_MODES} change={value => change('capture', value)} />
          {settings.capture === 'vad' && <>
            <DeliveryToggle value={settings.delivery} change={value => change('delivery', value)} />
            {settings.delivery === 'simultaneous' && (
              <SelectField label="Playback speed" value={settings.playbackSpeed} choices={PLAYBACK_SPEEDS}
                change={value => change('playbackSpeed', value)} />
            )}
            <label className="field">
              <span className="field-value">Mic sensitivity <output>{settings.sensitivity}%</output></span>
              <input type="range" aria-label="Mic sensitivity" min={0} max={100} step={1} value={settings.sensitivity}
                onChange={event => change('sensitivity', event.target.valueAsNumber)} />
              <small>{settings.delivery === 'simultaneous'
                ? 'Pauses need 0.65 s of quiet. After 4.2 s, a brief breath can send the clip, with a 7.5 s limit.'
                : 'At least 0.5 s of speech, followed by 0.7 s of quiet.'}</small>
            </label>
          </>}
        </section>
        {!fast && <section className="drawer-section">
          <h3>Voice and language</h3>
          <SelectField label="Spoken language" value={settings.sourceLanguage} choices={INPUT_LANGUAGES}
            change={value => change('sourceLanguage', value)} />
          <SelectField label="Voice preset" value={settings.voice} choices={VOICES} change={value => change('voice', value)} />
          <SelectField label="Tone" value={settings.tone} choices={TONES} change={value => change('tone', value)} />
          <SelectField label="TTS engine" value={settings.engine} choices={ENGINES} change={value => change('engine', value)} />
          {settings.engine === 'edge' && <p className="field-note">Edge-TTS {edgeVersion} sends the accepted sentence to Microsoft for speech synthesis.</p>}
        </section>}
        <section className="drawer-section">
          <h3>Speech context</h3>
          {!fast && <SelectField label="Speaker profile" value={settings.profile} choices={PROFILES} change={value => change('profile', value)} />}
          {!fast && settings.profile === 'custom' && (
            <label className="field"><span>Profile notes</span>
              <textarea value={settings.notes} maxLength={400} rows={3}
                onChange={event => change('notes', event.target.value)} placeholder="Pronunciation and speaking style" />
            </label>
          )}
          <label className="field"><span>Slide keywords</span>
            <textarea value={settings.keywords} maxLength={600} rows={3} placeholder="Names, places, and technical terms"
              onChange={event => change('keywords', event.target.value)} />
          </label>
        </section>
        <section className="drawer-section">
          <h3>Stage HUD</h3>
          <label className="field">
            <span className="field-value">HUD opacity <output>{Math.round(stage.opacity * 100)}%</output></span>
            <input type="range" aria-label="HUD opacity" min={25} max={100} step={1} value={Math.round(stage.opacity * 100)}
              onChange={event => changeStage({ opacity: event.target.valueAsNumber / 100 })} />
          </label>
          <label className="check-field"><input type="checkbox" checked={stage.compact}
            onChange={event => changeStage({ compact: event.target.checked })} /> Compact HUD</label>
          <label className="check-field"><input type="checkbox" checked={repairVisible} onChange={toggleRepair} /> Before and after strip</label>
        </section>
      </div>
    </dialog>
  )
}
