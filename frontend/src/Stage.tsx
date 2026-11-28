import type { CSSProperties } from 'react'
import type { Repair } from './api'
import { useStageSocket } from './hooks/useStageSocket'

declare global {
  interface Window {
    clearStageOverlay?: { cycleDisplay: () => void }
  }
}

const WAVE_HEIGHTS = [18, 32, 48, 27, 60, 44, 72, 51, 81, 67, 39, 61, 45, 29, 17]

export function Waveform({ active = false, small = false }: { active?: boolean; small?: boolean }) {
  return (
    <span className={['waveform', active && 'wave-active', small && 'wave-small'].filter(Boolean).join(' ')} aria-hidden="true">
      {WAVE_HEIGHTS.map((height, index) => (
        <i key={index} style={{ '--height': height + '%', '--delay': index * -54 + 'ms' } as CSSProperties} />
      ))}
    </span>
  )
}

export function RepairStrip({ repair }: { repair: Repair }) {
  return (
    <div className="repair-strip">
      <div><span>Heard</span><p dir="auto">{repair.raw}</p></div>
      <div><span>Clarified</span><p dir="auto">{repair.clarified}</p></div>
    </div>
  )
}

export function Stage() {
  const { snapshot } = useStageSocket('stage')
  const overlay = window.clearStageOverlay
  return (
    <main className={overlay ? 'stage-page overlay-page' : 'stage-page'}>
      <section
        className={'stage-card' + (snapshot.compact ? ' stage-compact' : '')}
        aria-label="ClearStage audience display"
        style={{ '--hud-opacity': snapshot.opacity } as CSSProperties}
      >
        <header className="stage-header">
          <span className="stage-mark" />ClearStage<Waveform active={snapshot.speaking} small />
          {overlay && (
            <button className="stage-display-button" type="button" onClick={overlay.cycleDisplay}
              aria-label="Move to next display" title="Move to next display (⌘⌥⇧H)">
              <span aria-hidden="true" />
            </button>
          )}
        </header>
        <div className="stage-content" aria-live="polite">
          {snapshot.latest_sentence
            ? <p className="stage-sentence" dir="auto">{snapshot.latest_sentence}</p>
            : <p className="stage-empty">Waiting for the presenter</p>}
          {!snapshot.compact && snapshot.bullets.length > 0 && (
            <ul className="stage-bullets">
              {snapshot.bullets.map((bullet, index) => <li key={index} dir="auto">{bullet}</li>)}
            </ul>
          )}
          {snapshot.repair && <RepairStrip repair={snapshot.repair} />}
        </div>
      </section>
    </main>
  )
}
