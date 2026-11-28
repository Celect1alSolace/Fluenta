import { useEffect, useRef, type CSSProperties, type PointerEvent } from 'react'
import type { Repair } from './api'
import { useStageSocket } from './hooks/useStageSocket'

const SIZES = { S: 'Small', M: 'Medium', L: 'Large' } as const
type HudSize = keyof typeof SIZES

type Overlay = {
  cycleDisplay: () => void
  setSize: (size: HudSize) => void
  resize: (phase: 'start' | 'move' | 'end') => void
  applyVisibility: (visible: boolean) => void
  hide: () => void
  onVisibilityChanged: (callback: (visible: boolean) => void) => () => void
}

declare global {
  interface Window {
    clearstageOverlay?: Overlay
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

function ResizeGrip({ overlay }: { overlay: Overlay }) {
  const frame = useRef(0)

  useEffect(() => () => {
    cancelAnimationFrame(frame.current)
    overlay.resize('end')
  }, [overlay])

  function start(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0 || !event.isPrimary) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    overlay.resize('start')
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId) || frame.current) return
    frame.current = requestAnimationFrame(() => {
      frame.current = 0
      overlay.resize('move')
    })
  }

  function stop() {
    cancelAnimationFrame(frame.current)
    frame.current = 0
    overlay.resize('end')
  }

  return <div className="stage-resize-grip" title="Resize HUD" aria-hidden="true"
    onPointerDown={start} onPointerMove={move} onPointerCancel={stop} onLostPointerCapture={stop}
    onPointerUp={event => {
      if (event.currentTarget.hasPointerCapture(event.pointerId)) overlay.resize('move')
      stop()
    }} />
}

export function Stage() {
  const overlay = window.clearstageOverlay
  const { snapshot, connected, setHudVisible } = useStageSocket(overlay ? 'overlay' : 'stage')
  useEffect(() => overlay?.onVisibilityChanged(setHudVisible), [overlay, setHudVisible])
  useEffect(() => {
    if (connected) overlay?.applyVisibility(snapshot.hud_visible)
  }, [connected, overlay, snapshot.hud_visible])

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
            <div className="stage-window-controls" role="group" aria-label="HUD window controls">
              {(Object.keys(SIZES) as HudSize[]).map(size => (
                <button type="button" key={size} title={SIZES[size]} aria-label={'Size ' + SIZES[size]}
                  onClick={() => overlay.setSize(size)}>{size}</button>
              ))}
              <button className="stage-display-button" type="button" onClick={overlay.cycleDisplay}
                aria-label="Switch Display" title="Switch Display (⌘⌥⇧H)">
                <span aria-hidden="true" />
              </button>
              <button type="button" onClick={overlay.hide} aria-label="Hide HUD" title="Hide HUD (⌘⌥⇧X)">−</button>
            </div>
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
      {overlay && <ResizeGrip overlay={overlay} />}
    </main>
  )
}
