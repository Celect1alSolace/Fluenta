import { useState } from 'react'
import { Presenter } from './Presenter'

type Mode = 'fast' | 'translator'

export function App() {
  const [mode, setMode] = useState<Mode | null>(null)
  if (mode) return <Presenter fast={mode === 'fast'} switchMode={() => setMode(null)} />

  return (
    <main className="presenter mode-picker">
      <div className="mode-picker-inner">
        <p className="brand">ClearStage</p>
        <h1>Choose Mode</h1>
        <div className="mode-options">
          <button className="mode-card mode-primary" type="button" onClick={() => setMode('fast')}>
            <span className="mode-label">Mode 1 · Recommended</span>
            <strong>Fast Voice Clarifier</strong>
            <span>Sub-second local English voice regeneration + automatic background slide summaries. Zero translation lag.</span>
          </button>
          <button className="mode-card" type="button" onClick={() => setMode('translator')}>
            <span className="mode-label">Mode 2 · Multilingual Prototype</span>
            <strong>Clarifier + Live Translator</strong>
            <span>Full LLM speech repair + live EN / RU / UZ translation and voice synthesis.</span>
          </button>
        </div>
      </div>
    </main>
  )
}
