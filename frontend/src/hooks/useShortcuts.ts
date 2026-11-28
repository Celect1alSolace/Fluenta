import { useEffect } from 'react'
import type { Language } from '../api'

type Shortcuts = {
  pressMic: () => void
  releaseMic: () => void
  cancelHeldMic: () => void
  toggleVoice: () => void
  selectLanguage: (language: Language) => void
  toggleRepair: () => void
  toggleDemo: () => void
}

function isEditing(target: EventTarget | null) {
  return target instanceof Element && Boolean(
    target.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"]), [role="textbox"]'),
  )
}

const LANGUAGE_KEYS = { '1': 'en', '2': 'ru', '3': 'uz' } as const

export function useShortcuts(actions: Shortcuts) {
  useEffect(() => {
    function down(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing || isEditing(event.target)) return
      const key = event.key.toLowerCase()
      if (event.ctrlKey && event.shiftKey && !event.metaKey && !event.altKey && key === 'd') {
        event.preventDefault()
        if (!event.repeat) actions.toggleDemo()
        return
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return
      if (event.code === 'Space') {
        event.preventDefault()
        if (!event.repeat) actions.pressMic()
        return
      }
      if (event.repeat) return
      if (key === 'v') actions.toggleVoice()
      if (key === 'r') actions.toggleRepair()
      if (key in LANGUAGE_KEYS) actions.selectLanguage(LANGUAGE_KEYS[key as keyof typeof LANGUAGE_KEYS])
    }

    function up(event: KeyboardEvent) {
      if (event.code === 'Space') actions.releaseMic()
    }

    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    window.addEventListener('blur', actions.cancelHeldMic)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', actions.cancelHeldMic)
    }
  }, [actions])
}
