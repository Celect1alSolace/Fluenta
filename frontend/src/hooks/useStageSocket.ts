import { useCallback, useEffect, useRef, useState } from 'react'
import { EMPTY_STAGE, type FastSummary, type StageSnapshot } from '../api'

type Role = 'presenter' | 'stage' | 'overlay'

type PublishOptions = { demoBullet?: string; clearBullets?: boolean }

export function useStageSocket(
  role: Role, fast = false, onSummary?: (summary: FastSummary, previousBullets: string[]) => boolean,
) {
  const initial = useRef(EMPTY_STAGE)
  const socketRef = useRef<WebSocket | null>(null)
  const ownsSnapshot = useRef(false)
  const ready = useRef(false)
  const queuedClear = useRef(false)
  const summaryHandler = useRef(onSummary)
  const [snapshot, setSnapshot] = useState(initial.current)
  const [connected, setConnected] = useState(false)

  useEffect(() => { summaryHandler.current = onSummary }, [onSummary])

  const sendSnapshot = useCallback((socket: WebSocket, options?: PublishOptions) => {
    socket.send(JSON.stringify(fast ? {
      fast_stage: initial.current, demo_bullet: options?.demoBullet, clear_bullets: queuedClear.current,
    } : initial.current))
    queuedClear.current = false
  }, [fast])

  const update = useCallback((change: (previous: StageSnapshot) => StageSnapshot, options?: PublishOptions) => {
    if (role !== 'presenter') return
    initial.current = change(initial.current)
    ownsSnapshot.current = true
    if (fast && options?.clearBullets) queuedClear.current = true
    setSnapshot(initial.current)
    const socket = socketRef.current
    if (ready.current && socket?.readyState === WebSocket.OPEN) {
      sendSnapshot(socket, options)
    }
  }, [role, fast, sendSnapshot])

  const setHudVisible = useCallback((visible: boolean) => {
    const socket = socketRef.current
    if (role !== 'stage' && ready.current && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ hud_visible: visible }))
    }
  }, [role])

  useEffect(() => {
    let stopped = false
    let retryDelay = 500
    let retry: number | undefined

    function connect() {
      const url = new URL('/ws/stage', window.location.href)
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      url.searchParams.set('role', role)
      const socket = new WebSocket(url)
      socketRef.current = socket
      socket.onmessage = (event: MessageEvent<string>) => {
        if (stopped || socketRef.current !== socket) return
        let state: StageSnapshot | FastSummary
        try {
          state = JSON.parse(event.data) as StageSnapshot | FastSummary
          if (!state || !Array.isArray(state.bullets)) return
        } catch {
          return
        }
        if ('type' in state) {
          if (state.type !== 'fast_summary') return
          if (role === 'presenter' && !fast) return
          const previousBullets = initial.current.bullets
          if (summaryHandler.current?.(state, previousBullets) === false) return
          initial.current = { ...initial.current, bullets: state.bullets }
          setSnapshot(initial.current)
          return
        }
        const isFirst = !ready.current
        ready.current = true
        retryDelay = 500
        setConnected(true)
        if (role === 'presenter' && ownsSnapshot.current) {
          initial.current = {
            ...initial.current,
            hud_visible: state.hud_visible,
            ...(fast && !queuedClear.current ? { bullets: state.bullets } : {}),
          }
          setSnapshot(initial.current)
          if (isFirst) sendSnapshot(socket)
          return
        }
        initial.current = state
        if (role === 'presenter') ownsSnapshot.current = true
        setSnapshot(state)
      }
      socket.onclose = () => {
        if (stopped || socketRef.current !== socket) return
        ready.current = false
        setConnected(false)
        retry = window.setTimeout(connect, retryDelay)
        retryDelay = Math.min(retryDelay * 2, 3000)
      }
    }

    connect()
    return () => {
      stopped = true
      ready.current = false
      window.clearTimeout(retry)
      socketRef.current?.close()
    }
  }, [role, fast, sendSnapshot])

  return { snapshot, snapshotRef: initial, connected, update, setHudVisible }
}
