import { useCallback, useEffect, useRef, useState } from 'react'
import { EMPTY_STAGE, type StageSnapshot } from '../api'

type Role = 'presenter' | 'stage' | 'overlay'

export function useStageSocket(role: Role) {
  const initial = useRef(EMPTY_STAGE)
  const socketRef = useRef<WebSocket | null>(null)
  const ownsSnapshot = useRef(false)
  const ready = useRef(false)
  const [snapshot, setSnapshot] = useState(initial.current)
  const [connected, setConnected] = useState(false)

  const update = useCallback((change: (previous: StageSnapshot) => StageSnapshot) => {
    if (role !== 'presenter') return
    initial.current = change(initial.current)
    ownsSnapshot.current = true
    setSnapshot(initial.current)
    const socket = socketRef.current
    if (ready.current && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(initial.current))
    }
  }, [role])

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
        let state: StageSnapshot
        try {
          state = JSON.parse(event.data) as StageSnapshot
          if (!state || !Array.isArray(state.bullets)) return
        } catch {
          return
        }
        const isFirst = !ready.current
        ready.current = true
        retryDelay = 500
        setConnected(true)
        if (role === 'presenter' && ownsSnapshot.current) {
          initial.current = { ...initial.current, hud_visible: state.hud_visible }
          setSnapshot(initial.current)
          if (isFirst) socket.send(JSON.stringify(initial.current))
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
  }, [role])

  return { snapshot, snapshotRef: initial, connected, update, setHudVisible }
}
