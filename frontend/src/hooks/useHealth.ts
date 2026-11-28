import { useEffect, useState } from 'react'
import { getHealth, type Health } from '../api'

export function useHealth() {
  const [health, setHealth] = useState<Health | null | undefined>()
  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    async function refresh() {
      let delay = 1200
      try {
        const result = await getHealth(AbortSignal.any([controller.signal, AbortSignal.timeout(3500)]))
        if (!controller.signal.aborted) setHealth(result)
        if (result.status !== 'warming') delay = 3000
      } catch {
        if (!controller.signal.aborted) setHealth(null)
      }
      if (!controller.signal.aborted) timer = window.setTimeout(refresh, delay)
    }
    void refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [])
  return health
}
