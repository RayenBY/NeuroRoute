import { useEffect, useRef, useState } from 'react'
import type { Frame, HistoryPoint, LiveSnapshot } from './api'

/** Flux WebSocket de la simulation en direct (images ~10/s + séries par intervalle de 30 s) */
export function useLive() {
  const [frame, setFrame] = useState<Frame | null>(null)
  const [snap, setSnap] = useState<LiveSnapshot | null>(null)
  const [history, setHistory] = useState<HistoryPoint[]>([])
  const [connected, setConnected] = useState(false)
  const retry = useRef<number | undefined>(undefined)

  useEffect(() => {
    let ws: WebSocket | null = null
    let closed = false
    const open = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      ws = new WebSocket(`${proto}://${location.host}/ws/live`)
      ws.onopen = () => setConnected(true)
      ws.onclose = () => { setConnected(false); if (!closed) retry.current = window.setTimeout(open, 1500) }
      ws.onmessage = ev => {
        const m = JSON.parse(ev.data)
        if (m.type === 'hello') { setSnap(m.live); setHistory(m.history) }
        if (m.type === 'frame') {
          setSnap(m.live)
          if (m.frame) setFrame(m.frame)
          else if (m.reset) setFrame(null)
          setHistory(h => (m.reset ? m.history : m.history.length ? [...h, ...m.history] : h))
        }
      }
    }
    open()
    return () => { closed = true; clearTimeout(retry.current); ws?.close() }
  }, [])

  return { frame, snap, history, connected }
}
