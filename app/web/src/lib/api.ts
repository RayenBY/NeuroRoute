// Client de l'API NeuroRoute + types partagés
import { useCallback, useEffect, useRef, useState } from 'react'

export type Method = 'static' | 'reactive' | 'ann' | 'rl'

export interface Edge {
  id: string; from: number; to: number; lanes: number; vf: number; len: number; ff: number; cap: number
  type: string; arterial: boolean; gate: string | null; reverse: number
}
export type LngLat = [number, number]
/** Géométrie du réseau du modèle : rues réelles d'Ariana Soghra (OpenStreetMap), une ligne par tronçon orienté */
export interface Geo {
  source: string; nodes: LngLat[]; edges: LngLat[][]; edge_names: (string | null)[]; edge_real_len: number[]
  center: LngLat; avenue: LngLat[]; bearing: number; bounds: [LngLat, LngLat]
  labels: { name: string; lon: number; lat: number; kind: string }[]; mapping: Record<string, string>
}
export interface Network {
  nodes: [number, number][]; edges: Edge[]; zone_nodes: number[]; gates: Record<string, number[]>
  signature: string; methods: Record<Method, string>
  cfg: Record<string, number>; K: number; interval: number; sumo_backend: string; lib_cells: number[]
  geo: Geo | null; tls_nodes: number[]
}
export interface Kpi {
  active: number; arrived: number; total: number; mean_tt: number | null; ctrl_mean_tt: number | null
  teleports: number; congested: number
}
export interface Gps {
  id: string; from: number; to: number; method: Method; state: 'waiting' | 'driving' | 'arrived'
  plan: RoutePlan; trail: number[]; t_req: number; t_dep?: number; t_arr?: number
  reroutes?: { t: number; at: number; avoided: number[]; added: number[] }[]
  edge?: number; frac?: number; speed?: number; route?: number[]; rem_m?: number; eta_s?: number
}
export interface Frame {
  t: number; state: string; dens: number[]; now: number[]; pred: number[]; planned: number[]
  veh: number[]; incidents: { edge: number; until: number; severity: 'slow' | 'block'; reported: boolean }[]; kpi: Kpi
  /** feux : [tronçon entrant, état (0 rouge, 1 orange, 2 vert)] à plat */
  tls: number[]; gps: Gps | null
}
export interface HistoryPoint { t: number; active: number; speed: number; congested: number; mean_tt: number | null }
export interface LiveSnapshot {
  state: 'idle' | 'starting' | 'running' | 'paused' | 'finished' | 'stopped' | 'error'
  params: { method?: Method; scale?: number; penetration?: number; seed?: number; speed?: number }
  speed: number; paused: boolean; final: Metrics | null; error: string | null; seq: number
}
export interface Metrics {
  mean_tt: number; median_tt: number; p95_tt: number; ctrl_mean_tt: number | null; bg_mean_tt: number | null
  arrived: number; unfinished: number; teleports: number; veh_hours: number; gini_load: number; mean_speed_ratio: number
}
export interface Series { t: number[]; active: number[]; speed: number[]; congested: number[] }
export interface MethodResult {
  label: string; color: string; metrics: Metrics; series: Series; gates: Record<string, number>
  edge_vehtime?: number[]; compute_s?: number
}
export interface Comparison {
  scale: number; seed: number; penetration: number; incident: boolean; created?: string; bundle?: string
  methods: Record<Method, MethodResult>
}
export interface Manifest {
  format: string; version: number; created: string; quick: boolean; sumo_backend: string; torch: string
  cfg: Record<string, number>; city: { N: number; E: number; rows: number; cols: number }
  ann: {
    architecture: number[]; n_train: number; n_val: number
    loss: { epoch: number; train: number; val: number }[]; persistence_mse: number
    mae: { horizon: number; ann: number; persistence: number }[]
    sample: { edge: string; horizon_s: number; t: number[]; real: number[]; ann: number[]; persistence: number[] }
  }
  rl: { episodes: { episode: number; eps: number; scale: number; train_ctrl_tt: number | null; val_mean_tt: number; loss: number | null; duration_s: number }[]; lam: number; features: number }
  comparison: Comparison
  robustness: ({ scenario: string } & Record<Method, number>)[]
}
export interface Bundle {
  id: string; created: string; quick: boolean; version: number; origin: string; imported?: string
  has_notebook: boolean; mean_tt: Partial<Record<Method, number | null>>; active: boolean
}
export interface Job {
  id: string; kind: string; status: 'running' | 'done' | 'error' | 'cancelled'; progress: number; message: string
  error: string | null; meta: Record<string, unknown>; result: Record<string, unknown> | null; elapsed: number
  log: string[]
}
export interface Status {
  status: 'loading' | 'ready' | 'no-bundle' | 'error'; error: string | null; bundle: Bundle | null
  loaded_in_s: number | null; lib_cells: number[]; sumo_backend: string | null; live: LiveSnapshot
  jobs: { compare: Job | null; notebook: Job | null }; notebook: { path: string; tag: string }
}
export interface RoutePlan {
  method: Method; edges: number[]; length_m: number; eta_pred_s: number; eta_now_s: number
  freeflow_s: number; gate: string | null
}
export interface RouteResponse { from: number; to: number; t: number; basis: string; routes: Record<Method, RoutePlan | null> }
export interface NotebookCell {
  index: number; type: 'code' | 'markdown'; source: string; lib: boolean
  outputs: { type: 'text' | 'image' | 'error'; text?: string; data?: string }[]
}
export interface NotebookDoc { source: 'executed' | 'source'; bundle: string | null; path: string; cells: NotebookCell[]; running: Job | null }

export class ApiError extends Error {}

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const opts: RequestInit = { ...init }
  if (init?.json !== undefined) {
    opts.method = opts.method ?? 'POST'
    opts.headers = { 'Content-Type': 'application/json' }
    opts.body = JSON.stringify(init.json)
  }
  const r = await fetch(path, opts)
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try { const j = await r.json(); if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail) } catch { /* corps non JSON */ }
    throw new ApiError(msg)
  }
  return r.json() as Promise<T>
}

/** Requête GET rechargeable */
export function useApi<T>(path: string | null, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const reload = useCallback(async () => {
    if (!path) return
    setLoading(true)
    try { setData(await api<T>(path)); setError(null) } catch (e) { setError((e as Error).message) } finally { setLoading(false) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, ...deps])
  useEffect(() => { reload() }, [reload])
  return { data, error, loading, reload, setData }
}

/** Interroge une tâche (comparaison / notebook) jusqu'à la fin */
export function useJob(initial: Job | null, onDone?: (j: Job) => void) {
  const [job, setJob] = useState<Job | null>(initial)
  const done = useRef(onDone)
  done.current = onDone
  useEffect(() => { if (initial && (!job || initial.id !== job.id)) setJob(initial) }, [initial, job])
  useEffect(() => {
    if (!job || job.status !== 'running') return
    const h = setInterval(async () => {
      try {
        const j = await api<Job>(`/api/jobs/${job.id}`)
        setJob(j)
        if (j.status !== 'running') done.current?.(j)
      } catch { /* serveur momentanément indisponible */ }
    }, 1000)
    return () => clearInterval(h)
  }, [job])
  return [job, setJob] as const
}
