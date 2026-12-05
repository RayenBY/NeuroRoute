import type { Method } from './api'

export const METHODS: Method[] = ['static', 'reactive', 'ann', 'rl']

export const METHOD_META: Record<Method, { short: string; color: string; desc: string }> = {
  static: { short: 'Statique', color: '#d28e05', desc: 'Dijkstra sur les temps à vide, jamais recalculé (GPS sans trafic)' },
  reactive: { short: 'Réactif', color: '#e76624', desc: 'Dijkstra sur le trafic actuel, recalculé à chaque tronçon (≈ Google Maps)' },
  ann: { short: 'ANN seul', color: '#00a888', desc: 'Dijkstra sur le trafic prédit par l’ANN, sans coordination' },
  rl: { short: 'ANN + RL', color: '#338ced', desc: 'Agent DQN multi-agent : prédictions ANN + intentions des autres agents' },
}

export const fmtS = (v: number | null | undefined, d = 0) => (v == null || !isFinite(v) ? '–' : `${v.toFixed(d)} s`)
export const fmtN = (v: number | null | undefined, d = 0) =>
  v == null || !isFinite(v) ? '–' : v.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d })
export const fmtPct = (v: number | null | undefined, d = 1) => (v == null || !isFinite(v) ? '–' : `${v.toFixed(d)} %`)
export const clock = (t: number) => {
  const m = Math.floor(t / 60), s = Math.floor(t % 60)
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}
export const minutes = (t: number) => `${Math.round(t / 60)} min`

/** Couleur trafic (ratio temps / temps à vide) : codes usuels des cartes, toujours accompagnés d'une légende.
 *  Teintes éclaircies pour le fond sombre de la carte. */
export const TRAFFIC_STEPS = [
  { at: 0, c: '#3ddc84', l: 'fluide' }, { at: 1.25, c: '#ffd23f', l: '×1,25' }, { at: 2, c: '#ff8c2e', l: '×2' },
  { at: 4, c: '#ff3b3b', l: '×4' }, { at: 8, c: '#c01c5a', l: 'bloqué ×8' },
]
export function trafficColor(ratio: number) {
  return [...TRAFFIC_STEPS].reverse().find(s => ratio >= s.at)?.c ?? TRAFFIC_STEPS[0].c
}
export const TRAFFIC_LEGEND = TRAFFIC_STEPS.map(s => ({ c: s.c, l: s.l }))
export const fmtKm = (m: number | null | undefined) =>
  m == null || !isFinite(m) ? '–' : m < 1000 ? `${Math.round(m / 10) * 10} m` : `${(m / 1000).toLocaleString('fr-FR', { maximumFractionDigits: 2, minimumFractionDigits: 2 })} km`
export const fmtDur = (s: number | null | undefined) => {
  if (s == null || !isFinite(s)) return '–'
  const m = Math.floor(s / 60), r = Math.round(s % 60)
  return m ? `${m} min ${String(r).padStart(2, '0')}` : `${r} s`
}
