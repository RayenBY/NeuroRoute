// Géométrie du réseau (rues réelles d'OpenStreetMap) : position d'un véhicule sur un tronçon, cap, manœuvres GPS
import type { Geo, LngLat, Network } from './api'

const R = 6371008.8
const rad = Math.PI / 180

export interface EdgeGeom { pts: LngLat[]; cum: number[]; len: number }

export function buildGeoms(geo: Geo): EdgeGeom[] {
  return geo.edges.map(pts => {
    const cum = [0]
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + dist(pts[i - 1], pts[i]))
    return { pts, cum, len: cum[cum.length - 1] || 1 }
  })
}

export function dist(a: LngLat, b: LngLat) {
  const kx = Math.cos(((a[1] + b[1]) / 2) * rad)
  const dx = (b[0] - a[0]) * rad * kx, dy = (b[1] - a[1]) * rad
  return Math.hypot(dx, dy) * R
}

/** cap (degrés, 0 = nord, sens horaire) de a vers b */
export function heading(a: LngLat, b: LngLat) {
  const kx = Math.cos(((a[1] + b[1]) / 2) * rad)
  return (Math.atan2((b[0] - a[0]) * kx, b[1] - a[1]) / rad + 360) % 360
}

/** décale un point de `m` mètres vers la droite du cap `hdg` (circulation à droite) */
function offsetRight(p: LngLat, hdg: number, m: number): LngLat {
  const h = (hdg + 90) * rad
  return [p[0] + (Math.sin(h) * m) / (R * Math.cos(p[1] * rad)) / rad, p[1] + (Math.cos(h) * m) / R / rad]
}

/** point à la fraction `frac` du tronçon (+ décalage latéral en mètres) et cap local */
export function pointAt(g: EdgeGeom, frac: number, side = 0): { p: LngLat; hdg: number } {
  const d = Math.max(0, Math.min(1, frac)) * g.len
  let i = 1
  while (i < g.cum.length - 1 && g.cum[i] < d) i++
  const a = g.pts[i - 1], b = g.pts[i]
  const seg = g.cum[i] - g.cum[i - 1] || 1
  const t = (d - g.cum[i - 1]) / seg
  const p: LngLat = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
  const hdg = heading(a, b)
  return { p: side ? offsetRight(p, hdg, side) : p, hdg }
}

/** partie du tronçon après la fraction `frac` */
export function sliceFrom(g: EdgeGeom, frac: number): LngLat[] {
  const d = Math.max(0, Math.min(1, frac)) * g.len
  const { p } = pointAt(g, frac)
  const out: LngLat[] = [p]
  g.cum.forEach((c, i) => { if (c > d) out.push(g.pts[i]) })
  return out.length > 1 ? out : [p, g.pts[g.pts.length - 1]]
}

export function routeLine(geoms: EdgeGeom[], edges: number[], frac = 0): LngLat[] {
  const out: LngLat[] = []
  edges.forEach((e, i) => {
    const pts = i === 0 && frac > 0 ? sliceFrom(geoms[e], frac) : geoms[e].pts
    out.push(...(out.length ? pts.slice(1) : pts))
  })
  return out
}

export type Turn = 'straight' | 'left' | 'right' | 'sharp-left' | 'sharp-right' | 'uturn' | 'arrive'

/** point situé à `m` mètres du début (ou de la fin) du tracé */
function pointFrom(pts: LngLat[], m: number, fromEnd: boolean): LngLat {
  const p = fromEnd ? [...pts].reverse() : pts
  let acc = 0
  for (let i = 1; i < p.length; i++) {
    const d = dist(p[i - 1], p[i])
    if (acc + d >= m) { const t = (m - acc) / (d || 1); return [p[i - 1][0] + (p[i][0] - p[i - 1][0]) * t, p[i - 1][1] + (p[i][1] - p[i - 1][1]) * t] }
    acc += d
  }
  return p[p.length - 1]
}

/** manœuvre à la fin du tronçon `e` pour prendre `next`, d'après la géométrie réelle des rues
 *  (cap sur les ~15 derniers mètres de `e` et les ~15 premiers de `next`). */
export function turnBetween(net: Network, e: number, next: number | undefined): Turn {
  if (next == null) return 'arrive'
  const g = net.geo
  if (!g) return 'straight'
  const a = g.edges[e], b = g.edges[next]
  const ha = heading(pointFrom(a, 15, true), a[a.length - 1])
  const hb = heading(b[0], pointFrom(b, 15, false))
  const d = ((hb - ha + 540) % 360) - 180
  if (Math.abs(d) < 32) return 'straight'
  if (Math.abs(d) > 150) return 'uturn'
  if (d > 0) return d > 110 ? 'sharp-right' : 'right'
  return d < -110 ? 'sharp-left' : 'left'
}

export const TURN_LABEL: Record<Turn, string> = {
  straight: 'Continuez tout droit', left: 'Tournez à gauche', right: 'Tournez à droite',
  'sharp-left': 'Virage serré à gauche', 'sharp-right': 'Virage serré à droite', uturn: 'Faites demi-tour',
  arrive: 'Arrivée à destination',
}

/** nom de rue d'un tronçon ou d'une intersection (OpenStreetMap), sinon libellé générique */
export function edgeName(net: Network, e: number) {
  return net.geo?.edge_names[e] ?? null
}
export function nodeName(net: Network, n: number) {
  const names = new Set<string>()
  net.edges.forEach((ed, i) => { if ((ed.from === n || ed.to === n) && net.geo?.edge_names[i]) names.add(net.geo.edge_names[i]!) })
  const l = [...names].slice(0, 2)
  return l.length ? l.join(' × ') : `Intersection ${n}`
}
