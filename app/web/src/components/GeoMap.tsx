// Carte 3D d'Ariana Soghra (OpenStreetMap) façon GPS de jeu vidéo : fond sombre violet, bâtiments extrudés,
// trafic SUMO en direct sur les vraies rues, feux tricolores, itinéraire lumineux et voiture GPS suivie par la caméra.
import { useEffect, useMemo, useRef } from 'react'
import maplibregl, { type GeoJSONSource, type Map as MLMap, type StyleSpecification } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import type { Feature, FeatureCollection } from 'geojson'
import type { Frame, Gps, LngLat, Method, Network } from '../lib/api'
import { buildGeoms, heading, nodeName, pointAt, routeLine, type EdgeGeom } from '../lib/geo'
import { METHOD_META, TRAFFIC_STEPS } from '../lib/format'

export type Overlay = 'now' | 'pred'
export type MapMode = 'route' | 'incident'

export const MAP_COLORS = {
  bg: '#100c26', water: '#1b2a5e', green: '#173a3a', campus: '#211a45',
  roadMinor: '#a8957a', roadMajor: '#e6d2a6', path: '#3a3260',
  bldLow: '#35285f', bldHigh: '#6a4fb8',
  route: '#ff3d9a', routeCore: '#ff7cc0', routeCenter: '#ffe1f0',
  vehCtrl: '#5fd4ff', vehBg: '#cfc8ec',
  tls: ['#ff3b3b', '#ffc93c', '#3ddc84'] as const, tlsOff: '#6c6396',
}

const fc = (features: Feature[]): FeatureCollection => ({ type: 'FeatureCollection', features })
const line = (coords: LngLat[], props: Record<string, unknown> = {}, id?: number): Feature =>
  ({ type: 'Feature', id, properties: props, geometry: { type: 'LineString', coordinates: coords } })
const point = (p: LngLat, props: Record<string, unknown> = {}, id?: number): Feature =>
  ({ type: 'Feature', id, properties: props, geometry: { type: 'Point', coordinates: p } })

const zoomW = (a: number, b: number, c: number) => ['interpolate', ['exponential', 1.6], ['zoom'], 14, a, 16.5, b, 19, c] as unknown as number

function baseStyle(): StyleSpecification {
  return {
    version: 8,
    sources: {},
    layers: [{ id: 'bg', type: 'background', paint: { 'background-color': MAP_COLORS.bg } }],
    sky: { 'sky-color': '#2a1650', 'horizon-color': '#5a2a6e', 'fog-color': '#140f2e', 'sky-horizon-blend': 0.6, 'horizon-fog-blend': 0.7, 'fog-ground-blend': 0.85 },
    light: { anchor: 'viewport', color: '#d9ccff', intensity: 0.35, position: [1.4, 210, 35] },
  }
}

const DIRS = ['le nord', 'le nord-est', 'l’est', 'le sud-est', 'le sud', 'le sud-ouest', 'l’ouest', 'le nord-ouest']
function headingName(g: EdgeGeom) {
  return 'vers ' + DIRS[Math.round(heading(g.pts[0], g.pts[g.pts.length - 1]) / 45) % 8]
}

function el(html: string, cls: string) {
  const d = document.createElement('div')
  d.className = cls
  d.innerHTML = html
  return d
}

const ARROW = '<svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true"><circle cx="20" cy="20" r="18" fill="#120d26" stroke="#ffffff" stroke-opacity=".35" stroke-width="1.5"/><path d="M20 7 L30 30 L20 24.5 L10 30 Z" fill="#ffffff"/></svg>'
const WARN_BLOCK = '<svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="#ff3b3b" stroke="#100c26" stroke-width="1.5"/><rect x="6" y="10.2" width="12" height="3.6" rx="1" fill="#fff"/></svg>'
const WARN = '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M12 2 1 21h22L12 2z" fill="#ff3b3b" stroke="#100c26" stroke-width="1.5" stroke-linejoin="round"/><path d="M12 9v5m0 3v.5" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/></svg>'

interface Props {
  network: Network; frame: Frame | null; overlay: Overlay; mode: MapMode
  routes?: Partial<Record<Method, number[]>>; focusMethod?: Method | null
  origin: number | null; destination: number | null; gps: Gps | null
  follow: boolean; onFollowChange: (f: boolean) => void
  /** incrémenté pour revenir à la vue d'ensemble */
  overviewKey: number
  onNodeClick: (n: number) => void; onEdgeClick: (e: number) => void
}

export default function GeoMap(props: Props) {
  const { network, frame, overlay, mode, routes, focusMethod, origin, destination, gps, follow, overviewKey } = props
  const geo = network.geo!
  const gpsActive = !!gps && gps.state !== 'arrived'   // après l'arrivée on peut choisir un nouveau trajet
  const geoms = useMemo(() => buildGeoms(geo), [geo])
  const box = useRef<HTMLDivElement>(null)
  const mapRef = useRef<MLMap | null>(null)
  const loaded = useRef(false)
  const cb = useRef(props)
  cb.current = props
  const markers = useRef<{ a?: maplibregl.Marker; b?: maplibregl.Marker; car?: maplibregl.Marker; dest?: maplibregl.Marker; inc: maplibregl.Marker[]; gpsId?: string }>({ inc: [] })
  const carTarget = useRef<{ p: LngLat; hdg: number } | null>(null)
  const carShown = useRef<{ p: LngLat; hdg: number } | null>(null)
  const followRef = useRef(follow)
  followRef.current = follow
  const lastR = useRef<number[]>([])      // dernière valeur de trafic envoyée à chaque tronçon
  const followZoom = useRef(false)          // zoom « caméra embarquée » à appliquer dès que la voiture existe
  // tronçons entrant dans une intersection à feux (état inconnu avant la simulation)
  const tlsEdges = useMemo(() => {
    const s = new Set(network.tls_nodes)
    return network.edges.map((e, i) => (s.has(e.to) ? i : -1)).filter(i => i >= 0)
  }, [network])

  // ------------------------------------------------------------------ création de la carte
  useEffect(() => {
    const map = new maplibregl.Map({
      container: box.current!, style: baseStyle(), center: geo.center, zoom: 15.15, pitch: 52,
      bearing: geo.bearing - 90, maxPitch: 75, attributionControl: false, canvasContextAttributes: { antialias: true },
      maxBounds: [[geo.bounds[0][0] - 0.02, geo.bounds[0][1] - 0.015], [geo.bounds[1][0] + 0.02, geo.bounds[1][1] + 0.015]],
    })
    mapRef.current = map
    map.addControl(new maplibregl.AttributionControl({ compact: true, customAttribution: '© OpenStreetMap contributors (ODbL)' }), 'bottom-right')
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'bottom-right')
    map.on('load', () => {
      map.addSource('base', { type: 'geojson', data: '/api/basemap' })
      map.addLayer({ id: 'green', type: 'fill', source: 'base', filter: ['==', ['get', 'k'], 'green'], paint: { 'fill-color': MAP_COLORS.green, 'fill-opacity': 0.75 } })
      map.addLayer({ id: 'campus', type: 'fill', source: 'base', filter: ['==', ['get', 'k'], 'campus'], paint: { 'fill-color': MAP_COLORS.campus, 'fill-opacity': 0.8 } })
      map.addLayer({ id: 'paths', type: 'line', source: 'base', filter: ['all', ['==', ['get', 'k'], 'road'], ['==', ['get', 'c'], 'path']], paint: { 'line-color': MAP_COLORS.path, 'line-width': zoomW(0.4, 1, 2.5) } })
      map.addLayer({ id: 'roads-minor', type: 'line', source: 'base', layout: { 'line-cap': 'round', 'line-join': 'round' }, filter: ['all', ['==', ['get', 'k'], 'road'], ['==', ['get', 'c'], 'minor']], paint: { 'line-color': MAP_COLORS.roadMinor, 'line-width': zoomW(1, 3.5, 12), 'line-opacity': 0.5 } })
      map.addLayer({ id: 'roads-major', type: 'line', source: 'base', layout: { 'line-cap': 'round', 'line-join': 'round' }, filter: ['all', ['==', ['get', 'k'], 'road'], ['==', ['get', 'c'], 'major']], paint: { 'line-color': MAP_COLORS.roadMajor, 'line-width': zoomW(2, 6, 18), 'line-opacity': 0.8 } })

      // réseau du modèle : 2 sens décalés (circulation à droite), couleur = trafic (feature-state r)
      map.addSource('net', { type: 'geojson', data: fc(geo.edges.map((c, i) => line(c, { e: i }, i))) })
      map.addLayer({
        id: 'net', type: 'line', source: 'net', layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': ['step', ['coalesce', ['feature-state', 'r'], -1], MAP_COLORS.tlsOff, ...TRAFFIC_STEPS.flatMap(s => [s.at, s.c])] as never,
          'line-width': zoomW(1.6, 3.6, 9), 'line-offset': zoomW(1.1, 2.6, 7),
          'line-opacity': ['case', ['boolean', ['feature-state', 'hover'], false], 1, 0.92] as never,
        },
      })
      map.addLayer({ id: 'net-hover', type: 'line', source: 'net', filter: ['==', ['id'], -1], paint: { 'line-color': '#ffffff', 'line-width': zoomW(4, 8, 16), 'line-opacity': 0.35, 'line-offset': zoomW(1.1, 2.6, 7), 'line-blur': 2 } })
      map.addLayer({ id: 'net-hit', type: 'line', source: 'net', paint: { 'line-color': '#000', 'line-opacity': 0, 'line-width': 16, 'line-offset': zoomW(1.1, 2.6, 7) } })

      map.addLayer({
        id: 'buildings', type: 'fill-extrusion', source: 'base', filter: ['==', ['get', 'k'], 'building'],
        paint: {
          'fill-extrusion-color': ['interpolate', ['linear'], ['get', 'h'], 6, MAP_COLORS.bldLow, 28, MAP_COLORS.bldHigh] as never,
          'fill-extrusion-height': ['get', 'h'] as never, 'fill-extrusion-base': 0, 'fill-extrusion-opacity': 0.88,
          'fill-extrusion-vertical-gradient': true,
        },
      })

      // itinéraires des 4 méthodes (planificateur) et ruban GPS
      map.addSource('plans', { type: 'geojson', data: fc([]) })
      map.addLayer({ id: 'plans-glow', type: 'line', source: 'plans', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': ['get', 'color'] as never, 'line-width': ['*', ['get', 'w'], 3.2] as never, 'line-blur': 6, 'line-opacity': ['*', ['get', 'o'], 0.45] as never } })
      map.addLayer({ id: 'plans', type: 'line', source: 'plans', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': ['get', 'color'] as never, 'line-width': ['get', 'w'] as never, 'line-opacity': ['get', 'o'] as never, 'line-offset': ['get', 'off'] as never } })
      map.addSource('gps-route', { type: 'geojson', data: fc([]) })
      map.addSource('gps-plan', { type: 'geojson', data: fc([]) })
      map.addLayer({ id: 'gps-plan', type: 'line', source: 'gps-plan', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': '#ffffff', 'line-width': zoomW(1.5, 3, 6), 'line-opacity': 0.55, 'line-dasharray': [1.2, 1.6] } })
      map.addLayer({ id: 'gps-glow', type: 'line', source: 'gps-route', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': MAP_COLORS.route, 'line-width': zoomW(10, 22, 46), 'line-blur': zoomW(6, 12, 22), 'line-opacity': 0.55 } })
      map.addLayer({ id: 'gps-core', type: 'line', source: 'gps-route', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': MAP_COLORS.routeCore, 'line-width': zoomW(3.5, 7, 15) } })
      map.addLayer({ id: 'gps-center', type: 'line', source: 'gps-route', layout: { 'line-cap': 'round', 'line-join': 'round' }, paint: { 'line-color': MAP_COLORS.routeCenter, 'line-width': zoomW(0.8, 1.6, 3.5), 'line-opacity': 0.9 } })

      // véhicules SUMO
      map.addSource('veh', { type: 'geojson', data: fc([]) })
      map.addLayer({ id: 'veh', type: 'circle', source: 'veh', paint: {
        'circle-radius': zoomW(1.5, 3, 6.5), 'circle-color': ['case', ['==', ['get', 'c'], 1], MAP_COLORS.vehCtrl, MAP_COLORS.vehBg] as never,
        'circle-stroke-color': '#0b0818', 'circle-stroke-width': zoomW(0.4, 0.8, 1.5), 'circle-pitch-alignment': 'map',
      } })

      // feux tricolores (état SUMO par tronçon entrant)
      map.addSource('tls', { type: 'geojson', data: fc([]) })
      const tlsColor = ['match', ['get', 's'], 0, MAP_COLORS.tls[0], 1, MAP_COLORS.tls[1], 2, MAP_COLORS.tls[2], MAP_COLORS.tlsOff] as never
      map.addLayer({ id: 'tls-glow', type: 'circle', source: 'tls', filter: ['>=', ['get', 's'], 0], paint: { 'circle-radius': zoomW(5, 10, 22), 'circle-color': tlsColor, 'circle-blur': 1, 'circle-opacity': 0.55 } })
      map.addLayer({ id: 'tls', type: 'circle', source: 'tls', paint: { 'circle-radius': zoomW(2, 3.8, 8), 'circle-color': tlsColor, 'circle-stroke-color': '#0b0818', 'circle-stroke-width': zoomW(0.8, 1.4, 2.5) } })

      // intersections cliquables (planificateur A → B)
      map.addSource('nodes', { type: 'geojson', data: fc(geo.nodes.map((p, i) => point(p, { n: i }, i))) })
      map.addLayer({ id: 'nodes', type: 'circle', source: 'nodes', paint: {
        // ~860 intersections : petits points de loin, cliquables de près
        // MapLibre : ["zoom"] doit être l'entrée d'un interpolate de premier niveau → le survol est testé à chaque palier
        'circle-radius': ['interpolate', ['linear'], ['zoom'],
          14, ['case', ['boolean', ['feature-state', 'hover'], false], 6, 1.8],
          16, ['case', ['boolean', ['feature-state', 'hover'], false], 8, 3.2],
          18, ['case', ['boolean', ['feature-state', 'hover'], false], 10, 5.5]] as never,
        'circle-color': '#ffffff', 'circle-opacity': ['interpolate', ['linear'], ['zoom'], 14, 0.55, 16.5, 0.95] as never, 'circle-stroke-color': MAP_COLORS.route,
        'circle-stroke-width': ['interpolate', ['linear'], ['zoom'],
          14, ['case', ['boolean', ['feature-state', 'hover'], false], 2.5, 0],
          16, ['case', ['boolean', ['feature-state', 'hover'], false], 3, 0.8],
          18, ['case', ['boolean', ['feature-state', 'hover'], false], 3, 1.4]] as never,
        'circle-pitch-alignment': 'map',
      } })

      // étiquettes de lieux (HTML : pas de serveur de polices nécessaire)
      geo.labels.slice(0, 3).forEach(l => {
        new maplibregl.Marker({ element: el(`<span>${l.name}</span>`, `map-label map-label--${l.kind}`), anchor: 'center' }).setLngLat([l.lon, l.lat]).addTo(map)
      })

      // les 2 sens d'une rue se superposent sous le curseur : on garde celui du côté cliqué (circulation à droite)
      const gms = buildGeoms(geo)
      const directed = (e: number, pt: { x: number; y: number }) => {
        const P = gms[e].pts.map(p => map.project(p))
        let best = Infinity, side = 1
        for (let i = 1; i < P.length; i++) {
          const a = P[i - 1], b = P[i], dx = b.x - a.x, dy = b.y - a.y, L2 = dx * dx + dy * dy || 1
          const t = Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / L2))
          const d = Math.hypot(pt.x - a.x - t * dx, pt.y - a.y - t * dy)
          if (d < best) { best = d; side = dx * (pt.y - a.y) - dy * (pt.x - a.x) }
        }
        const rev = network.edges[e].reverse
        return side >= 0 || rev < 0 ? e : rev
      }

      // interactions
      const popup = new maplibregl.Popup({ closeButton: false, closeOnClick: false, className: 'map-tip', offset: 12 })
      let hoverEdge: number | null = null, hoverNode: number | null = null
      const setHover = (src: string, id: number | null, prev: number | null) => {
        if (prev != null) map.setFeatureState({ source: src, id: prev }, { hover: false })
        if (id != null) map.setFeatureState({ source: src, id }, { hover: true })
      }
      map.on('mousemove', 'net-hit', ev => {
        if (cb.current.mode !== 'incident') return
        const e = directed(Number(ev.features?.[0]?.properties?.e), ev.point)
        if (e !== hoverEdge) { setHover('net', e, hoverEdge); hoverEdge = e; map.setFilter('net-hover', ['==', ['id'], e]) }
        map.getCanvas().style.cursor = 'pointer'
        const ed = network.edges[e], fr = cb.current.frame
        const r = fr ? (cb.current.overlay === 'pred' ? fr.pred[e] : fr.now[e]) : null
        popup.setLngLat(ev.lngLat).setHTML(`<b>${geo.edge_names[e] ?? 'Rue sans nom'}</b><br>${ed.id} · ${ed.lanes} voie${ed.lanes > 1 ? 's' : ''} · ${Math.round(ed.vf * 3.6)} km/h${r != null ? `<br>temps ×${r.toFixed(2)} ${cb.current.overlay === 'pred' ? '(prédit +60 s)' : ''}` : ''}<br><i>clic : accident dans ce sens (${headingName(gms[e])})</i>`).addTo(map)
      })
      map.on('mouseleave', 'net-hit', () => { setHover('net', null, hoverEdge); hoverEdge = null; map.setFilter('net-hover', ['==', ['id'], -1]); map.getCanvas().style.cursor = ''; popup.remove() })
      map.on('mousemove', 'nodes', ev => {
        if (cb.current.mode !== 'route') return
        const n = Number(ev.features?.[0]?.properties?.n)
        if (n !== hoverNode) { setHover('nodes', n, hoverNode); hoverNode = n }
        map.getCanvas().style.cursor = 'pointer'
        popup.setLngLat(geo.nodes[n]).setHTML(`<b>${nodeName(network, n)}</b><br>intersection n° ${n}${network.tls_nodes.includes(n) ? ' · feux' : ''}`).addTo(map)
      })
      map.on('mouseleave', 'nodes', () => { setHover('nodes', null, hoverNode); hoverNode = null; map.getCanvas().style.cursor = ''; popup.remove() })
      map.on('click', 'nodes', ev => { if (cb.current.mode === 'route') cb.current.onNodeClick(Number(ev.features?.[0]?.properties?.n)) })
      map.on('click', 'net-hit', ev => { if (cb.current.mode === 'incident') cb.current.onEdgeClick(directed(Number(ev.features?.[0]?.properties?.e), ev.point)) })
      map.on('dragstart', () => { if (followRef.current) cb.current.onFollowChange(false) })

      loaded.current = true
      map.fire('nr:ready')
    })

    // voiture GPS : interpolation fluide entre les images (10 / s) et caméra de poursuite
    let raf = 0
    const tick = () => {
      const tgt = carTarget.current, car = markers.current.car
      if (tgt && car) {
        const cur = carShown.current ?? tgt
        const k = 0.18
        const dh = ((tgt.hdg - cur.hdg + 540) % 360) - 180
        const next = { p: [cur.p[0] + (tgt.p[0] - cur.p[0]) * k, cur.p[1] + (tgt.p[1] - cur.p[1]) * k] as LngLat, hdg: (cur.hdg + dh * 0.12 + 360) % 360 }
        carShown.current = next
        car.setLngLat(next.p).setRotation(next.hdg)
        if (followRef.current && followZoom.current) {
          followZoom.current = false
          map.easeTo({ center: next.p, zoom: 17.2, pitch: 62, bearing: next.hdg, duration: 1200 })
        } else if (followRef.current && !map.isMoving()) map.jumpTo({ center: next.p, bearing: next.hdg })
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    const ro = new ResizeObserver(() => map.resize())
    ro.observe(box.current!)
    return () => { cancelAnimationFrame(raf); ro.disconnect(); map.remove(); mapRef.current = null; loaded.current = false }
  }, [geo, network])

  // exécute `fn` dès que le style est prêt
  const whenReady = (fn: (m: MLMap) => void) => {
    const m = mapRef.current
    if (!m) return
    if (loaded.current) fn(m)
    else m.once('nr:ready' as never, () => fn(m))
  }

  // ------------------------------------------------------------------ trafic, véhicules, feux
  useEffect(() => {
    whenReady(map => {
      const vals = frame ? (overlay === 'pred' ? frame.pred : frame.now) : null
      // ~2 300 tronçons : on ne met à jour que ceux dont la valeur a changé
      const last = lastR.current
      for (let e = 0; e < network.edges.length; e++) {
        const r = vals ? vals[e] : -1
        if (last[e] !== r) { last[e] = r; map.setFeatureState({ source: 'net', id: e }, { r }) }
      }
      const feats: Feature[] = []
      if (frame) {
        for (let i = 0; i < frame.veh.length; i += 3) {
          const e = frame.veh[i], g = geoms[e]
          if (g) feats.push(point(pointAt(g, frame.veh[i + 1] / 1000, 2.6).p, { c: frame.veh[i + 2] }))
        }
      }
      ;(map.getSource('veh') as GeoJSONSource).setData(fc(feats))
      const st = new Map<number, number>()
      if (frame?.tls) for (let i = 0; i < frame.tls.length; i += 2) st.set(frame.tls[i], frame.tls[i + 1])
      const tf = tlsEdges.map(e => {
        const g: EdgeGeom = geoms[e]
        return point(pointAt(g, Math.max(0, 1 - 11 / g.len), 5.5).p, { s: st.has(e) ? st.get(e)! : -1, e })
      })
      ;(map.getSource('tls') as GeoJSONSource).setData(fc(tf))
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frame, overlay, geoms, tlsEdges, network])

  // ------------------------------------------------------------------ accidents
  useEffect(() => {
    whenReady(map => {
      markers.current.inc.forEach(m => m.remove())
      markers.current.inc = (frame?.incidents ?? []).map(inc =>
        new maplibregl.Marker({ element: el(inc.severity === 'block' ? WARN_BLOCK : WARN, 'map-incident'), anchor: 'center' }).setLngLat(pointAt(geoms[inc.edge], 0.5, 5).p).addTo(map))
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frame?.incidents?.map(i => `${i.edge}${i.severity}`).join(','), geoms])

  // ------------------------------------------------------------------ itinéraires du planificateur
  useEffect(() => {
    whenReady(map => {
      const feats: Feature[] = []
      if (routes && !gpsActive) {
        const ms = (Object.keys(routes) as Method[])
        ms.forEach((m, k) => {
          const on = !focusMethod || focusMethod === m
          feats.push(line(routeLine(geoms, routes[m]!), { color: METHOD_META[m].color, w: on ? 5 : 3, o: on ? 1 : 0.35, off: (k - (ms.length - 1) / 2) * 4.5 }))
        })
        // la méthode mise en avant est dessinée en dernier (au-dessus)
        feats.sort((a, b) => (a.properties!.o as number) - (b.properties!.o as number))
      }
      ;(map.getSource('plans') as GeoJSONSource).setData(fc(feats))
      map.setLayoutProperty('nodes', 'visibility', mode === 'route' && !gpsActive ? 'visible' : 'none')
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routes, focusMethod, geoms, gpsActive, mode])

  // ------------------------------------------------------------------ marqueurs A / B
  useEffect(() => {
    whenReady(map => {
      const M = markers.current
      M.a?.remove(); M.b?.remove(); M.a = M.b = undefined
      if (origin != null && !gpsActive) M.a = new maplibregl.Marker({ element: el('<div class="map-pin__in"><span>A</span></div>', 'map-pin map-pin--a'), anchor: 'bottom' }).setLngLat(geo.nodes[origin]).addTo(map)
      if (destination != null && !gpsActive) M.b = new maplibregl.Marker({ element: el('<div class="map-pin__in"><span>B</span></div>', 'map-pin map-pin--b'), anchor: 'bottom' }).setLngLat(geo.nodes[destination]).addTo(map)
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [origin, destination, gpsActive, geo])

  // ------------------------------------------------------------------ voiture GPS + ruban d'itinéraire
  useEffect(() => {
    whenReady(map => {
      const M = markers.current
      if (!gps) {
        M.car?.remove(); M.dest?.remove(); M.car = M.dest = undefined; M.gpsId = undefined
        carTarget.current = carShown.current = null
        ;(map.getSource('gps-route') as GeoJSONSource).setData(fc([]))
        ;(map.getSource('gps-plan') as GeoJSONSource).setData(fc([]))
        return
      }
      if (M.gpsId !== gps.id) {                 // nouveau trajet : on repart de zéro
        M.car?.remove(); M.dest?.remove(); M.car = M.dest = undefined
        carTarget.current = carShown.current = null
        M.gpsId = gps.id
      }
      if (!M.dest) M.dest = new maplibregl.Marker({ element: el('<span></span>', 'map-dest'), anchor: 'center' }).setLngLat(geo.nodes[gps.to]).addTo(map)
      let edges: number[], frac = 0
      if (gps.state === 'driving' && gps.route?.length && gps.edge != null) { edges = gps.route; frac = gps.frac ?? 0 }
      else if (gps.state === 'arrived') edges = []
      else edges = gps.plan.edges
      ;(map.getSource('gps-route') as GeoJSONSource).setData(fc(edges.length ? [line(routeLine(geoms, edges, frac))] : []))
      // partie abandonnée de l'itinéraire initial (après un recalcul)
      const left = gps.reroutes?.length && gps.state !== 'arrived' ? gps.plan.edges.filter(x => !gps.trail.includes(x) && !edges.includes(x)) : []
      ;(map.getSource('gps-plan') as GeoJSONSource).setData(fc(left.map(x => line(geoms[x].pts))))
      const e0 = gps.state === 'driving' && gps.edge != null ? gps.edge : gps.state === 'arrived' ? gps.trail[gps.trail.length - 1] : gps.plan.edges[0]
      const pos = pointAt(geoms[e0], gps.state === 'driving' ? gps.frac ?? 0 : gps.state === 'arrived' ? 1 : 0, 2.6)
      carTarget.current = pos
      if (!M.car) {
        M.car = new maplibregl.Marker({ element: el(ARROW, 'map-car'), anchor: 'center', rotationAlignment: 'map', pitchAlignment: 'map' }).setLngLat(pos.p).setRotation(pos.hdg).addTo(map)
        carShown.current = pos
      }
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gps, geoms, geo])

  // ------------------------------------------------------------------ caméra
  useEffect(() => {
    followZoom.current = follow
  }, [follow])

  useEffect(() => {
    if (overviewKey) whenReady(map => map.easeTo({ center: geo.center, zoom: 15.15, pitch: 52, bearing: geo.bearing - 90, duration: 1200 }))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [overviewKey])

  // le conteneur MapLibre reçoit « position: relative » de la feuille de style de la bibliothèque : on l'enveloppe
  return (
    <div className="absolute inset-0">
      <div ref={box} className="h-full w-full" role="application" aria-label="Carte 3D d'Ariana Soghra : trafic simulé, feux et itinéraires" />
    </div>
  )
}

