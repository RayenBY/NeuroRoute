import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import clsx from 'clsx'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import {
  AlertTriangle, ArrowUp, ArrowUpLeft, ArrowUpRight, Car, Clock, CornerUpLeft, CornerUpRight, Crosshair, Flag, Gauge,
  LocateFixed, Maximize2, Navigation, Pause, Play, RefreshCw, Square, Timer, Undo2, Users, X, Zap,
} from 'lucide-react'
import { useApp } from '../App'
import { api, type Gps, type Method, type Network, type RouteResponse } from '../lib/api'
import { useLive } from '../lib/useLive'
import { METHODS, METHOD_META, TRAFFIC_LEGEND, clock, fmtDur, fmtKm, fmtN, fmtS, minutes } from '../lib/format'
import { edgeName, nodeName, turnBetween, TURN_LABEL, type Turn } from '../lib/geo'
import GeoMap, { MAP_COLORS, type MapMode, type Overlay } from '../components/GeoMap'
import { Badge, Button, Card, MethodDot, Segmented, Slider, Stat } from '../components/ui'
import { AXIS, CHART, ChartTip, GRID } from '../components/charts'

const STATE_LABEL: Record<string, { l: string; tone: 'good' | 'warn' | 'neutral' | 'bad' | 'info' }> = {
  idle: { l: 'Aucune simulation', tone: 'neutral' }, starting: { l: 'Démarrage de SUMO…', tone: 'info' },
  running: { l: 'En cours', tone: 'good' }, paused: { l: 'En pause', tone: 'warn' }, finished: { l: 'Terminée', tone: 'info' },
  stopped: { l: 'Arrêtée', tone: 'neutral' }, error: { l: 'Erreur', tone: 'bad' },
}

const TURN_ICON: Record<Turn, typeof ArrowUp> = {
  straight: ArrowUp, left: CornerUpLeft, right: CornerUpRight, 'sharp-left': ArrowUpLeft, 'sharp-right': ArrowUpRight,
  uturn: Undo2, arrive: Flag,
}

/** prochaine manœuvre (on saute les « tout droit ») à partir de l'état GPS du serveur */
function nextManeuver(net: Network, g: Gps) {
  const route = g.route ?? g.plan.edges
  const frac = g.state === 'driving' ? g.frac ?? 0 : 0
  let d = 0
  for (let i = 0; i < route.length; i++) {
    d += (i === 0 ? 1 - frac : 1) * net.edges[route[i]].len
    const turn = turnBetween(net, route[i], route[i + 1])
    if (turn !== 'straight') return { turn, dist: d, street: turn === 'arrive' ? nodeName(net, g.to) : edgeName(net, route[i + 1]) }
  }
  return { turn: 'arrive' as Turn, dist: d, street: nodeName(net, g.to) }
}

export default function LivePage() {
  const { network, status } = useApp()
  const { frame, snap, history, connected } = useLive()
  const [method, setMethod] = useState<Method>('rl')
  const [scale, setScale] = useState(1.3)
  const [pen, setPen] = useState(0.8)
  const [seed, setSeed] = useState(42)
  const [speed, setSpeed] = useState(8)
  const [mode, setMode] = useState<MapMode>('route')
  const [overlay, setOverlay] = useState<Overlay>('now')
  const [a, setA] = useState<number | null>(null)
  const [b, setB] = useState<number | null>(null)
  const [plan, setPlan] = useState<RouteResponse | null>(null)
  const [focus, setFocus] = useState<Method | null>(null)
  const [busy, setBusy] = useState(false)
  const [driving, setDriving] = useState(false)
  const [follow, setFollow] = useState(false)
  const [overviewKey, setOverviewKey] = useState(0)
  const [err, setErr] = useState<string | null>(null)
  const [toast, setToast] = useState<string | null>(null)
  const [severity, setSeverity] = useState<'block' | 'slow'>('block')
  const [report, setReport] = useState(true)

  const state = snap?.state ?? 'idle'
  const running = state === 'running' || state === 'paused' || state === 'starting'
  const canRun = status?.status === 'ready'
  const gps = frame?.gps ?? null

  const start = async () => {
    setBusy(true); setErr(null)
    try { await api('/api/live/start', { json: { method, scale, penetration: pen, seed, speed } }) } catch (e) { setErr((e as Error).message) }
    setBusy(false)
  }
  const control = (action: string, extra?: object) => api('/api/live/control', { json: { action, ...extra } }).catch(e => setErr(e.message))

  const fetchPlan = useCallback(async (o: number, d: number) => {
    try { setPlan(await api<RouteResponse>('/api/route', { json: { origin: o, destination: d } })); setErr(null) } catch (e) { setErr((e as Error).message) }
  }, [])
  useEffect(() => { if (a != null && b != null) fetchPlan(a, b) }, [a, b, fetchPlan])
  useEffect(() => {          // itinéraires recalculés sur le trafic en direct
    if (a == null || b == null || state !== 'running' || gps) return
    const h = setInterval(() => fetchPlan(a, b), 5000)
    return () => clearInterval(h)
  }, [a, b, state, fetchPlan, gps])

  useEffect(() => { if (!toast) return; const h = setTimeout(() => setToast(null), 3500); return () => clearTimeout(h) }, [toast])
  useEffect(() => { if (gps?.state === 'arrived') setFollow(false) }, [gps?.state])
  const nReroutes = gps?.reroutes?.length ?? 0
  useEffect(() => {          // la politique vient de changer l'itinéraire de la voiture GPS
    const r = gps?.reroutes?.[nReroutes - 1]
    if (!r || !network) return
    const av = r.avoided.map(x => network.geo?.edge_names[x]).find(Boolean)
    setToast(`Itinéraire recalculé par ${METHOD_META[gps!.method].short}${av ? ` : évite ${av}` : r.avoided.length ? ` : évite ${r.avoided.length} tronçon${r.avoided.length > 1 ? 's' : ''}` : ''}`)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nReroutes, gps?.id])

  const onNode = (n: number) => {
    if (gps?.state === 'arrived' && a === gps.from && b === gps.to) { setA(n); setB(null); setPlan(null); return }
    if (a == null || (a != null && b != null)) { setA(n); setB(null); setPlan(null) }
    else if (n !== a) setB(n)
  }
  const onEdge = async (e: number) => {
    if (!running) { setErr('Lancez une simulation pour déclarer un accident.'); return }
    try {
      await api('/api/live/incident', { json: { edge: e, duration: 600, severity, report } })
      setToast(`${severity === 'block' ? 'Route bloquée' : 'Ralentissement'} ${network?.geo?.edge_names[e] ? `rue ${network.geo.edge_names[e]}` : `sur ${network?.edges[e].id}`} pendant 10 min${report ? ', signalé aux GPS' : ''}`)
    } catch (x) { setErr((x as Error).message) }
  }
  const startGps = async () => {
    if (a == null || b == null) return
    setDriving(true); setErr(null)
    try { await api('/api/live/drive', { json: { origin: a, destination: b } }); setFollow(true) } catch (e) { setErr((e as Error).message) }
    setDriving(false)
  }
  const stopGps = async () => {
    setFollow(false)
    try { await api('/api/live/drive', { method: 'DELETE' }) } catch (e) { setErr((e as Error).message) }
    setOverviewKey(k => k + 1)
  }

  const routes = useMemo(() => {
    if (!plan) return undefined
    const r: Partial<Record<Method, number[]>> = {}
    METHODS.forEach(m => { const p = plan.routes[m]; if (p) r[m] = p.edges })
    return r
  }, [plan])

  const best = plan ? METHODS.reduce<Method | null>((acc, m) => {
    const p = plan.routes[m]; if (!p) return acc
    return acc == null || p.eta_pred_s < (plan.routes[acc]?.eta_pred_s ?? Infinity) ? m : acc
  }, null) : null

  const k = frame?.kpi
  const runMethod = (snap?.params.method ?? method) as Method
  const st = STATE_LABEL[state] ?? STATE_LABEL.idle
  const man = network && gps && gps.state !== 'arrived' ? nextManeuver(network, gps) : null
  const tlsCount = frame?.tls ? frame.tls.length / 2 : 0

  return (
    <div className="grid min-h-full grid-cols-1 gap-3 p-3 xl:h-full xl:grid-cols-[290px_minmax(0,1fr)_350px]">
      {/* ------------------------------------------------ contrôles */}
      <div className="flex flex-col gap-3 xl:overflow-y-auto">
        <Card title="Scénario" icon={<Car className="size-4" aria-hidden />}>
          <fieldset className="space-y-1.5">
            <legend className="mb-1.5 text-[13px] font-medium">Guidage des véhicules connectés</legend>
            {METHODS.map(m => (
              <label key={m} className={clsx('flex items-start gap-2.5 rounded-lg border px-2.5 py-2 transition-colors duration-200',
                method === m ? 'border-primary/70 bg-primary/8' : 'border-line hover:border-secondary')}>
                <input type="radio" name="method" className="mt-1 accent-[var(--color-primary)]" checked={method === m} onChange={() => setMethod(m)} />
                <span>
                  <span className="flex items-center gap-1.5 text-sm font-medium"><MethodDot color={METHOD_META[m].color} />{METHOD_META[m].short}
                    {m === 'rl' && <Badge tone="info" className="ml-1">notre approche</Badge>}</span>
                  <span className="block text-xs leading-snug text-muted-fg">{METHOD_META[m].desc}</span>
                </span>
              </label>
            ))}
          </fieldset>
          <div className="mt-4 space-y-3.5">
            <Slider id="scale" label="Demande de trafic" value={scale} min={0.8} max={1.6} step={0.05} onChange={setScale}
              format={v => `×${v.toFixed(2)}`} hint={running && snap?.params.scale != null && Math.abs(snap.params.scale - scale) > 1e-6
                ? `appliqué au prochain lancement (en cours : ×${snap.params.scale.toFixed(2)}) : cliquez « Relancer »`
                : '1,3 = scénario de test du notebook (heure de pointe)'} />
            <Slider id="pen" label="Véhicules connectés" value={pen} min={0.1} max={1} step={0.05} onChange={setPen}
              format={v => `${Math.round(v * 100)} %`} hint="les autres suivent un GPS statique" />
            <div className="flex items-center justify-between gap-3">
              <label htmlFor="seed" className="text-[13px] font-medium">Graine aléatoire</label>
              <input id="seed" type="number" value={seed} min={0} onChange={e => setSeed(Number(e.target.value))}
                className="h-9 w-24 rounded-lg border border-line bg-surface-2 px-2 text-right font-mono text-sm tabular" />
            </div>
            <Slider id="speed" label="Vitesse de lecture" value={speed} min={1} max={80} step={1}
              onChange={v => { setSpeed(v); if (running) control('speed', { speed: v }) }} format={v => `×${v}`}
              hint="×1 à ×10 pour suivre la voiture GPS et les feux" />
          </div>
          <div className="mt-4 flex gap-2">
            <Button variant="primary" className="flex-1" onClick={start} loading={busy} disabled={!canRun}
              icon={<Play className="size-4" aria-hidden />}>{running ? 'Relancer' : 'Lancer'}</Button>
            <Button aria-label={snap?.paused ? 'Reprendre' : 'Pause'} disabled={!running}
              onClick={() => control(snap?.paused ? 'resume' : 'pause')}
              icon={snap?.paused ? <Play className="size-4" aria-hidden /> : <Pause className="size-4" aria-hidden />} />
            <Button aria-label="Arrêter" disabled={!running} onClick={() => control('stop')} icon={<Square className="size-4" aria-hidden />} />
          </div>
          {err && <p role="alert" className="mt-2 text-xs text-destructive">{err}</p>}
        </Card>

        <Card title="Carte" icon={<Crosshair className="size-4" aria-hidden />}>
          <div className="space-y-3">
            <div>
              <div className="mb-1 text-[13px] font-medium">Clic sur la carte</div>
              <Segmented label="Mode d'interaction" value={mode} onChange={setMode} options={[
                { value: 'route', label: <><Flag className="size-3.5" aria-hidden />Itinéraire A→B</> },
                { value: 'incident', label: <><AlertTriangle className="size-3.5" aria-hidden />Accident</> },
              ]} />
              <p className="mt-1 text-xs text-muted-fg">{mode === 'route' ? 'Cliquez une intersection (point blanc) de départ (A) puis d’arrivée (B).' : 'Cliquez une rue, du côté du sens à bloquer (circulation à droite), pendant 10 min.'}</p>
              {mode === 'incident' && (
                <div className="mt-2 space-y-2">
                  <Segmented label="Gravité de l'accident" value={severity} onChange={setSeverity} options={[
                    { value: 'block', label: 'Route bloquée', title: 'vitesse max à 5 %' },
                    { value: 'slow', label: 'Ralentissement ÷4', title: 'accident du notebook : vitesse max ÷ 4' },
                  ]} />
                  <label className="flex items-start gap-2 text-xs text-muted-fg">
                    <input type="checkbox" className="mt-0.5 accent-[var(--color-primary)]" checked={report} onChange={e => setReport(e.target.checked)} />
                    <span><span className="font-medium text-fg">Signaler aux GPS</span> (comme Waze) : connu immédiatement par le service d'info trafic. Sinon il n'est découvert que par les mesures (toutes les 30 s) et l'ANN le prend pour un bouchon passager.</span>
                  </label>
                </div>
              )}
            </div>
            <div>
              <div className="mb-1 text-[13px] font-medium">Couleur des rues</div>
              <Segmented label="Trafic affiché" value={overlay} onChange={setOverlay} options={[
                { value: 'now', label: 'Trafic actuel' }, { value: 'pred', label: 'Prédit ANN +60 s' },
              ]} />
            </div>
            <div>
              <div className="flex h-2 overflow-hidden rounded-full" aria-hidden>{TRAFFIC_LEGEND.map(t => <span key={t.c} className="flex-1" style={{ background: t.c }} />)}</div>
              <div className="mt-1 flex justify-between text-[11px] text-muted-fg">{TRAFFIC_LEGEND.map(t => <span key={t.c}>{t.l}</span>)}</div>
              <p className="mt-1 text-[11px] text-muted-fg">temps de parcours / temps à vide</p>
              <ul className="mt-2 space-y-1 text-xs text-muted-fg">
                <li className="flex items-center gap-2"><span className="flex gap-0.5" aria-hidden>{MAP_COLORS.tls.map(c => <span key={c} className="size-2.5 rounded-full" style={{ background: c, boxShadow: `0 0 6px ${c}` }} />)}</span>feux SUMO (rouge / orange / vert){tlsCount ? ` · ${tlsCount} approches` : ''}</li>
                <li className="flex items-center gap-2"><span className="size-2.5 rounded-full" style={{ background: MAP_COLORS.vehCtrl }} aria-hidden />véhicule connecté (guidé)</li>
                <li className="flex items-center gap-2"><span className="size-2.5 rounded-full" style={{ background: MAP_COLORS.vehBg }} aria-hidden />trafic de fond (GPS statique)</li>
                <li className="flex items-center gap-2"><span className="h-1 w-4 rounded-full" style={{ background: MAP_COLORS.route, boxShadow: `0 0 6px ${MAP_COLORS.route}` }} aria-hidden />itinéraire de la voiture GPS</li>
                <li className="flex items-center gap-2"><AlertTriangle className="size-3.5 text-destructive" aria-hidden />ralentissement · <span className="inline-block size-3 rounded-full bg-destructive" aria-hidden /> route bloquée</li>
              </ul>
            </div>
          </div>
        </Card>
      </div>

      {/* ------------------------------------------------ carte */}
      <div className="relative min-h-[600px] overflow-hidden rounded-xl border border-line bg-[#100c26] xl:min-h-0">
        {network?.geo ? (
          <GeoMap network={network} frame={frame} overlay={overlay} mode={mode} routes={routes} focusMethod={focus}
            origin={a} destination={b} gps={gps} follow={follow} onFollowChange={setFollow} overviewKey={overviewKey}
            onNodeClick={onNode} onEdgeClick={onEdge} />
        ) : <div className="grid h-full place-items-center text-sm text-muted-fg">{network ? 'Géométrie du réseau indisponible' : 'Chargement du réseau…'}</div>}

        {/* HUD GPS (style jeu vidéo) */}
        {gps && network && (
          <div className="pointer-events-none absolute left-3 top-3 w-[min(330px,calc(100%-24px))] space-y-2">
            <div className="glass rounded-xl border border-white/10 px-4 pb-2 pt-1 shadow-2xl">
              {gps.state === 'arrived' ? (
                <>
                  <div className="font-display text-[44px] font-bold uppercase leading-none text-white glow-pink">Arrivé</div>
                  <div className="mt-1 text-sm text-muted-fg">trajet {fmtDur((gps.t_arr ?? 0) - (gps.t_dep ?? gps.t_req))} · {nodeName(network, gps.to)}</div>
                </>
              ) : (
                <>
                  <div className="flex items-baseline gap-1.5">
                    <span className="font-display text-[64px] font-bold leading-none text-white tabular glow-pink">{fmtKm(gps.rem_m ?? gps.plan.length_m).split(' ')[0]}</span>
                    <span className="font-display text-2xl font-semibold uppercase text-white/80">{fmtKm(gps.rem_m ?? gps.plan.length_m).split(' ')[1]}</span>
                  </div>
                  <div className="flex flex-wrap gap-x-3 text-[13px] text-white/75">
                    <span>{gps.state === 'waiting' ? 'insertion dans le trafic…' : `${Math.round((gps.speed ?? 0) * 3.6)} km/h`}</span>
                    <span>arrivée {fmtDur(gps.eta_s ?? gps.plan.eta_pred_s)}</span>
                    {nReroutes > 0 && <span className="font-semibold text-primary">recalculé ×{nReroutes}</span>}
                    {frame && <span className="font-mono tabular">{clock(frame.t + (gps.eta_s ?? gps.plan.eta_pred_s))}</span>}
                  </div>
                </>
              )}
            </div>
            {man && (
              <div className="glass flex items-center gap-3 rounded-xl border border-white/10 p-2.5 shadow-2xl">
                <div className="grid size-12 shrink-0 place-items-center rounded-lg bg-primary text-on-primary shadow-[0_0_18px_rgba(255,79,163,0.6)]">
                  {(() => { const I = TURN_ICON[man.turn]; return <I className="size-7" strokeWidth={2.6} aria-hidden /> })()}
                </div>
                <div className="min-w-0">
                  <div className="font-display text-2xl font-bold leading-none text-white tabular">{fmtKm(man.dist)}</div>
                  <div className="truncate text-sm font-medium text-white">{TURN_LABEL[man.turn]}</div>
                  <div className="truncate text-xs text-white/65">{man.street ?? 'rue sans nom'}</div>
                </div>
              </div>
            )}
          </div>
        )}

        <div className={clsx('pointer-events-none absolute right-3 top-3 flex-col items-end gap-2', gps ? 'hidden md:flex' : 'flex')}>
          <div className="glass flex items-center gap-2 rounded-lg border border-white/10 px-3 py-1.5">
            <Clock className="size-4 text-primary" aria-hidden />
            <span className="font-display text-xl font-semibold text-white tabular">{frame ? clock(frame.t) : '--:--:--'}</span>
          </div>
          <div className="glass flex items-center gap-2 rounded-lg border border-white/10 px-3 py-1.5 text-sm">
            <MethodDot color={METHOD_META[runMethod].color} />
            <span className="font-medium text-white">{METHOD_META[runMethod].short}</span>
            <Badge tone={st.tone}>{st.l}</Badge>
          </div>
          {!connected && <Badge tone="bad">flux déconnecté</Badge>}
          {overlay === 'pred' && <Badge tone="info">Couleurs = prédiction ANN +60 s</Badge>}
        </div>

        {network?.geo && (
          <div className="absolute bottom-3 left-3 flex gap-2">
            {gps && gps.state !== 'arrived' && (
              <Button variant={follow ? 'primary' : 'secondary'} className="glass min-h-9 px-3 text-xs" aria-pressed={follow}
                onClick={() => setFollow(f => !f)} icon={<LocateFixed className="size-4" aria-hidden />}>{follow ? 'Caméra embarquée' : 'Suivre la voiture'}</Button>
            )}
            <Button variant="secondary" className="glass min-h-9 px-3 text-xs" onClick={() => { setFollow(false); setOverviewKey(k => k + 1) }}
              icon={<Maximize2 className="size-4" aria-hidden />}>Vue d'ensemble</Button>
          </div>
        )}
        {toast && <div role="status" className="glass absolute bottom-16 left-1/2 -translate-x-1/2 rounded-lg border border-white/10 px-3 py-2 text-sm text-white shadow-lg">{toast}</div>}
        {state === 'error' && snap?.error && <pre className="absolute inset-x-3 bottom-16 max-h-40 overflow-auto rounded-lg border border-destructive/40 bg-[#2a0f1c] p-2 text-xs text-[#ffc2c4]">{snap.error}</pre>}
      </div>

      {/* ------------------------------------------------ GPS + indicateurs */}
      <div className="flex flex-col gap-3 xl:overflow-y-auto">
        <Card title="GPS A → B" icon={<Navigation className="size-4" aria-hidden />}
          actions={a != null && b != null && !gps && <Button variant="ghost" className="min-h-8 px-2" aria-label="Recalculer" onClick={() => fetchPlan(a, b)} icon={<RefreshCw className="size-3.5" aria-hidden />} />}>
          {gps && network && (gps.state !== 'arrived' || plan == null || (gps.from === a && gps.to === b)) ? (
            <div className="space-y-3">
              <div className="flex items-center gap-2 text-sm">
                <MethodDot color={METHOD_META[gps.method].color} />
                <span>Voiture guidée par <b className="text-heading">{METHOD_META[gps.method].short}</b></span>
                <Badge tone={gps.state === 'arrived' ? 'good' : gps.state === 'driving' ? 'info' : 'neutral'} className="ml-auto">
                  {gps.state === 'arrived' ? 'arrivée' : gps.state === 'driving' ? 'en route' : 'départ…'}</Badge>
              </div>
              <div className="text-xs text-muted-fg">{nodeName(network, gps.from)} → {nodeName(network, gps.to)}</div>
              <div className="grid grid-cols-3 gap-2">
                <Stat label="Reste" value={fmtKm(gps.state === 'arrived' ? 0 : gps.rem_m ?? gps.plan.length_m)} />
                <Stat label="ETA" value={gps.state === 'arrived' ? '–' : fmtDur(gps.eta_s ?? gps.plan.eta_pred_s)} />
                <Stat label="Vitesse" value={`${Math.round((gps.speed ?? 0) * 3.6)}`} sub="km/h" />
              </div>
              <p className="text-xs text-muted-fg">
                Prévu au départ : {fmtDur(gps.plan.eta_pred_s)} ({gps.plan.gate ?? 'hors pôle'}).
                {nReroutes > 0 && <> Itinéraire recalculé {nReroutes} fois en route (ancien tracé en pointillés).</>}
                {gps.state === 'arrived' && <> Réel : <b className="text-heading">{fmtDur((gps.t_arr ?? 0) - (gps.t_dep ?? gps.t_req))}</b>.</>}
                {' '}La voiture est un véhicule SUMO comme les autres : elle s'arrête aux feux rouges et la politique active la re-guide à chaque intersection.
              </p>
              <Button variant="danger" className="w-full" onClick={stopGps} icon={<X className="size-4" aria-hidden />}>{gps.state === 'arrived' ? 'Effacer le trajet' : 'Terminer la navigation'}</Button>
              {gps.state === 'arrived' && <p className="text-xs text-muted-fg">Cliquez deux nouvelles intersections sur la carte pour un autre trajet.</p>}
            </div>
          ) : !plan ? (
            <p className="text-sm text-muted-fg">
              {a == null ? 'Mode « Itinéraire A→B » : cliquez une intersection de départ sur la carte.' : `Départ : ${network ? nodeName(network, a) : a}. Cliquez maintenant l’arrivée (B).`}
              <span className="mt-1 block text-xs">Chaque méthode est interrogée via <code className="font-mono">plan_route()</code> du notebook, sur l'état du trafic au moment de la requête.</span>
            </p>
          ) : (
            <div className="space-y-2">
              {network && a != null && b != null && <p className="text-xs text-muted-fg">{nodeName(network, a)} → {nodeName(network, b)}</p>}
              <p className="text-xs text-muted-fg">Base : {plan.basis}{plan.t ? ` · ${clock(plan.t)}` : ''} · temps estimés avec les prédictions de l'ANN</p>
              {METHODS.map(m => {
                const r = plan.routes[m]
                if (!r) return null
                const on = focus === m
                return (
                  <button key={m} onClick={() => setFocus(on ? null : m)} aria-pressed={on}
                    className={clsx('w-full rounded-lg border px-3 py-2 text-left transition-colors duration-200',
                      on ? 'border-primary/70 bg-primary/8' : 'border-line hover:border-secondary')}
                    style={{ borderLeftWidth: 4, borderLeftColor: METHOD_META[m].color }}>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium">{METHOD_META[m].short}</span>
                      {best === m && <Badge tone="good">le plus rapide</Badge>}
                      <span className="ml-auto flex items-center gap-1 font-display text-lg font-semibold tabular"><Timer className="size-3.5 text-muted-fg" aria-hidden />{fmtS(r.eta_pred_s)}</span>
                    </div>
                    <div className="mt-0.5 flex flex-wrap gap-x-3 text-xs text-muted-fg">
                      <span>{(r.length_m / 1000).toFixed(2)} km</span>
                      <span>{r.gate ?? 'hors pôle'}</span>
                      <span>actuel {fmtS(r.eta_now_s)}</span>
                      <span>à vide {fmtS(r.freeflow_s)}</span>
                    </div>
                  </button>
                )
              })}
              <Button variant="primary" className="w-full" onClick={startGps} loading={driving} disabled={!running || state === 'starting'}
                icon={<Navigation className="size-4" aria-hidden />}>Démarrer le GPS ({METHOD_META[runMethod].short})</Button>
              {!running && <p className="text-xs text-muted-fg">Lancez une simulation pour envoyer une voiture dans le trafic.</p>}
              <Button variant="ghost" className="w-full" onClick={() => { setA(null); setB(null); setPlan(null); setFocus(null) }}>Effacer</Button>
            </div>
          )}
        </Card>

        <Card title="Indicateurs" icon={<Gauge className="size-4" aria-hidden />}>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="En circulation" value={fmtN(k?.active)} />
            <Stat label="Arrivés" value={fmtN(k?.arrived)} sub={k ? `sur ${fmtN(k.total)} trajets` : undefined} />
            <Stat label="Temps moyen" value={fmtS(k?.mean_tt)} sub="véhicules arrivés" />
            <Stat label="Temps agents" value={fmtS(k?.ctrl_mean_tt)} sub="véhicules connectés" />
            <Stat label="Tronçons saturés" value={fmtN(k?.congested)} sub="densité > 50 %" />
            <Stat label="Blocages" value={fmtN(k?.teleports)} sub="téléportations SUMO" tone={k && k.teleports > 0 ? 'bad' : undefined} />
          </div>
          {snap?.final && (
            <div className="mt-3 rounded-lg border border-good/35 bg-good/10 p-2.5 text-xs text-fg">
              Simulation terminée : temps moyen <b className="font-mono">{fmtS(snap.final.mean_tt)}</b>, 95ᵉ centile <b className="font-mono">{fmtS(snap.final.p95_tt)}</b>, {snap.final.unfinished} non arrivés.
            </div>
          )}
          <MiniChart icon={<Users className="size-3.5" aria-hidden />} title="Véhicules sur le réseau">
            <AreaChart data={history} margin={{ top: 4, right: 6, left: -18, bottom: 0 }}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="t" type="number" domain={[0, 'dataMax']} tickFormatter={minutes} {...AXIS} />
              <YAxis {...AXIS} width={44} />
              <Tooltip content={<ChartTip labelFmt={l => clock(Number(l))} />} />
              <Area type="monotone" dataKey="active" name="véhicules" stroke={CHART.violet} strokeWidth={2} fill={CHART.violet} fillOpacity={0.18} isAnimationActive={false} />
            </AreaChart>
          </MiniChart>
          <MiniChart icon={<Zap className="size-3.5" aria-hidden />} title="Vitesse moyenne / vitesse libre" h="h-24">
            <LineChart data={history} margin={{ top: 4, right: 6, left: -18, bottom: 0 }}>
              <CartesianGrid {...GRID} />
              <XAxis dataKey="t" type="number" domain={[0, 'dataMax']} tickFormatter={minutes} {...AXIS} />
              <YAxis domain={[0, 1]} {...AXIS} width={44} />
              <Tooltip content={<ChartTip labelFmt={l => clock(Number(l))} valueFmt={v => `${Math.round(v * 100)} %`} />} />
              <Line type="monotone" dataKey="speed" name="vitesse relative" stroke={CHART.amber} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </MiniChart>
        </Card>
      </div>
    </div>
  )
}

function MiniChart({ icon, title, children, h = 'h-28' }: { icon: ReactNode; title: string; children: React.ReactElement; h?: string }) {
  return (
    <div className="mt-4">
      <div className="mb-1 flex items-center gap-1.5 text-xs font-medium text-muted-fg">{icon}{title}</div>
      <div className={h}><ResponsiveContainer>{children}</ResponsiveContainer></div>
    </div>
  )
}
