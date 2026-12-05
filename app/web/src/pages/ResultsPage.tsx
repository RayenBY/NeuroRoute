import { useEffect, useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Activity, BarChart3, Info, Play, ShieldAlert, Split, Table2, TrendingDown, X } from 'lucide-react'
import { useApp } from '../App'
import { api, useApi, useJob, type Comparison, type Job, type Manifest, type Method } from '../lib/api'
import { METHODS, METHOD_META, fmtN, fmtPct, fmtS, minutes } from '../lib/format'
import { Badge, Button, Card, Empty, MethodDot, Progress, Slider } from '../components/ui'
import { AXIS, CHART, ChartTip, GRID, Legend } from '../components/charts'

export default function ResultsPage() {
  const { status } = useApp()
  const { data: manifest } = useApi<Manifest>(status?.bundle ? '/api/manifest' : null, [status?.bundle?.id])
  const [custom, setCustom] = useState<Comparison | null>(null)
  const [scale, setScale] = useState(1.3)
  const [seed, setSeed] = useState(42)
  const [pen, setPen] = useState(0.8)
  const [incident, setIncident] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [job, setJob] = useJob(status?.jobs.compare ?? null, j => { if (j.status === 'done' && j.result) setCustom(j.result as unknown as Comparison) })

  useEffect(() => {  // dernière comparaison terminée (après rechargement de la page)
    const j = status?.jobs.compare
    if (!custom && j?.status === 'done' && j.result) setCustom(j.result as unknown as Comparison)
  }, [status?.jobs.compare, custom])

  const cmp = custom ?? manifest?.comparison ?? null
  const fromNotebook = !custom

  const run = async () => {
    setErr(null)
    try { setJob(await api<Job>('/api/compare', { json: { scale, seed, penetration: pen, incident } })) } catch (e) { setErr((e as Error).message) }
  }

  if (!manifest && !cmp) return <div className="p-6"><Empty icon={<BarChart3 className="size-6" />} title="Aucun résultat">Le bundle de modèles (exporté par le notebook) contient les résultats de la comparaison.</Empty></div>

  return (
    <div className="mx-auto max-w-[1440px] space-y-4 p-4 lg:p-6">
      <header className="flex flex-wrap items-end gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-heading">Comparaison des méthodes de guidage</h1>
          <p className="text-sm text-muted-fg">Mêmes trajets (origines, destinations, heures de départ) pour les 4 méthodes : seule la stratégie des véhicules connectés change.</p>
        </div>
      </header>

      <Card title="Scénario" icon={<Play className="size-4" aria-hidden />} bodyClass="p-4">
        <div className="grid items-end gap-4 sm:grid-cols-2 xl:grid-cols-[1fr_1fr_auto_auto_auto]">
          <Slider id="c-scale" label="Demande" value={scale} min={0.8} max={1.6} step={0.05} onChange={setScale} format={v => `×${v.toFixed(2)}`} />
          <Slider id="c-pen" label="Véhicules connectés" value={pen} min={0.1} max={1} step={0.05} onChange={setPen} format={v => `${Math.round(v * 100)} %`} />
          <div>
            <label htmlFor="c-seed" className="mb-1 block text-[13px] font-medium">Graine</label>
            <input id="c-seed" type="number" min={0} value={seed} onChange={e => setSeed(Number(e.target.value))}
              className="h-10 w-24 rounded-lg border border-line px-2 text-right font-mono text-sm tabular" />
          </div>
          <label className="flex min-h-10 items-center gap-2 text-sm">
            <input type="checkbox" checked={incident} onChange={e => setIncident(e.target.checked)} className="size-4 accent-[var(--color-primary)]" />
            Accident sur l'accès le plus emprunté
          </label>
          <Button variant="primary" onClick={run} loading={job?.status === 'running'} disabled={status?.status !== 'ready'}
            icon={<Play className="size-4" aria-hidden />}>Simuler dans SUMO</Button>
        </div>
        {job?.status === 'running' && (
          <div className="mt-4 flex items-center gap-3">
            <div className="flex-1"><Progress value={job.progress} label="Progression de la comparaison" /></div>
            <span className="text-xs text-muted-fg">{job.message} · {Math.round(job.elapsed)} s</span>
            <Button variant="ghost" className="min-h-8 px-2" aria-label="Annuler" onClick={() => api(`/api/jobs/${job.id}/cancel`, { method: 'POST' })} icon={<X className="size-4" aria-hidden />} />
          </div>
        )}
        {(err || job?.status === 'error') && <p role="alert" className="mt-2 text-sm text-destructive">{err ?? job?.error}</p>}
        <p className="mt-3 flex items-center gap-1.5 text-xs text-muted-fg"><Info className="size-3.5" aria-hidden />
          Lance <code className="font-mono">make_policy()</code> + <code className="font-mono">SumoRun</code> du notebook dans un processus séparé (~1-2 min par méthode).
        </p>
      </Card>

      {cmp && <ComparisonView cmp={cmp} fromNotebook={fromNotebook} onReset={custom ? () => setCustom(null) : undefined} />}
      {manifest?.robustness?.length ? <Robustness manifest={manifest} /> : null}
    </div>
  )
}

function ComparisonView({ cmp, fromNotebook, onReset }: { cmp: Comparison; fromNotebook: boolean; onReset?: () => void }) {
  const ms = METHODS.filter(m => cmp.methods[m])
  const bars = ms.map(m => ({ m, name: METHOD_META[m].short, mean: cmp.methods[m].metrics.mean_tt, p95: cmp.methods[m].metrics.p95_tt, color: METHOD_META[m].color }))
  const series = useMemo(() => {
    const base = cmp.methods[ms[0]].series.t
    return base.map((t, i) => {
      const row: Record<string, number> = { t }
      ms.forEach(m => { const s = cmp.methods[m].series; row[`a_${m}`] = s.active[i]; row[`s_${m}`] = s.speed[i] })
      return row
    })
  }, [cmp, ms])
  const rl = cmp.methods.rl?.metrics.mean_tt
  const best = ms.reduce((a, b) => (cmp.methods[b].metrics.mean_tt < cmp.methods[a].metrics.mean_tt ? b : a))

  return (
    <>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <Badge tone={fromNotebook ? 'info' : 'good'}>{fromNotebook ? 'Résultats exportés par le notebook' : 'Comparaison relancée depuis l’application'}</Badge>
        <span className="text-muted-fg">demande ×{cmp.scale} · graine {cmp.seed} · {Math.round(cmp.penetration * 100)} % connectés{cmp.incident ? ' · accident sur un accès au pôle' : ''}{cmp.created ? ` · ${cmp.created}` : ''}</span>
        {onReset && <Button variant="ghost" className="min-h-8" onClick={onReset}>Revenir aux résultats du notebook</Button>}
      </div>

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {ms.map(m => {
          const v = cmp.methods[m].metrics.mean_tt
          const gain = m !== 'rl' && rl ? 100 * (1 - rl / v) : null
          return (
            <div key={m} className="rounded-xl border border-line bg-surface p-4" style={{ borderTopWidth: 4, borderTopColor: METHOD_META[m].color }}>
              <div className="flex items-center gap-2 text-sm font-medium"><MethodDot color={METHOD_META[m].color} />{METHOD_META[m].short}
                {m === best && <Badge tone="good" className="ml-auto">meilleur</Badge>}</div>
              <div className="mt-2 font-mono text-3xl font-medium text-fg tabular">{fmtN(v)}<span className="ml-1 text-base text-muted-fg">s</span></div>
              <div className="text-xs text-muted-fg">temps de trajet moyen</div>
              {gain != null && (
                <div className={`mt-2 flex items-center gap-1 text-xs ${gain >= 0 ? 'text-good' : 'text-destructive'}`}>
                  <TrendingDown className="size-3.5" aria-hidden />ANN + RL : {gain >= 0 ? '−' : '+'}{Math.abs(gain).toFixed(1)} %
                </div>
              )}
              {m === 'rl' && <div className="mt-2 text-xs text-primary">notre approche</div>}
            </div>
          )
        })}
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Temps de trajet (tous véhicules)" icon={<BarChart3 className="size-4" aria-hidden />}>
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={bars} margin={{ top: 22, right: 8, left: -6, bottom: 0 }} barCategoryGap="28%">
                <CartesianGrid {...GRID} />
                <XAxis dataKey="name" {...AXIS} />
                <YAxis {...AXIS} unit=" s" width={56} />
                <Tooltip cursor={{ fill: CHART.cursor }} content={<ChartTip valueFmt={v => `${v.toFixed(0)} s`} />} />
                <Bar dataKey="mean" name="temps moyen" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {bars.map(b => <Cell key={b.m} fill={b.color} />)}
                  <LabelList dataKey="mean" position="top" formatter={(v: unknown) => `${Number(v).toFixed(0)} s`} style={{ fill: CHART.ink, fontSize: 12, fontFamily: 'Fira Code' }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Répartition entre les 3 accès au pôle ESPRIT" icon={<Split className="size-4" aria-hidden />}>
          <BridgeSplit cmp={cmp} ms={ms} />
        </Card>
        <Card title="Véhicules sur le réseau (congestion)" icon={<Activity className="size-4" aria-hidden />}>
          <Legend items={ms.map(m => ({ label: METHOD_META[m].short, color: METHOD_META[m].color }))} />
          <div className="h-64">
            <ResponsiveContainer>
              <LineChart data={series} margin={{ top: 6, right: 8, left: -6, bottom: 0 }}>
                <CartesianGrid {...GRID} />
                <XAxis dataKey="t" type="number" domain={[0, 'dataMax']} tickFormatter={minutes} {...AXIS} />
                <YAxis {...AXIS} width={50} />
                <Tooltip content={<ChartTip labelFmt={l => minutes(Number(l))} />} />
                {ms.map(m => <Line key={m} dataKey={`a_${m}`} name={METHOD_META[m].short} stroke={METHOD_META[m].color} strokeWidth={2} dot={false} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Vitesse moyenne / vitesse libre" icon={<Activity className="size-4" aria-hidden />}>
          <Legend items={ms.map(m => ({ label: METHOD_META[m].short, color: METHOD_META[m].color }))} />
          <div className="h-64">
            <ResponsiveContainer>
              <LineChart data={series} margin={{ top: 6, right: 8, left: -6, bottom: 0 }}>
                <CartesianGrid {...GRID} />
                <XAxis dataKey="t" type="number" domain={[0, 'dataMax']} tickFormatter={minutes} {...AXIS} />
                <YAxis domain={[0, 1]} tickFormatter={v => `${Math.round(v * 100)}%`} {...AXIS} width={50} />
                <Tooltip content={<ChartTip labelFmt={l => minutes(Number(l))} valueFmt={v => `${Math.round(v * 100)} %`} />} />
                {ms.map(m => <Line key={m} dataKey={`s_${m}`} name={METHOD_META[m].short} stroke={METHOD_META[m].color} strokeWidth={2} dot={false} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card title="Tableau détaillé" icon={<Table2 className="size-4" aria-hidden />} bodyClass="p-0 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-muted/50 text-xs text-muted-fg">
            <tr>{['Méthode', 'Moyenne', 'Médiane', '95ᵉ centile', 'Connectés', 'Fond', 'Véh·h', 'Blocages', 'Non arrivés', 'Gini charge'].map((h, i) =>
              <th key={h} scope="col" className={`px-4 py-2.5 font-semibold ${i ? 'text-right' : 'text-left'}`}>{h}</th>)}</tr>
          </thead>
          <tbody>
            {ms.map(m => {
              const x = cmp.methods[m].metrics
              const cells = [x.mean_tt, x.median_tt, x.p95_tt, x.ctrl_mean_tt, x.bg_mean_tt]
              return (
                <tr key={m} className="border-t border-line hover:bg-muted/30">
                  <th scope="row" className="px-4 py-2.5 text-left font-medium"><span className="flex items-center gap-2"><MethodDot color={METHOD_META[m].color} />{cmp.methods[m].label}</span></th>
                  {cells.map((v, i) => <td key={i} className={`px-4 py-2.5 text-right font-mono tabular ${m === best && i === 0 ? 'font-semibold text-good' : ''}`}>{fmtS(v)}</td>)}
                  <td className="px-4 py-2.5 text-right font-mono tabular">{fmtN(x.veh_hours, 1)}</td>
                  <td className="px-4 py-2.5 text-right font-mono tabular">{fmtN(x.teleports)}</td>
                  <td className="px-4 py-2.5 text-right font-mono tabular">{fmtN(x.unfinished)}</td>
                  <td className="px-4 py-2.5 text-right font-mono tabular">{fmtN(x.gini_load, 3)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </Card>
    </>
  )
}

const GATES = [
  { k: 'accès nord', c: '#9887ef' }, { k: "rond-point de l'avenue", c: '#e24d8b' }, { k: 'rue Newton', c: '#0aac23' },
]

function BridgeSplit({ cmp, ms }: { cmp: Comparison; ms: Method[] }) {
  return (
    <div>
      <Legend items={GATES.map(b => ({ label: b.k, color: b.c }))} />
      <div className="space-y-3">
        {ms.map(m => {
          const sh = cmp.methods[m].gates ?? {}
          return (
            <div key={m}>
              <div className="mb-1 flex items-center gap-2 text-xs font-medium"><MethodDot color={METHOD_META[m].color} />{METHOD_META[m].short}</div>
              <div className="flex h-7 gap-[2px] overflow-hidden rounded-md">
                {GATES.map(b => (
                  <div key={b.k} title={`${b.k} : ${fmtPct(sh[b.k])}`} style={{ width: `${sh[b.k] ?? 0}%`, background: b.c }} />
                ))}
              </div>
              <div className="mt-0.5 flex gap-3 font-mono text-[11.5px] text-muted-fg tabular">
                {GATES.map(b => <span key={b.k}>{b.k} {fmtPct(sh[b.k], 0)}</span>)}
              </div>
            </div>
          )
        })}
      </div>
      <p className="mt-3 text-xs text-muted-fg">Part des véhicules entrés dans le pôle ESPRIT / Technopole par chacun de ses 3 accès. Le GPS statique envoie presque tout le monde par l'accès le plus court à vide ; les méthodes dynamiques répartissent le flux.</p>
    </div>
  )
}

function Robustness({ manifest }: { manifest: Manifest }) {
  const rows = manifest.robustness
  return (
    <Card title="Robustesse (exportée par le notebook)" icon={<ShieldAlert className="size-4" aria-hidden />} bodyClass="p-0 overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="bg-muted/50 text-xs text-muted-fg">
          <tr><th scope="col" className="px-4 py-2.5 text-left font-semibold">Scénario (graine 99)</th>
            {METHODS.map(m => <th key={m} scope="col" className="px-4 py-2.5 text-right font-semibold"><span className="inline-flex items-center gap-1.5"><MethodDot color={METHOD_META[m].color} />{METHOD_META[m].short}</span></th>)}</tr>
        </thead>
        <tbody>
          {rows.map(r => {
            const best = METHODS.reduce((a, b) => (r[b] < r[a] ? b : a))
            return (
              <tr key={r.scenario} className="border-t border-line">
                <th scope="row" className="px-4 py-2.5 text-left font-medium">{r.scenario}</th>
                {METHODS.map(m => <td key={m} className={`px-4 py-2.5 text-right font-mono tabular ${m === best ? 'font-semibold text-good' : ''}`}>{fmtS(r[m])}</td>)}
              </tr>
            )
          })}
        </tbody>
      </table>
    </Card>
  )
}
