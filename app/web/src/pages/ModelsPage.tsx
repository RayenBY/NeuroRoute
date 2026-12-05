import { useRef, useState } from 'react'
import clsx from 'clsx'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ArrowRight, BrainCircuit, CheckCircle2, Download, FileArchive, Network as NetIcon, NotebookText, Play, Radar, Trash2, Upload, X } from 'lucide-react'
import { useApp } from '../App'
import { api, useApi, useJob, type Bundle, type Job, type Manifest } from '../lib/api'
import { METHODS, METHOD_META, fmtS, minutes } from '../lib/format'
import { Badge, Button, Card, Empty, Progress } from '../components/ui'
import { AXIS, CHART, ChartTip, GRID, Legend } from '../components/charts'

const C_ANN = '#338ced', C_PERS = '#8f88b8', C_REAL = '#eeeaff', C_VAL = '#e76624'

export default function ModelsPage() {
  const { status, refresh } = useApp()
  const { data: m } = useApi<Manifest>(status?.bundle ? '/api/manifest' : null, [status?.bundle?.id])

  return (
    <div className="mx-auto max-w-[1440px] space-y-4 p-4 lg:p-6">
      <header>
        <h1 className="text-2xl font-semibold text-heading">Modèles</h1>
        <p className="text-sm text-muted-fg">Entraînés par le notebook <code className="font-mono">{status?.notebook.path}</code> et chargés dans l'application sous forme de bundle.</p>
      </header>
      <Pipeline m={m} />
      {m ? <>
        <div className="grid gap-4 xl:grid-cols-3">
          <AnnLoss m={m} />
          <AnnMae m={m} />
          <AnnSample m={m} />
        </div>
        <Rl m={m} />
      </> : <Card><Empty icon={<BrainCircuit className="size-6" />} title="Aucun modèle chargé">Exécutez le notebook ou importez un bundle ci-dessous.</Empty></Card>}
      <Bundles onChange={refresh} />
    </div>
  )
}

function Pipeline({ m }: { m: Manifest | null }) {
  const arch = m?.ann.architecture
  const steps = [
    { icon: Radar, t: 'SUMO (TraCI / libsumo)', d: 'Mesures toutes les 30 s par tronçon : véhicules, vitesse, densité, arrêts, temps de parcours.' },
    { icon: BrainCircuit, t: 'ANN — prédiction', d: arch ? `MLP ${arch.join(' → ')} : temps de parcours à +30 … +180 s, à partir des retards et des tronçons voisins.` : 'MLP : temps de parcours futur par tronçon.' },
    { icon: NetIcon, t: 'DQN multi-agent', d: `Réseau Q partagé (${m?.rl.features ?? 9} features) : prédictions ANN + charge planifiée par les autres agents ; coût = temps + λ·gêne (λ = ${m?.rl.lam ?? 0.5}).` },
    { icon: CheckCircle2, t: 'Itinéraires', d: 'Chaque véhicule connecté choisit son prochain tronçon à chaque intersection (setRoute).' },
  ]
  return (
    <Card title="Architecture" icon={<NetIcon className="size-4" aria-hidden />}>
      <ol className="grid gap-3 md:grid-cols-4">
        {steps.map((s, i) => (
          <li key={s.t} className="relative rounded-lg border border-line bg-bg p-3">
            <div className="flex items-center gap-2"><span className="grid size-7 place-items-center rounded-md bg-primary/10 text-primary"><s.icon className="size-4" aria-hidden /></span>
              <span className="text-sm font-semibold text-heading">{s.t}</span></div>
            <p className="mt-1.5 text-xs leading-relaxed text-muted-fg">{s.d}</p>
            {i < steps.length - 1 && <ArrowRight className="absolute -right-3 top-1/2 z-10 hidden size-4 -translate-y-1/2 rounded-full bg-surface text-primary md:block" aria-hidden />}
          </li>
        ))}
      </ol>
      {m && <div className="mt-3 flex flex-wrap gap-2 text-xs">
        <Badge tone="info">notebook {m.quick ? 'mode QUICK' : 'mode complet'}</Badge>
        <Badge>{m.ann.n_train.toLocaleString('fr-FR')} exemples d'entraînement ANN</Badge>
        <Badge>{m.rl.episodes.length} épisodes RL</Badge>
        <Badge>SUMO {m.sumo_backend} · torch {m.torch}</Badge>
        <Badge>exporté le {m.created}</Badge>
      </div>}
    </Card>
  )
}

function AnnLoss({ m }: { m: Manifest }) {
  const vals = m.ann.loss.flatMap(r => [r.train, r.val])
  const lo = Math.min(...vals) * 0.9, hi = Math.max(m.ann.persistence_mse, ...vals) * 1.1
  return (
    <Card title="ANN — apprentissage" icon={<BrainCircuit className="size-4" aria-hidden />}>
      <Legend items={[{ label: 'train', color: C_ANN }, { label: 'validation', color: C_VAL }, { label: 'persistance', color: C_PERS, dash: true }]} />
      <div className="h-56">
        <ResponsiveContainer>
          <LineChart data={m.ann.loss} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid {...GRID} />
            <XAxis dataKey="epoch" {...AXIS} />
            <YAxis scale="log" domain={[lo, hi]} allowDataOverflow tickFormatter={v => Number(v).toFixed(2)} {...AXIS} width={48} />
            <Tooltip content={<ChartTip labelFmt={l => `époque ${l}`} valueFmt={v => v.toFixed(5)} />} />
            <ReferenceLine y={m.ann.persistence_mse} stroke={C_PERS} strokeDasharray="5 4" strokeWidth={2} />
            <Line dataKey="train" name="train" stroke={C_ANN} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line dataKey="val" name="validation" stroke={C_VAL} strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-1 text-xs text-muted-fg">Erreur absolue (L1) pondérée par le temps de parcours, sur la variation du log-temps (6 horizons).</p>
    </Card>
  )
}

function AnnMae({ m }: { m: Manifest }) {
  const data = m.ann.mae.map(r => ({ ...r, h: `+${r.horizon}s`, gain: 100 * (1 - r.ann / r.persistence) }))
  const avg = data.reduce((s, r) => s + r.gain, 0) / data.length
  return (
    <Card title="ANN — MAE par horizon" icon={<BrainCircuit className="size-4" aria-hidden />}
      actions={<Badge tone={avg > 0 ? 'good' : 'warn'}>{avg > 0 ? '−' : '+'}{Math.abs(avg).toFixed(1)} %</Badge>}>
      <Legend items={[{ label: 'ANN', color: C_ANN }, { label: 'persistance', color: C_PERS }]} />
      <div className="h-56">
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }} barGap={2}>
            <CartesianGrid {...GRID} />
            <XAxis dataKey="h" {...AXIS} />
            <YAxis {...AXIS} width={48} unit=" s" />
            <Tooltip cursor={{ fill: CHART.cursor }} content={<ChartTip valueFmt={v => `${v.toFixed(2)} s`} />} />
            <Bar dataKey="ann" name="ANN" fill={C_ANN} radius={[4, 4, 0, 0]} isAnimationActive={false} />
            <Bar dataKey="persistence" name="persistance" fill={C_PERS} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-1 text-xs text-muted-fg">Erreur absolue moyenne (s) en validation : ANN {avg > 0 ? 'meilleur' : 'moins bon'} que la persistance (« le trafic ne change pas ») de {Math.abs(avg).toFixed(1)} % en moyenne.</p>
    </Card>
  )
}

function AnnSample({ m }: { m: Manifest }) {
  const s = m.ann.sample
  const data = s.t.map((t, i) => ({ t, real: s.real[i], ann: s.ann[i], pers: s.persistence[i] }))
  return (
    <Card title={`ANN — prédiction à +${s.horizon_s} s`} icon={<BrainCircuit className="size-4" aria-hidden />}>
      <Legend items={[{ label: 'réel', color: C_REAL }, { label: 'ANN', color: C_ANN }, { label: 'persistance', color: C_PERS, dash: true }]} />
      <div className="h-56">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid {...GRID} />
            <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} tickFormatter={minutes} {...AXIS} />
            <YAxis {...AXIS} width={48} unit=" s" />
            <Tooltip content={<ChartTip labelFmt={l => minutes(Number(l))} valueFmt={v => `${v.toFixed(0)} s`} />} />
            <Line dataKey="real" name="réel" stroke={C_REAL} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line dataKey="ann" name="ANN" stroke={C_ANN} strokeWidth={2} dot={false} isAnimationActive={false} />
            <Line dataKey="pers" name="persistance" stroke={C_PERS} strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-1 text-xs text-muted-fg">Tronçon le plus chargé de la validation (<span className="font-mono">{s.edge}</span>).</p>
    </Card>
  )
}

function Rl({ m }: { m: Manifest }) {
  const eps = m.rl.episodes
  const ref = m.comparison.methods
  return (
    <Card title="RL multi-agent — apprentissage (Double DQN)" icon={<NetIcon className="size-4" aria-hidden />}>
      <div className="grid gap-4 xl:grid-cols-[1.3fr_1fr]">
        <div>
          <Legend items={[{ label: 'validation (demande ×1,3, graine 777)', color: METHOD_META.rl.color }, { label: 'épisode d’entraînement (agents)', color: C_PERS, dash: true }]} />
          <div className="h-60">
            <ResponsiveContainer>
              <LineChart data={eps} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid {...GRID} />
                <XAxis dataKey="episode" {...AXIS} />
                <YAxis {...AXIS} width={52} unit=" s" domain={['auto', 'auto']} />
                <Tooltip content={<ChartTip labelFmt={l => `épisode ${l}${l === 0 ? ' (démonstrations)' : ''}`} valueFmt={v => `${v.toFixed(0)} s`} />} />
                <Line dataKey="val_mean_tt" name="validation" stroke={METHOD_META.rl.color} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
                <Line dataKey="train_ctrl_tt" name="entraînement" stroke={C_PERS} strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-1 text-xs text-muted-fg">Épisode 0 : démonstrations de la politique « ANN seul » (warm start). Le meilleur réseau en validation est conservé.</p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-xs text-muted-fg"><tr>
              {['Épisode', 'ε', 'Demande', 'Validation', 'Perte'].map((h, i) => <th key={h} scope="col" className={clsx('px-2 py-1.5 font-semibold', i ? 'text-right' : 'text-left')}>{h}</th>)}
            </tr></thead>
            <tbody className="font-mono tabular">
              {eps.map(e => (
                <tr key={e.episode} className="border-t border-line">
                  <td className="px-2 py-1">{e.episode}</td><td className="px-2 py-1 text-right">{e.eps}</td>
                  <td className="px-2 py-1 text-right">×{e.scale}</td><td className="px-2 py-1 text-right">{fmtS(e.val_mean_tt)}</td>
                  <td className="px-2 py-1 text-right">{e.loss ?? '–'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted-fg">Test (demande ×{m.comparison.scale}, graine {m.comparison.seed}) : {METHODS.map(k => `${METHOD_META[k].short} ${fmtS(ref[k]?.metrics.mean_tt)}`).join(' · ')}</p>
        </div>
      </div>
    </Card>
  )
}

function Bundles({ onChange }: { onChange: () => void }) {
  const { status } = useApp()
  const { data: list, reload } = useApi<Bundle[]>('/api/bundles', [status?.bundle?.id])
  const [err, setErr] = useState<string | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [drag, setDrag] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const [job, setJob] = useJob(status?.jobs.notebook ?? null, j => { reload(); onChange(); if (j.status === 'done') setMsg('Notebook exécuté : nouveau bundle activé.') })

  const act = async (fn: () => Promise<unknown>, ok: string) => {
    setErr(null); setMsg(null)
    try { await fn(); setMsg(ok); reload(); onChange() } catch (e) { setErr((e as Error).message) }
  }
  const upload = async (f: File | undefined) => {
    if (!f) return
    setUploading(true)
    const fd = new FormData(); fd.append('file', f)
    await act(() => api('/api/bundles/upload', { method: 'POST', body: fd }), `Bundle « ${f.name} » importé et activé.`)
    setUploading(false)
  }
  const runNb = async (full: boolean) => {
    setErr(null)
    try { setJob(await api<Job>('/api/notebook/run', { json: { full } })) } catch (e) { setErr((e as Error).message) }
  }

  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_1.4fr]">
      <Card title="Obtenir un modèle" icon={<NotebookText className="size-4" aria-hidden />}>
        <div className="space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-heading">1 · Importer le zip exporté par Colab</h3>
            <p className="mb-2 text-xs text-muted-fg">Dernière cellule du notebook → <code className="font-mono">neuroroute_models.zip</code> (poids ANN, poids DQN, manifeste).</p>
            <button
              onClick={() => file.current?.click()}
              onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
              onDrop={e => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files[0]) }}
              className={clsx('flex w-full flex-col items-center gap-1 rounded-lg border-2 border-dashed px-4 py-5 text-sm transition-colors duration-200',
                drag ? 'border-primary bg-primary/5' : 'border-line hover:border-secondary hover:bg-muted/40')}>
              {uploading ? <span className="text-muted-fg">Vérification du bundle…</span> : <>
                <Upload className="size-5 text-primary" aria-hidden />
                <span className="font-medium">Déposer le zip ici ou cliquer</span>
                <span className="text-xs text-muted-fg">chargé avec torch.load(weights_only=True)</span>
              </>}
            </button>
            <input ref={file} type="file" accept=".zip" className="hidden" onChange={e => upload(e.target.files?.[0])} />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-heading">2 · Exécuter le notebook ici</h3>
            <p className="mb-2 text-xs text-muted-fg">Le serveur exécute le <code className="font-mono">.ipynb</code> de bout en bout (nbclient) : collecte SUMO, entraînement ANN et RL, comparaison, export du bundle.</p>
            {job?.status === 'running' ? (
              <div className="space-y-1.5">
                <Progress value={job.progress} label="Exécution du notebook" />
                <div className="flex items-center gap-2 text-xs text-muted-fg"><span className="truncate">{job.message}</span><span className="ml-auto shrink-0 font-mono">{Math.floor(job.elapsed / 60)} min {Math.round(job.elapsed % 60)} s</span>
                  <Button variant="ghost" className="min-h-7 px-1.5" aria-label="Annuler" onClick={() => api(`/api/jobs/${job.id}/cancel`, { method: 'POST' })} icon={<X className="size-3.5" aria-hidden />} /></div>
              </div>
            ) : (
              <div className="flex flex-wrap gap-2">
                <Button variant="primary" onClick={() => runNb(false)} icon={<Play className="size-4" aria-hidden />}>Mode QUICK (~15 min)</Button>
                <Button onClick={() => runNb(true)} icon={<Play className="size-4" aria-hidden />}>Mode complet (~35 min)</Button>
              </div>
            )}
            {job?.status === 'error' && <p role="alert" className="mt-2 text-xs text-destructive">Erreur : {job.error}</p>}
          </div>
          {msg && <p role="status" className="text-sm text-good">{msg}</p>}
          {err && <p role="alert" className="text-sm text-destructive">{err}</p>}
        </div>
      </Card>

      <Card title="Bundles disponibles" icon={<FileArchive className="size-4" aria-hidden />} bodyClass="p-0 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-muted/50 text-xs text-muted-fg"><tr>
            <th scope="col" className="px-4 py-2.5 text-left font-semibold">Bundle</th>
            <th scope="col" className="px-4 py-2.5 text-left font-semibold">Origine</th>
            <th scope="col" className="px-4 py-2.5 text-right font-semibold">ANN + RL</th>
            <th scope="col" className="px-4 py-2.5 text-right font-semibold">Réactif</th>
            <th scope="col" className="px-4 py-2.5 text-right font-semibold"><span className="sr-only">Actions</span></th>
          </tr></thead>
          <tbody>
            {list?.map(b => (
              <tr key={b.id} className={clsx('border-t border-line', b.active && 'bg-primary/5')}>
                <td className="px-4 py-2.5">
                  <div className="flex items-center gap-2 font-mono text-[13px]">{b.id}{b.active && <Badge tone="good">actif</Badge>}</div>
                  <div className="text-xs text-muted-fg">{b.quick ? 'QUICK' : 'complet'} · {b.created}{b.has_notebook ? ' · notebook exécuté inclus' : ''}</div>
                </td>
                <td className="px-4 py-2.5 text-xs text-muted-fg">{b.origin}</td>
                <td className="px-4 py-2.5 text-right font-mono tabular">{fmtS(b.mean_tt.rl)}</td>
                <td className="px-4 py-2.5 text-right font-mono tabular">{fmtS(b.mean_tt.reactive)}</td>
                <td className="px-4 py-2.5">
                  <div className="flex justify-end gap-1">
                    {!b.active && <Button className="min-h-8 px-2.5 text-xs" onClick={() => act(() => api(`/api/bundles/${b.id}/activate`, { method: 'POST' }), `Bundle ${b.id} activé.`)}>Activer</Button>}
                    <a href={`/api/bundles/${b.id}/download`} aria-label={`Télécharger ${b.id}`} className="inline-flex min-h-8 items-center rounded-lg px-2 text-muted-fg transition-colors duration-200 hover:bg-muted hover:text-fg"><Download className="size-4" aria-hidden /></a>
                    {!b.active && <Button variant="ghost" className="min-h-8 px-2" aria-label={`Supprimer ${b.id}`}
                      onClick={() => { if (confirm(`Supprimer définitivement le bundle ${b.id} ?`)) act(() => api(`/api/bundles/${b.id}`, { method: 'DELETE' }), 'Bundle supprimé.') }}
                      icon={<Trash2 className="size-4" aria-hidden />} />}
                  </div>
                </td>
              </tr>
            ))}
            {list && !list.length && <tr><td colSpan={5} className="px-4 py-6 text-center text-sm text-muted-fg">Aucun bundle.</td></tr>}
          </tbody>
        </table>
      </Card>
    </div>
  )
}
