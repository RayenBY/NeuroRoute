import { Suspense, createContext, lazy, useCallback, useContext, useEffect, useState } from 'react'
import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import clsx from 'clsx'
import { AlertTriangle, BarChart3, BrainCircuit, Loader2, Map as MapIcon, NotebookText, Route as RouteIcon } from 'lucide-react'
import { api, type Network, type Status } from './lib/api'
const LivePage = lazy(() => import('./pages/LivePage'))
const ResultsPage = lazy(() => import('./pages/ResultsPage'))
const ModelsPage = lazy(() => import('./pages/ModelsPage'))
const NotebookPage = lazy(() => import('./pages/NotebookPage'))

interface Ctx { status: Status | null; network: Network | null; refresh: () => void }
const AppCtx = createContext<Ctx>({ status: null, network: null, refresh: () => {} })
export const useApp = () => useContext(AppCtx)

const NAV = [
  { to: '/live', label: 'Carte en direct', icon: MapIcon, hint: 'Simulation SUMO et GPS' },
  { to: '/results', label: 'Résultats', icon: BarChart3, hint: 'Comparaison des 4 méthodes' },
  { to: '/models', label: 'Modèles', icon: BrainCircuit, hint: 'ANN, DQN, bundles' },
  { to: '/notebook', label: 'Notebook', icon: NotebookText, hint: 'Source du modèle' },
]

export default function App() {
  const [status, setStatus] = useState<Status | null>(null)
  const [network, setNetwork] = useState<Network | null>(null)
  const [offline, setOffline] = useState(false)

  const refresh = useCallback(async () => {
    try { setStatus(await api<Status>('/api/status')); setOffline(false) } catch { setOffline(true) }
  }, [])
  useEffect(() => {
    refresh()
    const h = setInterval(refresh, 2500)
    return () => clearInterval(h)
  }, [refresh])
  const ready = status && status.status !== 'loading' && status.status !== 'error'
  useEffect(() => {
    if (ready && !network) api<Network>('/api/network').then(setNetwork).catch(() => {})
  }, [ready, network])

  return (
    <AppCtx.Provider value={{ status, network, refresh }}>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2">
        Aller au contenu
      </a>
      <div className="flex h-full flex-col lg:flex-row">
        <aside className="flex shrink-0 flex-col border-b border-line bg-surface/80 lg:w-60 lg:border-b-0 lg:border-r">
          <div className="flex items-center gap-2.5 px-5 py-4">
            <div className="grid size-9 place-items-center rounded-lg bg-primary text-on-primary shadow-[0_0_16px_rgba(255,79,163,0.5)]"><RouteIcon className="size-5" aria-hidden /></div>
            <div>
              <div className="font-display text-[22px] font-bold uppercase leading-none tracking-wide text-heading">NeuroRoute</div>
              <div className="text-xs text-muted-fg">Navigation prédictive ANN + RL</div>
            </div>
          </div>
          <nav aria-label="Navigation principale" className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-col lg:pb-0">
            {NAV.map(n => (
              <NavLink key={n.to} to={n.to} className={({ isActive }) => clsx(
                'group flex min-h-11 shrink-0 items-center gap-3 rounded-lg px-3 py-2 transition-colors duration-200',
                isActive ? 'bg-primary/12 text-primary ring-1 ring-primary/30' : 'text-muted-fg hover:bg-muted/70 hover:text-fg')}>
                {({ isActive }) => (<>
                  <n.icon className={clsx('size-[18px]', isActive ? 'text-primary' : 'text-muted-fg group-hover:text-fg')} aria-hidden />
                  <span className="flex flex-col">
                    <span className={clsx('text-sm', isActive ? 'font-semibold' : 'font-medium')}>{n.label}</span>
                    <span className="hidden text-[11.5px] text-muted-fg lg:block">{n.hint}</span>
                  </span>
                </>)}
              </NavLink>
            ))}
          </nav>
          <div className="mt-auto hidden p-3 lg:block"><ModelChip status={status} offline={offline} /></div>
        </aside>
        <main id="main" className="min-h-0 min-w-0 flex-1 overflow-y-auto">
          {offline && <Banner tone="bad">Serveur injoignable. Lancez <code className="font-mono">python app/run.py</code>.</Banner>}
          {status?.status === 'loading' && <Banner tone="info"><Loader2 className="size-4 animate-spin" aria-hidden /> Chargement du notebook (exécution des cellules <code className="font-mono">neuroroute-lib</code>, construction du réseau SUMO)…</Banner>}
          {status?.status === 'error' && <Banner tone="bad">Le notebook n'a pas pu être chargé : <span className="font-mono text-xs">{status.error?.split('\n').slice(-2).join(' ')}</span></Banner>}
          {status?.status === 'no-bundle' && <Banner tone="warn">Aucun modèle entraîné : exécutez le notebook depuis l'onglet Modèles ou importez le zip exporté par Colab.</Banner>}
          <Suspense fallback={<div className="grid h-64 place-items-center"><Loader2 className="size-6 animate-spin text-primary" aria-label="Chargement" /></div>}>
          <Routes>
            <Route path="/" element={<Navigate to="/live" replace />} />
            <Route path="/live" element={<LivePage />} />
            <Route path="/results" element={<ResultsPage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/notebook" element={<NotebookPage />} />
            <Route path="*" element={<Navigate to="/live" replace />} />
          </Routes>
          </Suspense>
        </main>
      </div>
    </AppCtx.Provider>
  )
}

function Banner({ tone, children }: { tone: 'bad' | 'info' | 'warn'; children: React.ReactNode }) {
  return (
    <div role={tone === 'bad' ? 'alert' : 'status'} className={clsx('flex items-center gap-2 border-b px-5 py-2 text-sm', {
      'border-destructive/30 bg-destructive/10 text-destructive': tone === 'bad',
      'border-info/30 bg-info/10 text-info': tone === 'info',
      'border-warn/30 bg-warn/10 text-warn': tone === 'warn',
    })}>
      {tone !== 'info' && <AlertTriangle className="size-4 shrink-0" aria-hidden />}{children}
    </div>
  )
}

function ModelChip({ status, offline }: { status: Status | null; offline: boolean }) {
  const b = status?.bundle
  return (
    <NavLink to="/models" className="block rounded-lg border border-line bg-bg/60 p-3 transition-colors duration-200 hover:border-secondary">
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-heading">
        <span className={clsx('size-2 rounded-full', offline || !b ? 'bg-warn' : 'bg-good shadow-[0_0_8px_#3ddc84]')} aria-hidden />
        Modèle actif
      </div>
      {b ? (
        <div className="mt-1.5 space-y-0.5 text-xs text-muted-fg">
          <div className="font-mono text-fg">{b.id}</div>
          <div>{b.origin}</div>
          <div>Notebook {b.quick ? 'mode QUICK' : 'mode complet'} · SUMO {status?.sumo_backend}</div>
        </div>
      ) : <div className="mt-1.5 text-xs text-muted-fg">{offline ? 'hors ligne' : 'aucun bundle chargé'}</div>}
    </NavLink>
  )
}
