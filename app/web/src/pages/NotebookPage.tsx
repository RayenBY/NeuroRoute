import { useMemo, useState } from 'react'
import clsx from 'clsx'
import { ChevronDown, ChevronUp, Download, FileCode2, Link2, Loader2, NotebookText } from 'lucide-react'
import { useApp } from '../App'
import { useApi, type NotebookCell, type NotebookDoc } from '../lib/api'
import { Badge, Card, Empty, Progress, Segmented } from '../components/ui'

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

function inline(s: string) {
  return esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>')
}

/** Markdown minimal (contenu du notebook du projet, échappé avant mise en forme) */
function markdown(src: string) {
  const out: string[] = []
  const lines = src.split('\n')
  let i = 0
  while (i < lines.length) {
    const l = lines[i]
    if (/^#{1,3} /.test(l)) { const n = l.match(/^#+/)![0].length; out.push(`<h${n}>${inline(l.slice(n + 1))}</h${n}>`); i++; continue }
    if (l.startsWith('|')) {
      const rows: string[][] = []
      while (i < lines.length && lines[i].startsWith('|')) { rows.push(lines[i].split('|').slice(1, -1).map(c => c.trim())); i++ }
      const body = rows.filter((_, k) => k !== 1)
      out.push('<table>' + body.map((r, k) => '<tr>' + r.map(c => k === 0 ? `<th>${inline(c)}</th>` : `<td>${inline(c)}</td>`).join('') + '</tr>').join('') + '</table>')
      continue
    }
    if (/^\s*([*-]) /.test(l)) {
      const items: string[] = []
      while (i < lines.length && (/^\s*([*-]) /.test(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && items.length))) {
        if (/^\s*([*-]) /.test(lines[i])) items.push(lines[i].replace(/^\s*[*-] /, '')); else items[items.length - 1] += ' ' + lines[i].trim()
        i++
      }
      out.push('<ul>' + items.map(t => `<li>${inline(t)}</li>`).join('') + '</ul>'); continue
    }
    if (/^\d+\. /.test(l)) {
      const items: string[] = []
      while (i < lines.length && /^\d+\. /.test(lines[i])) { items.push(lines[i].replace(/^\d+\. /, '')); i++ }
      out.push('<ol>' + items.map(t => `<li>${inline(t)}</li>`).join('') + '</ol>'); continue
    }
    if (l.startsWith('>')) {
      const q: string[] = []
      while (i < lines.length && lines[i].startsWith('>')) { q.push(lines[i].replace(/^>\s?/, '')); i++ }
      out.push(`<blockquote>${inline(q.join(' '))}</blockquote>`); continue
    }
    if (!l.trim()) { i++; continue }
    const p: string[] = []
    while (i < lines.length && lines[i].trim() && !/^(#|\||>|\s*[*-] |\d+\. )/.test(lines[i])) { p.push(lines[i]); i++ }
    out.push(`<p>${inline(p.join(' '))}</p>`)
  }
  return out.join('')
}

const KW = new Set('def class return if elif else for while in not and or is None True False import from as with try except finally raise lambda yield pass break continue global nonlocal assert del'.split(' '))
/** Coloration Python légère */
function highlight(code: string) {
  const re = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|f?"(?:\\.|[^"\\\n])*"|f?'(?:\\.|[^'\\\n])*')|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b|([A-Za-z_]\w*)/g
  let out = '', last = 0, m: RegExpExecArray | null
  while ((m = re.exec(code))) {
    out += esc(code.slice(last, m.index)); last = re.lastIndex
    const t = esc(m[0])
    if (m[1]) out += `<span style="color:#8f88b8;font-style:italic">${t}</span>`
    else if (m[2]) out += `<span style="color:#7ee2a8">${t}</span>`
    else if (m[3]) out += `<span style="color:#ffc36b">${t}</span>`
    else if (KW.has(m[4])) out += `<span style="color:#ff7cbc;font-weight:500">${t}</span>`
    else if (code[re.lastIndex] === '(') out += `<span style="color:#b3a6ff">${t}</span>`
    else out += t
  }
  return out + esc(code.slice(last))
}

export default function NotebookPage() {
  const { status } = useApp()
  const { data, error, loading } = useApi<NotebookDoc>('/api/notebook', [status?.bundle?.id])
  const [filter, setFilter] = useState<'all' | 'lib'>('all')
  const cells = useMemo(() => (data?.cells ?? []).filter(c => filter === 'all' || c.lib), [data, filter])
  const toc = useMemo(() => (data?.cells ?? []).filter(c => c.type === 'markdown' && /^##? /m.test(c.source))
    .map(c => ({ i: c.index, t: c.source.split('\n').find(l => /^##? /.test(l))!.replace(/^#+ /, '') })), [data])
  const nLib = data?.cells.filter(c => c.lib).length ?? 0

  if (loading && !data) return <div className="grid h-64 place-items-center"><Loader2 className="size-6 animate-spin text-primary" aria-label="Chargement" /></div>
  if (error || !data) return <div className="p-6"><Empty icon={<NotebookText className="size-6" />} title="Notebook indisponible">{error}</Empty></div>

  return (
    <div className="mx-auto grid max-w-[1440px] gap-6 p-4 lg:grid-cols-[240px_minmax(0,1fr)] lg:p-6">
      <aside className="space-y-4 lg:sticky lg:top-6 lg:self-start">
        <Card title="Le modèle = ce notebook" icon={<Link2 className="size-4" aria-hidden />}>
          <p className="text-xs leading-relaxed text-muted-fg">
            Au démarrage, le serveur exécute les <b className="text-fg">{nLib} cellules</b> taggées <code className="font-mono text-primary">neuroroute-lib</code> (ville, couplage SUMO, ANN, DQN, planificateur), puis charge les poids exportés par la dernière cellule.
          </p>
          <a href="/api/notebook/download" className="mt-3 inline-flex min-h-9 w-full items-center justify-center gap-2 rounded-lg border border-line text-sm font-medium transition-colors duration-200 hover:border-secondary hover:bg-muted/60">
            <Download className="size-4" aria-hidden />Télécharger le .ipynb
          </a>
        </Card>
        <nav aria-label="Sections du notebook" className="hidden lg:block">
          <div className="mb-1.5 px-2 text-xs font-semibold uppercase tracking-wide text-heading">Sections</div>
          <ul className="space-y-0.5 text-sm">
            {toc.map(t => <li key={t.i}><a href={`#cell-${t.i}`} className="block rounded-md px-2 py-1 text-muted-fg transition-colors duration-200 hover:bg-muted hover:text-fg">{t.t}</a></li>)}
          </ul>
        </nav>
      </aside>

      <div className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl font-semibold text-heading">{data.path}</h1>
          <Badge tone={data.source === 'executed' ? 'good' : 'neutral'}>
            {data.source === 'executed' ? `sorties de l'exécution qui a produit le bundle ${data.bundle}` : 'source (sans sorties)'}
          </Badge>
          <div className="ml-auto w-full sm:w-[23rem]"><Segmented label="Cellules affichées" value={filter} onChange={setFilter}
            options={[{ value: 'all', label: `Toutes (${data.cells.length})` }, { value: 'lib', label: `Utilisées par l'app (${nLib})` }]} /></div>
        </div>
        {data.running && (
          <div className="rounded-lg border border-info/30 bg-info/10 p-3 text-sm text-fg">
            <div className="mb-1.5">Exécution du notebook en cours — {data.running.message}</div>
            <Progress value={data.running.progress} label="Exécution du notebook" />
          </div>
        )}
        {cells.map(c => <Cell key={c.index} c={c} />)}
      </div>
    </div>
  )
}

function Cell({ c }: { c: NotebookCell }) {
  const long = c.source.split('\n').length > 28
  const [open, setOpen] = useState(!long)
  if (c.type === 'markdown') return <div id={`cell-${c.index}`} className="md scroll-mt-4 px-1 pt-2" dangerouslySetInnerHTML={{ __html: markdown(c.source) }} />
  return (
    <div id={`cell-${c.index}`} className={clsx('scroll-mt-4 overflow-hidden rounded-xl border bg-surface', c.lib ? 'border-primary/40' : 'border-line')}>
      <div className="flex items-center gap-2 border-b border-line bg-bg px-3 py-1.5 text-xs text-muted-fg">
        <FileCode2 className="size-3.5" aria-hidden /><span className="font-mono">[{c.index}]</span>
        {c.lib && <Badge tone="info">neuroroute-lib · exécutée par le serveur</Badge>}
        {long && (
          <button onClick={() => setOpen(!open)} aria-expanded={open} className="ml-auto inline-flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-muted hover:text-fg">
            {open ? <><ChevronUp className="size-3.5" aria-hidden />Réduire</> : <><ChevronDown className="size-3.5" aria-hidden />{c.source.split('\n').length} lignes</>}
          </button>
        )}
      </div>
      <pre className={clsx('nb-code overflow-x-auto px-4 py-3', !open && 'max-h-48 overflow-y-hidden [mask-image:linear-gradient(to_bottom,black_60%,transparent)]')}
        dangerouslySetInnerHTML={{ __html: highlight(c.source) }} />
      {c.outputs.length > 0 && (
        <div className="space-y-2 border-t border-line bg-bg/60 px-4 py-3">
          {c.outputs.map((o, k) => o.type === 'image'
            ? <img key={k} src={`data:image/png;base64,${o.data}`} alt={`Figure produite par la cellule ${c.index}`} className="max-w-full rounded border border-line bg-white" loading="lazy" />
            : <pre key={k} className={clsx('nb-code max-h-72 overflow-auto whitespace-pre-wrap text-[12px]', o.type === 'error' ? 'text-destructive' : 'text-fg')}>{o.text}</pre>)}
        </div>
      )}
    </div>
  )
}
