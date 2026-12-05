// Éléments communs des graphiques Recharts (grille discrète, info-bulle, légende)
import type { ReactNode } from 'react'

export const AXIS = { stroke: '#3b3468', tick: { fill: '#aaa4d2', fontSize: 11.5, fontFamily: 'Fira Sans' }, tickLine: false }
export const GRID = { stroke: '#2c2752', strokeDasharray: '0', vertical: false }
/** couleurs des graphiques sur fond sombre (palette validée, pas de texte coloré) */
export const CHART = { ink: '#eeeaff', cursor: 'rgba(152,135,239,0.12)', pink: '#ff4fa3', amber: '#d28e05', violet: '#9887ef' }

type TipItem = { name?: string | number; value?: number | string; color?: string; dataKey?: string | number; payload?: Record<string, unknown> }
export function ChartTip({ active, payload, label, labelFmt, valueFmt }: {
  active?: boolean; payload?: TipItem[]; label?: string | number
  labelFmt?: (l: string | number) => ReactNode; valueFmt?: (v: number, name: string) => ReactNode
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-border bg-surface/95 px-3 py-2 text-xs shadow-lg backdrop-blur">
      {label != null && <div className="mb-1 font-semibold text-heading">{labelFmt ? labelFmt(label) : label}</div>}
      {payload.map((p, i) => (
        <div key={i} className="flex items-center gap-2">
          <span className="size-2.5 rounded-full" style={{ background: p.color }} aria-hidden />
          <span className="text-muted-fg">{p.name}</span>
          <span className="ml-auto pl-3 font-mono text-fg tabular">
            {typeof p.value === 'number' ? (valueFmt ? valueFmt(p.value, String(p.name)) : p.value.toLocaleString('fr-FR', { maximumFractionDigits: 2 })) : p.value}
          </span>
        </div>
      ))}
    </div>
  )
}

export function Legend({ items }: { items: { label: string; color: string; dash?: boolean }[] }) {
  return (
    <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-fg">
      {items.map(it => (
        <li key={it.label} className="flex items-center gap-1.5">
          {it.dash
            ? <span aria-hidden className="inline-block w-4 border-t-2 border-dashed" style={{ borderColor: it.color }} />
            : <span aria-hidden className="inline-block h-0.5 w-4 rounded" style={{ background: it.color, height: 3 }} />}
          {it.label}
        </li>
      ))}
    </ul>
  )
}
