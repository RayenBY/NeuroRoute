import clsx from 'clsx'
import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { Loader2 } from 'lucide-react'

export function Card({ title, icon, actions, children, className, bodyClass }: {
  title?: ReactNode; icon?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; bodyClass?: string
}) {
  return (
    <section className={clsx('rounded-xl border border-line bg-surface/90 shadow-[0_10px_30px_rgba(0,0,0,0.25)]', className)}>
      {title && (
        <header className="flex items-center gap-2 border-b border-line px-4 py-2.5">
          {icon && <span className="text-primary">{icon}</span>}
          <h2 className="font-display text-[15px] font-semibold uppercase tracking-[0.08em] text-heading">{title}</h2>
          <div className="ml-auto flex items-center gap-2">{actions}</div>
        </header>
      )}
      <div className={clsx('p-4', bodyClass)}>{children}</div>
    </section>
  )
}

type BtnVariant = 'primary' | 'secondary' | 'ghost' | 'danger'
export function Button({ variant = 'secondary', loading, icon, children, className, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: BtnVariant; loading?: boolean; icon?: ReactNode }) {
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={clsx(
        'inline-flex min-h-10 items-center justify-center gap-2 rounded-lg px-3.5 text-sm font-medium transition-colors duration-200',
        'disabled:opacity-45',
        variant === 'primary' && 'bg-primary font-semibold text-on-primary shadow-[0_0_18px_rgba(255,79,163,0.35)] hover:bg-primary-hover',
        variant === 'secondary' && 'border border-line bg-surface-2 text-fg hover:border-secondary hover:bg-muted',
        variant === 'ghost' && 'text-muted-fg hover:bg-muted hover:text-fg',
        variant === 'danger' && 'border border-destructive/40 bg-surface-2 text-destructive hover:bg-destructive/10',
        className,
      )}
    >
      {loading ? <Loader2 className="size-4 animate-spin" aria-hidden /> : icon}
      {children}
    </button>
  )
}

export function Segmented<T extends string>({ value, onChange, options, label }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode; title?: string }[]; label: string
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex rounded-lg border border-line bg-muted/50 p-0.5">
      {options.map(o => (
        <button
          key={o.value}
          role="radio"
          aria-checked={value === o.value}
          title={o.title}
          onClick={() => onChange(o.value)}
          className={clsx(
            'flex min-h-9 flex-1 items-center justify-center gap-1.5 whitespace-nowrap rounded-md px-2 text-[13px] font-medium transition-colors duration-200',
            value === o.value ? 'bg-surface-2 text-primary shadow-sm ring-1 ring-primary/40' : 'text-muted-fg hover:text-fg',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Slider({ id, label, value, min, max, step, onChange, format, hint }: {
  id: string; label: string; value: number; min: number; max: number; step: number
  onChange: (v: number) => void; format: (v: number) => string; hint?: string
}) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <label htmlFor={id} className="text-[13px] font-medium text-fg">{label}</label>
        <span className="font-mono text-[13px] text-primary tabular">{format(value)}</span>
      </div>
      <input id={id} type="range" className="w-full" min={min} max={max} step={step} value={value}
        onChange={e => onChange(Number(e.target.value))} aria-describedby={hint ? `${id}-hint` : undefined} />
      {hint && <p id={`${id}-hint`} className="mt-0.5 text-xs text-muted-fg">{hint}</p>}
    </div>
  )
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'good' | 'bad' }) {
  return (
    <div className="rounded-lg border border-line bg-surface-2/70 px-3 py-2.5">
      <div className="text-xs font-medium text-muted-fg">{label}</div>
      <div className={clsx('mt-0.5 font-mono text-xl font-medium tabular',
        tone === 'good' ? 'text-good' : tone === 'bad' ? 'text-destructive' : 'text-fg')}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-muted-fg">{sub}</div>}
    </div>
  )
}

export function Badge({ children, tone = 'neutral', className }: { children: ReactNode; tone?: 'neutral' | 'good' | 'warn' | 'bad' | 'info'; className?: string }) {
  return (
    <span className={clsx('inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium', {
      'border-line bg-muted/60 text-muted-fg': tone === 'neutral',
      'border-good/35 bg-good/10 text-good': tone === 'good',
      'border-warn/35 bg-warn/10 text-warn': tone === 'warn',
      'border-destructive/40 bg-destructive/10 text-destructive': tone === 'bad',
      'border-info/35 bg-info/10 text-info': tone === 'info',
    }, className)}>{children}</span>
  )
}

export function Progress({ value, label }: { value: number; label?: string }) {
  return (
    <div role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)} aria-label={label}
      className="h-2 w-full overflow-hidden rounded-full bg-muted">
      <div className="h-full rounded-full bg-primary transition-[width] duration-300" style={{ width: `${Math.max(2, value * 100)}%` }} />
    </div>
  )
}

export function MethodDot({ color, className }: { color: string; className?: string }) {
  return <span aria-hidden className={clsx('inline-block size-2.5 shrink-0 rounded-full', className)} style={{ background: color }} />
}

export function Empty({ icon, title, children }: { icon: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      <div className="rounded-full bg-muted p-3 text-primary">{icon}</div>
      <div className="font-semibold text-heading">{title}</div>
      {children && <div className="max-w-md text-sm text-muted-fg">{children}</div>}
    </div>
  )
}
