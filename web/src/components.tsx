import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { ChevronDown } from 'lucide-react'
import { RISK_SHORT, RISK_SLUG, type Summary } from './lib'

export function RiskTag({ risk, children }: { risk: string; children?: ReactNode }) {
  const s = RISK_SLUG[risk] ?? 'na'
  return (
    <span className={`tag ${s}`}>
      <i className={`dot ${s}`} />
      {children ?? RISK_SHORT[risk] ?? risk}
    </span>
  )
}

export function Select({ label, value, onChange, options, wide }: {
  label?: string; value: string | number; onChange: (v: string) => void
  options: { value: string | number; label: string }[]; wide?: boolean
}) {
  return (
    <label className="field">
      {label && <span>{label}</span>}
      <span className="select" style={wide ? { minWidth: 280 } : undefined}>
        <select value={value} onChange={(e) => onChange(e.target.value)} style={wide ? { width: '100%', maxWidth: 'none' } : undefined}>
          {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
        <ChevronDown />
      </span>
    </label>
  )
}

export function Seg<T extends string>({ value, onChange, options, label }: {
  value: T; onChange: (v: T) => void; options: { value: T; label: string }[]; label: string
}) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  )
}

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(0)
  useLayoutEffect(() => {
    if (!ref.current) return
    setW(ref.current.clientWidth)
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

/** monotone cubic path (Fritsch–Carlson) so lines stay smooth without overshooting the data */
function smoothPath(pts: [number, number][]): string {
  const n = pts.length
  if (n === 0) return ''
  if (n === 1) return `M${pts[0][0]},${pts[0][1]}`
  if (n === 2) return `M${pts[0][0]},${pts[0][1]}L${pts[1][0]},${pts[1][1]}`
  const dx: number[] = [], m: number[] = [], t: number[] = new Array(n)
  for (let i = 0; i < n - 1; i++) { dx[i] = pts[i + 1][0] - pts[i][0]; m[i] = (pts[i + 1][1] - pts[i][1]) / (dx[i] || 1) }
  t[0] = m[0]; t[n - 1] = m[n - 2]
  for (let i = 1; i < n - 1; i++) t[i] = m[i - 1] * m[i] <= 0 ? 0 : (m[i - 1] + m[i]) / 2
  for (let i = 0; i < n - 1; i++) {
    if (m[i] === 0) { t[i] = 0; t[i + 1] = 0; continue }
    const a = t[i] / m[i], b = t[i + 1] / m[i], s = a * a + b * b
    if (s > 9) { const k = 3 / Math.sqrt(s); t[i] = k * a * m[i]; t[i + 1] = k * b * m[i] }
  }
  let d = `M${pts[0][0]},${pts[0][1]}`
  for (let i = 0; i < n - 1; i++) {
    const h = dx[i] / 3
    d += `C${pts[i][0] + h},${pts[i][1] + t[i] * h} ${pts[i + 1][0] - h},${pts[i + 1][1] - t[i + 1] * h} ${pts[i + 1][0]},${pts[i + 1][1]}`
  }
  return d
}

export interface LineSeries { id: string; label: string; color: string; points: { x: number; y: number | null }[]; width?: number }

export function LineChart({ series, height = 300, yFormat, xFormat, yDomain, refLines = [], zeroLine }: {
  series: LineSeries[]; height?: number; yFormat: (v: number) => string; xFormat: (x: number) => string
  yDomain?: [number, number]; refLines?: { y: number; label: string }[]; zeroLine?: boolean
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null)
  const M = { l: 48, r: 16, t: 12, b: 28 }
  const iw = Math.max(width - M.l - M.r, 10), ih = height - M.t - M.b

  const xs = useMemo(() => Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.x)))).sort((a, b) => a - b), [series])
  const ys = series.flatMap((s) => s.points.map((p) => p.y)).filter((v): v is number => v != null)
  const [y0, y1] = useMemo(() => {
    if (yDomain) return yDomain
    const lo = Math.min(...ys, ...refLines.map((r) => r.y)), hi = Math.max(...ys, ...refLines.map((r) => r.y))
    const raw = (hi - lo || Math.abs(hi) || 1) / 4
    const mag = Math.pow(10, Math.floor(Math.log10(raw)))
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw) as number
    return [Math.floor(lo / step) * step, Math.ceil(hi / step) * step] as [number, number]
  }, [ys.join(), yDomain, refLines.map((r) => r.y).join()])

  const sx = (x: number) => M.l + (xs.length > 1 ? ((x - xs[0]) / (xs[xs.length - 1] - xs[0])) * iw : iw / 2)
  const sy = (y: number) => M.t + ih - ((y - y0) / (y1 - y0 || 1)) * ih
  const ticks = Array.from({ length: 5 }, (_, i) => y0 + ((y1 - y0) * i) / 4)

  const onMove = (e: React.PointerEvent) => {
    const r = (e.currentTarget as Element).getBoundingClientRect()
    const px = e.clientX - r.left
    let best = 0, bd = Infinity
    xs.forEach((x, i) => { const d = Math.abs(sx(x) - px); if (d < bd) { bd = d; best = i } })
    setHover(best)
  }
  const hx = hover != null ? xs[hover] : null

  return (
    <div className="chart" ref={ref} style={{ height }}>
      {width > 0 && (
        <svg width={width} height={height} onPointerMove={onMove} onPointerLeave={() => setHover(null)} role="img"
             aria-label={series.map((s) => s.label).join(', ') + ' over time'}>
          {ticks.map((t, i) => (
            <g key={i}>
              <line className="grid-l" x1={M.l} x2={width - M.r} y1={sy(t)} y2={sy(t)} />
              <text x={M.l - 10} y={sy(t) + 4} textAnchor="end">{yFormat(t)}</text>
            </g>
          ))}
          {zeroLine && y0 < 0 && y1 > 0 && <line className="zero-l" x1={M.l} x2={width - M.r} y1={sy(0)} y2={sy(0)} />}
          {refLines.map((r) => (
            <g key={r.label}>
              <line className="thr" x1={M.l} x2={width - M.r} y1={sy(r.y)} y2={sy(r.y)} />
              <text x={width - M.r} y={sy(r.y) - 6} textAnchor="end">{r.label}</text>
            </g>
          ))}
          {xs.map((x) => (
            <text key={x} x={sx(x)} y={height - 6} textAnchor="middle">{xFormat(x)}</text>
          ))}
          {series.map((s) => {
            const pts = s.points.filter((p) => p.y != null).map((p) => [sx(p.x), sy(p.y as number)] as [number, number])
            return (
              <g key={s.id}>
                <path d={smoothPath(pts)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeLinecap="round" strokeLinejoin="round" />
                {pts.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={3} fill="var(--surface)" stroke={s.color} strokeWidth={1.5} />)}
              </g>
            )
          })}
          {hx != null && (
            <g>
              <line x1={sx(hx)} x2={sx(hx)} y1={M.t} y2={M.t + ih} stroke="var(--ink)" strokeOpacity={0.25} />
              {series.map((s) => {
                const p = s.points.find((q) => q.x === hx)
                return p && p.y != null ? <circle key={s.id} cx={sx(hx)} cy={sy(p.y)} r={5} fill={s.color} stroke="var(--surface)" strokeWidth={2} /> : null
              })}
            </g>
          )}
        </svg>
      )}
      <div className={`tip ${hx != null ? 'on' : ''}`} style={hx != null ? { left: Math.min(Math.max(sx(hx), 70), width - 70), top: M.t + 4 } : undefined}>
        {hx != null && (
          <>
            <div className="t-sub">{xFormat(hx)}</div>
            {series.map((s) => {
              const p = s.points.find((q) => q.x === hx)
              return p && p.y != null ? <div key={s.id}>{series.length > 1 && <span className="t-sub">{s.label} </span>}<b>{yFormat(p.y)}</b></div> : null
            })}
          </>
        )}
      </div>
    </div>
  )
}

/** Risk map: debt-to-asset (x) against ROA (y), one mark per issuer. */
export function UniverseMap({ items, selected, onSelect, height = 440 }: {
  items: Summary[]; selected?: string; onSelect: (company: string) => void; height?: number
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<string | null>(null)
  const M = { l: 52, r: 20, t: 20, b: 40 }
  const pts = items.filter((i) => i.debt_ratio != null && i.roa != null)
  const iw = Math.max(width - M.l - M.r, 10), ih = height - M.t - M.b
  const xMin = 0.2, xMax = 1.0
  const rMin = -0.06, rMax = 0.14
  const sx = (v: number) => M.l + ((Math.min(Math.max(v, xMin), xMax) - xMin) / (xMax - xMin)) * iw
  const sy = (v: number) => M.t + ih - ((Math.min(Math.max(v, rMin), rMax) - rMin) / (rMax - rMin)) * ih

  // greedy label placement so tickers never sit on each other
  const labelled = useMemo(() => {
    const placed: { x: number; y: number }[] = []
    const keep = new Set<string>()
    const order = [...pts].sort((a, b) => (a.company === selected ? -1 : b.company === selected ? 1 : 0))
    order.forEach((p) => {
      const x = sx(p.debt_ratio as number), y = sy(p.roa as number)
      if (placed.every((q) => Math.abs(q.x - x) > 52 || Math.abs(q.y - y) > 14)) { placed.push({ x, y }); keep.add(p.company) }
    })
    return keep
  }, [pts.length, width, selected])

  const xt = [0.2, 0.4, 0.6, 0.8, 1.0]
  const yt = [-0.04, 0, 0.04, 0.08, 0.12].filter((v) => v >= rMin && v <= rMax)
  const hov = pts.find((p) => p.company === hover)

  return (
    <div className="chart" ref={ref} style={{ height }}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label="Issuer risk map: debt-to-asset ratio against return on assets">
          {yt.map((v) => (
            <g key={v}>
              <line className={v === 0 ? 'zero-l' : 'grid-l'} x1={M.l} x2={width - M.r} y1={sy(v)} y2={sy(v)} />
              <text x={M.l - 10} y={sy(v) + 4} textAnchor="end">{(v * 100).toFixed(0)}%</text>
            </g>
          ))}
          {xt.map((v) => (
            <g key={v}>
              <line className="grid-l" x1={sx(v)} x2={sx(v)} y1={M.t} y2={M.t + ih} />
              <text x={sx(v)} y={height - 20} textAnchor="middle">{(v * 100).toFixed(0)}%</text>
            </g>
          ))}
          <text x={M.l + iw / 2} y={height - 2} textAnchor="middle">Debt-to-asset ratio</text>
          <text transform={`translate(12 ${M.t + ih / 2}) rotate(-90)`} textAnchor="middle">Return on assets</text>
          {/* non-financial thresholds */}
          <line className="thr" x1={sx(0.68)} x2={sx(0.68)} y1={M.t} y2={M.t + ih} />
          <line className="thr" x1={sx(0.8)} x2={sx(0.8)} y1={M.t} y2={M.t + ih} />
          <line className="thr" x1={M.l} x2={width - M.r} y1={sy(0.02)} y2={sy(0.02)} />
          <text x={sx(0.68) + 6} y={M.t + 10}>Medium above 68%</text>
          <text x={sx(0.8) + 6} y={M.t + 24}>High above 80%</text>
          {pts.map((p) => {
            const s = RISK_SLUG[p.risk]
            const fill = `var(--${s === 'na' ? 'na' : s})`
            const on = p.company === selected, h = p.company === hover
            const x = sx(p.debt_ratio as number), y = sy(p.roa as number)
            const fin = p.sector.startsWith('Financial')
            return (
              <g key={p.company} style={{ cursor: 'pointer' }} onClick={() => onSelect(p.company)}
                 onPointerEnter={() => setHover(p.company)} onPointerLeave={() => setHover(null)}
                 tabIndex={0} role="button" aria-label={`${p.short ?? p.company}: ${p.risk}`}
                 onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(p.company) } }}>
                <circle cx={x} cy={y} r={16} fill="transparent" />
                {fin
                  ? <rect x={x - 5.5} y={y - 5.5} width={11} height={11} rx={2} fill={fill} fillOpacity={0.9} stroke="var(--surface)" strokeWidth={1.5} />
                  : <circle cx={x} cy={y} r={on || h ? 7 : 6} fill={fill} fillOpacity={0.9} stroke="var(--surface)" strokeWidth={1.5} />}
                {on && <circle cx={x} cy={y} r={11} fill="none" stroke="var(--ink)" strokeWidth={1.5} />}
                {(labelled.has(p.company) || on || h) && (
                  <text x={x + 12} y={y + 4} style={{ fill: on || h ? 'var(--ink)' : undefined }}>{p.short ?? p.company.split(' ')[0]}</text>
                )}
              </g>
            )
          })}
        </svg>
      )}
      {hov && (
        <div className="tip on" style={{ left: Math.min(Math.max(sx(hov.debt_ratio as number), 90), width - 90), top: sy(hov.roa as number) - 14 }}>
          <div>{hov.company}</div>
          <div className="t-sub">Debt-to-asset <b>{((hov.debt_ratio as number) * 100).toFixed(1)}%</b> · ROA <b>{((hov.roa as number) * 100).toFixed(1)}%</b></div>
        </div>
      )}
    </div>
  )
}

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]): { data: T | null; error: string | null; loading: boolean } {
  const [state, set] = useState<{ data: T | null; error: string | null; loading: boolean }>({ data: null, error: null, loading: true })
  useEffect(() => {
    let live = true
    set((s) => ({ ...s, loading: true, error: null }))
    fn().then((data) => live && set({ data, error: null, loading: false }))
      .catch((e) => live && set({ data: null, error: String(e.message ?? e), loading: false }))
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return state
}
