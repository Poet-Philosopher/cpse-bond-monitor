import { useMemo } from 'react'
import { api, pct, RISK_ORDER, RISK_SLUG, type Meta, type Summary } from '../lib'
import { UniverseMap, useAsync } from '../components'
import CountUp from '../bits/CountUp'

export default function Overview({ onSelect }: { onSelect: (c: string) => void }) {
  const { data: items, error } = useAsync(() => api<Summary[]>('/api/issuers'), [])
  const { data: meta } = useAsync(() => api<Meta>('/api/meta'), [])

  const counts = useMemo(() => {
    const c = { 'Low Risk': 0, 'Medium Risk': 0, 'High Risk': 0, 'Insufficient Data': 0 } as Record<string, number>
    items?.forEach((i) => { c[i.risk] = (c[i.risk] ?? 0) + 1 })
    return c
  }, [items])

  const ranked = useMemo(
    () => [...(items ?? [])].sort((a, b) => RISK_ORDER[a.risk] - RISK_ORDER[b.risk] || (b.debt_ratio ?? -1) - (a.debt_ratio ?? -1)),
    [items],
  )

  if (error) return <p className="empty">Could not reach the API. {error}</p>

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Overview</h1>
          <p>
            {meta ? `${meta.with_data} of ${meta.tracked_issuers} tracked issuers have financials · ` : ''}
            latest fiscal period per issuer
          </p>
        </div>
      </header>

      <section className="stats" aria-label="Risk distribution">
        <div className="stat lead">
          <span className="label">Issuers with financials</span>
          <span className="v">{meta ? <CountUp to={meta.with_data} duration={1} /> : '–'}</span>
          <span className="d">of {meta?.tracked_issuers ?? 37} tracked</span>
        </div>
        {(['Low Risk', 'Medium Risk', 'High Risk'] as const).map((r) => (
          <div className="stat" key={r}>
            <span className="label" style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <i className={`dot ${RISK_SLUG[r]}`} /> {r}
            </span>
            <span className="v">{items ? <CountUp to={counts[r]} duration={1} /> : '–'}</span>
            <span className="d">{items ? `${Math.round((counts[r] / Math.max(items.length, 1)) * 100)}% of covered issuers` : ' '}</span>
          </div>
        ))}
      </section>

      <div className="grid g-main">
        <section className="card">
          <div className="card-head">
            <div>
              <h2>Risk map</h2>
              <p>Debt-to-asset ratio against return on assets. Select an issuer to open its analysis.</p>
            </div>
            <div className="legend" aria-label="Legend">
              <span><i className="dot low" /> Low</span>
              <span><i className="dot med" /> Medium</span>
              <span><i className="dot high" /> High</span>
              <span><i style={{ background: 'var(--ink-3)', borderRadius: 2 }} /> Financial issuer</span>
            </div>
          </div>
          {items ? <UniverseMap items={items} onSelect={onSelect} /> : <div className="skel" style={{ height: 440 }} />}
          <p className="label" style={{ marginTop: 12 }}>
            Guide lines show the non-financial thresholds. Lenders such as PFC, REC and IRFC are scored on NBFC thresholds, where 80 to 90% leverage is normal.
          </p>
        </section>

        <section className="card">
          <div className="card-head">
            <div>
              <h2>Issuers by risk</h2>
              <p>Debt-to-asset ratio, highest risk first</p>
            </div>
          </div>
          <div className="rank rank-scroll">
            {ranked.map((i) => (
              <button key={i.company} className="rank-row" onClick={() => onSelect(i.company)} title={i.company}>
                <i className={`dot ${RISK_SLUG[i.risk]}`} />
                <span className="tk">{i.short ?? i.company.split(' ').slice(0, 2).join(' ')}</span>
                <span className="bar"><i style={{ width: `${Math.min((i.debt_ratio ?? 0) * 100, 100)}%` }} /></span>
                <span className="val">{pct(i.debt_ratio, 0)}</span>
              </button>
            ))}
          </div>
        </section>
      </div>
    </>
  )
}
