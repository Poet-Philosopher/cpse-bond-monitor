import { useMemo, useState } from 'react'
import { ChevronDown, Info, Search } from 'lucide-react'
import { api, dateLabel } from '../lib'
import { useAsync } from '../components'
import CountUp from '../bits/CountUp'

interface Issuance {
  cpse_issuer: string; ticker?: string; proposed_issue_size_cr: number | null; tenor_years: number[] | number | null
  coupon_bidding_date: string | null; closing_date?: string | null; rating_agency: string; rationale_summary: string; source?: string
}

export function Pipeline() {
  const { data, error } = useAsync(() => api<{ meta: Record<string, string>; issuances: Issuance[] }>('/api/pipeline'), [])
  if (error) return <p className="empty">{error}</p>
  if (!data) return <div className="skel" style={{ height: 320 }} />
  const rows = data.issuances
  const total = rows.reduce((s, r) => s + (r.proposed_issue_size_cr ?? 0), 0)
  const tenor = (t: Issuance['tenor_years']) => (Array.isArray(t) ? t : t != null ? [t] : [])

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Primary pipeline</h1>
          <p>Curated bond and NCD issuances · last verified {dateLabel(data.meta.last_manually_verified)}</p>
        </div>
      </header>
      <div className="note"><Info /><span>{data.meta.description}</span></div>

      <section className="stats" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' }}>
        <div className="stat lead">
          <span className="label">Sourced issuance</span>
          <span className="v">₹<CountUp to={total} separator="," duration={1} /> cr</span>
          <span className="d">Sum of proposed issue sizes</span>
        </div>
        <div className="stat">
          <span className="label">Ledger entries</span>
          <span className="v"><CountUp to={rows.length} duration={0.8} /></span>
          <span className="d">Each with a dated source</span>
        </div>
      </section>

      <section className="card" style={{ marginBottom: 16 }}>
        <div className="card-head"><div><h2>Issuances</h2></div></div>
        <div className="tbl-wrap">
          <table className="tbl">
            <thead>
              <tr>
                <th>Issuer</th><th className="r">Size</th><th>Tenor</th><th>Bidding date</th><th>Rating agency</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.cpse_issuer + r.coupon_bidding_date}>
                  <td>{r.cpse_issuer}</td>
                  <td className="r m num">{r.proposed_issue_size_cr != null ? `₹${r.proposed_issue_size_cr.toLocaleString('en-IN')} cr` : '–'}</td>
                  <td><span style={{ display: 'inline-flex', gap: 4 }}>{tenor(r.tenor_years).map((t) => <span className="chip" key={t}>{t}y</span>)}</span></td>
                  <td className="num">{dateLabel(r.coupon_bidding_date)}</td>
                  <td className="muted">{r.rating_agency}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="card-head"><div><h2>Rating rationale</h2><p>Summaries as recorded in the ledger</p></div></div>
        {rows.map((r) => (
          <details className="disc" key={r.cpse_issuer + r.coupon_bidding_date}>
            <summary><span>{r.cpse_issuer} <span className="muted">· {dateLabel(r.coupon_bidding_date)}</span></span><ChevronDown /></summary>
            <div className="body">{r.rationale_summary}<span className="src">Source: {r.source ?? 'Not cited'}</span></div>
          </details>
        ))}
      </section>
    </>
  )
}

interface PolicyRow { company: string; ticker: string | null; flag: number | null; Status: string; verified?: boolean; note?: string }

export function Policy() {
  const { data, error } = useAsync(() => api<{
    meta: Record<string, string>; legend: Record<string, string>; counts: Record<string, number>; verified: number; issuers: PolicyRow[]
  }>('/api/policy'), [])
  const [q, setQ] = useState('')
  const rows = useMemo(
    () => (data?.issuers ?? []).filter((r) => (r.company + ' ' + (r.ticker ?? '')).toLowerCase().includes(q.toLowerCase())),
    [data, q],
  )
  if (error) return <p className="empty">{error}</p>
  if (!data) return <div className="skel" style={{ height: 320 }} />

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Policy tracker</h1>
          <p>Strategic disinvestment status for {data.issuers.length} bond issuers · last verified {dateLabel(data.meta.last_manually_verified)}</p>
        </div>
      </header>
      <div className="note"><Info /><span>{data.meta.description}</span></div>

      <section className="flagbar" aria-label="Policy flag counts">
        {Object.entries(data.legend).map(([k, label]) => (
          <div key={k}>
            <span className="label mono" style={{ fontSize: 12 }}>Flag {k}</span>
            <b><CountUp to={data.counts[k] ?? 0} duration={0.8} /></b>
            <span>{label}</span>
          </div>
        ))}
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <h2>All tracked issuers</h2>
            <p>{data.verified} of {data.issuers.length} entries were individually fact-checked; the rest default to Flag 0 by base rate</p>
          </div>
          <label className="search">
            <Search />
            <input placeholder="Search" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search issuers" />
          </label>
        </div>
        <div className="tbl-wrap">
          <table className="tbl">
            <thead><tr><th>Issuer</th><th>Ticker</th><th>Flag</th><th>Status</th><th>Verified</th><th>Note</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.company}>
                  <td>{r.company}</td>
                  <td className="m">{r.ticker?.replace('.NS', '') ?? '–'}</td>
                  <td><span className="chip">{r.flag}</span></td>
                  <td>{r.Status}</td>
                  <td>{r.verified ? <span className="tag low"><i className="dot low" />Yes</span> : <span className="muted">No</span>}</td>
                  <td className="muted" style={{ maxWidth: 420, fontSize: 13, lineHeight: '20px' }}>{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && <p className="empty">No issuer matches “{q}”.</p>}
        </div>
      </section>
    </>
  )
}
