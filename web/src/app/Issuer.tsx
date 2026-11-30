import { useEffect, useMemo, useRef, useState } from 'react'
import { Download, Info, X, ChevronDown } from 'lucide-react'
import {
  api, crore, dateLabel, fy, mult, num, pct, RISK_SLUG,
  type CalRow, type Detail, type Meta, type Stress,
} from '../lib'
import { LineChart, RiskTag, Select, Seg, useAsync } from '../components'

type Metric = 'debt_ratio' | 'roa' | 'asset_turnover'
const METRIC_LABEL: Record<Metric, string> = { debt_ratio: 'Debt-to-asset', roa: 'Return on assets', asset_turnover: 'Asset turnover' }

export default function Issuer({ company, setCompany }: { company: string; setCompany: (c: string) => void }) {
  const { data: meta } = useAsync(() => api<Meta>('/api/meta'), [])
  const years = meta?.fiscal_years ?? []
  const [lo, setLo] = useState<number | null>(null)
  const [hi, setHi] = useState<number | null>(null)
  const range = lo && hi ? `&lo=${lo}&hi=${hi}` : ''
  const { data: d, error, loading } = useAsync(
    () => api<Detail>(`/api/issuer?company=${encodeURIComponent(company)}${range}`), [company, lo, hi],
  )
  const [metric, setMetric] = useState<Metric>('debt_ratio')

  const chartSeries = useMemo(() => {
    if (!d) return []
    return [{
      id: metric, label: METRIC_LABEL[metric], color: 'var(--accent)',
      points: d.history.map((h) => ({ x: new Date(h.period).getTime(), y: h[metric] })),
    }]
  }, [d, metric])

  const yFmt = metric === 'asset_turnover' ? (v: number) => `${v.toFixed(1)}x` : (v: number) => `${(v * 100).toFixed(0)}%`
  const refs = d && metric === 'debt_ratio'
    ? [{ y: d.thresholds.debt_ratio.medium, label: 'Medium' }, { y: d.thresholds.debt_ratio.high, label: 'High' }]
    : d && metric === 'roa' ? [{ y: d.thresholds.roa.medium, label: 'Medium below' }] : []

  return (
    <>
      <header className="page-head">
        <div>
          <h1>{d ? d.company : company}</h1>
          <p>
            {d?.ticker ? <span className="mono">{d.ticker.replace('.NS', '')} · </span> : 'No listed equity · '}
            {d ? `${d.sector} · latest fiscal period ${dateLabel(d.period)}` : 'Loading'}
          </p>
        </div>
        <div className="controls">
          <Select label="Issuer" wide value={company} onChange={setCompany}
            options={(meta?.companies ?? [company]).map((c) => ({ value: c, label: c }))} />
          <Select label="From" value={lo ?? years[0] ?? ''} onChange={(v) => setLo(+v)} options={years.map((y) => ({ value: y, label: `FY${y}` }))} />
          <Select label="To" value={hi ?? years[years.length - 1] ?? ''} onChange={(v) => setHi(+v)} options={years.map((y) => ({ value: y, label: `FY${y}` }))} />
        </div>
      </header>

      {error && <p className="empty">{error.includes('404') ? 'No data for this issuer in the selected years.' : error}</p>}
      {!d && loading && <div className="skel" style={{ height: 360 }} />}
      {d && (
        <div style={{ opacity: loading ? 0.6 : 1, transition: 'opacity 120ms' }}>
          {d.data_note && <div className="note"><Info /><span>{d.data_note}</span></div>}

          <section className="stats" aria-label="Key metrics">
            <div className="stat lead">
              <span className="label">Predicted risk</span>
              <span className="v" style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                <i className={`dot ${RISK_SLUG[d.risk]}`} style={{ width: 12, height: 12, boxShadow: d.risk === 'Insufficient Data' ? 'inset 0 0 0 1.5px #aab' : undefined }} />
                {d.risk === 'Insufficient Data' ? 'No data' : d.risk.replace(' Risk', '')}
              </span>
              <span className="d">{d.confidence != null ? `${pct(d.confidence)} model confidence` : 'Rule-based label'}</span>
            </div>
            <div className="stat">
              <span className="label">Debt-to-asset ratio</span>
              <span className="v">{pct(d.debt_ratio)}</span>
              <span className="d">Medium above {pct(d.thresholds.debt_ratio.medium, 0)}</span>
            </div>
            <div className="stat">
              <span className="label">Return on assets</span>
              <span className="v">{pct(d.roa)}</span>
              <span className="d">Medium below {pct(d.thresholds.roa.medium, 0)}</span>
            </div>
            <div className="stat">
              <span className="label">Asset turnover</span>
              <span className="v">{mult(d.asset_turnover)}</span>
              <span className="d">Revenue ÷ total assets</span>
            </div>
          </section>

          <div className="grid g-main">
            <section className="card">
              <div className="card-head">
                <div><h2>Ratio trend</h2><p>Annual, by fiscal period end</p></div>
                <Seg label="Metric" value={metric} onChange={setMetric}
                  options={(Object.keys(METRIC_LABEL) as Metric[]).map((m) => ({ value: m, label: METRIC_LABEL[m] }))} />
              </div>
              {d.history.length < 2
                ? <p className="empty">Not enough fiscal periods for a trend.</p>
                : <LineChart series={chartSeries} yFormat={yFmt} xFormat={(x) => fy(new Date(x).toISOString())} refLines={refs} zeroLine height={320} />}
            </section>

            <section className="card pred">
              <div>
                <h2 style={{ fontSize: 16, fontWeight: 500 }}>Model assessment</h2>
                <div className="pred-meta" style={{ marginTop: 2 }}>Random forest on three ratios, sector-aware labels</div>
              </div>
              <dl className="kv">
                <div><dt>Rule-based label</dt><dd><RiskTag risk={d.rule_risk} /></dd></div>
                <div><dt>Model hold-out accuracy</dt><dd>{pct(d.model_accuracy)}</dd></div>
                <div><dt>Sector class</dt><dd>{d.sector}</dd></div>
                <div><dt>Total assets</dt><dd>{crore(d.total_assets)}</dd></div>
                <div><dt>Net income</dt><dd>{crore(d.net_income)}</dd></div>
              </dl>
              <ZScore d={d} />
            </section>
          </div>

          <StressTest d={d} />

          <div className="grid g-even">
            <Agency d={d} />
            <Memo d={d} />
          </div>

          <Peers company={company} companies={meta?.companies ?? []} />

          <div className="grid g-even">
            <Calibration />
            <Drift d={d} />
          </div>

          <section className="card">
            <details className="disc" style={{ borderTop: 0 }}>
              <summary><span>Raw data for this issuer</span><ChevronDown /></summary>
              <div className="tbl-wrap">
                <table className="tbl">
                  <thead><tr><th>Period</th><th className="r">Assets</th><th className="r">Liabilities</th><th className="r">Revenue</th><th className="r">Net income</th><th className="r">Debt/asset</th><th className="r">ROA</th><th>Label</th></tr></thead>
                  <tbody>
                    {d.raw.map((r, i) => (
                      <tr key={i}>
                        <td className="m">{String(r.fiscal_period_end)}</td>
                        <td className="r m">{crore(r.total_assets as number)}</td>
                        <td className="r m">{crore(r.total_liabilities as number)}</td>
                        <td className="r m">{crore(r.total_revenue as number)}</td>
                        <td className="r m">{crore(r.net_income as number)}</td>
                        <td className="r m">{pct(r.debt_to_asset_ratio as number)}</td>
                        <td className="r m">{pct(r.roa as number)}</td>
                        <td><RiskTag risk={String(r.Risk_Category)} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </section>
        </div>
      )}
    </>
  )
}

function ZScore({ d }: { d: Detail }) {
  const z = d.z_score
  const pos = z == null ? 0 : Math.min(Math.max(z / 5, 0), 1) * 100
  const disagrees = z != null && ((d.risk === 'Low Risk' && z < 2.6) || (d.risk === 'High Risk' && z > 2.6))
  const wcNegative = (d.z_inputs?.working_capital ?? 0) < 0
  return (
    <div className="zscale">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
        <span style={{ fontSize: 14 }}>Altman Z-Score <span className="muted">(emerging markets)</span></span>
        <span className="serif" style={{ fontSize: 28, letterSpacing: '-0.02em' }}>{num(z)}</span>
      </div>
      {z != null ? (
        <>
          <div className="zscale-track"><span /><span /><span /><i className="zmark" style={{ left: `${pos}%` }} /></div>
          <div className="zticks"><span>0</span><span>1.1</span><span>2.6</span><span>5+</span></div>
          <div style={{ fontSize: 13, color: 'var(--ink-2)' }}>
            {d.z_zone}{d.z_source === 'audit log' ? ' · last logged value, live components unavailable' : ''}
          </div>
          {disagrees && (
            <p className="label" style={{ lineHeight: '20px' }}>
              The Z-Score and the model disagree here.
              {wcNegative ? ' Working capital is negative, which carries the largest weight in the formula and pulls the score down. Negative working capital is common in utilities and infrastructure, so read the Z-Score with caution for this issuer.' : ' Treat the Z-Score as one input alongside the model and the agency rating.'}
            </p>
          )}
        </>
      ) : (
        <p className="label" style={{ lineHeight: '20px' }}>
          Needs working capital, retained earnings, EBIT and book equity from yfinance. Unavailable for issuers without listed equity, or when the live fetch is offline.
        </p>
      )}
    </div>
  )
}

function StressTest({ d }: { d: Detail }) {
  const [bps, setBps] = useState(50)
  const [rev, setRev] = useState(0)
  const [s, setS] = useState<Stress | null>(null)
  const seq = useRef(0)
  useEffect(() => {
    const id = ++seq.current
    const t = setTimeout(() => {
      api<Stress>('/api/stress', { method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ company: d.company, interest_bps: bps, revenue_pct: rev }) })
        .then((r) => id === seq.current && setS(r)).catch(() => {})
    }, 120)
    return () => clearTimeout(t)
  }, [d.company, bps, rev])

  const dRoa = s?.roa != null && d.roa != null ? s.roa - d.roa : null
  const dZ = s?.zscore != null && d.z_score != null && d.z_source === 'components' ? s.zscore - d.z_score : null

  return (
    <section className="card" style={{ marginBottom: 16 }}>
      <div className="card-head">
        <div>
          <h2>Stress test</h2>
          <p>Single-period P&amp;L shock with constant margins. Directional, not a forecast.</p>
        </div>
      </div>
      <div className="sliders">
        <div>
          <div className="slider-top"><label htmlFor="bps">Interest-rate shock</label><b>+{bps} bps</b></div>
          <input id="bps" type="range" min={50} max={300} step={25} value={bps} onChange={(e) => setBps(+e.target.value)} />
        </div>
        <div>
          <div className="slider-top"><label htmlFor="rev">Revenue shock</label><b>{rev > 0 ? '+' : ''}{rev}%</b></div>
          <input id="rev" type="range" min={-30} max={10} step={5} value={rev} onChange={(e) => setRev(+e.target.value)} />
        </div>
      </div>
      {!s ? <div className="skel" style={{ height: 88 }} /> : !s.available ? (
        <p className="empty">{s.reason}</p>
      ) : (
        <>
          <div className="win-stats" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))' }}>
            <div className="win-stat"><span className="label">Debt-to-asset</span><b>{pct(s.debt_ratio)}</b></div>
            <div className="win-stat"><span className="label">Stressed ROA</span><b>{pct(s.roa)}</b>
              {dRoa != null && <span className={`delta ${dRoa < 0 ? 'down' : 'up'}`}>{dRoa > 0 ? '+' : ''}{(dRoa * 100).toFixed(2)} pts vs base</span>}</div>
            <div className="win-stat"><span className="label">Stressed Z-Score</span><b>{num(s.zscore)}</b>
              {dZ != null && <span className={`delta ${dZ < 0 ? 'down' : 'up'}`}>{dZ > 0 ? '+' : ''}{dZ.toFixed(2)} vs base</span>}</div>
            <div className="win-stat"><span className="label">New risk rating</span><b style={{ fontSize: 18, lineHeight: '28px' }}><RiskTag risk={s.risk} /></b></div>
          </div>
          {s.z_note && <p className="label" style={{ marginTop: 12 }}>{s.z_note}</p>}
        </>
      )}
    </section>
  )
}

function Agency({ d }: { d: Detail }) {
  return (
    <section className="card">
      <div className="card-head"><div><h2>Agency calibration</h2><p>Model prediction against the rating on file</p></div></div>
      {!d.agency ? (
        <p className="empty" style={{ padding: 0 }}>No agency rating on file for this issuer. It is left out of calibration rather than assumed.</p>
      ) : (
        <>
          <dl className="kv">
            <div><dt>Model</dt><dd><RiskTag risk={d.risk} /></dd></div>
            <div><dt>Agency</dt><dd style={{ maxWidth: '60%' }}>{d.agency.rating}</dd></div>
            <div><dt>Agreement</dt><dd>{d.agency.match ? <span className="tag low"><i className="dot low" />Match</span> : <span className="tag high"><i className="dot high" />Mismatch</span>}</dd></div>
            <div><dt>Sourcing</dt><dd>{d.agency.confidence}</dd></div>
          </dl>
          <p className="label" style={{ marginTop: 16, lineHeight: '20px' }}>{d.agency.source}</p>
          {d.agency.confidence === 'inferred' && (
            <p className="label" style={{ marginTop: 8, lineHeight: '20px' }}>This rating was inferred from issuer-class precedent, not re-confirmed. Read the match with less weight.</p>
          )}
        </>
      )}
    </section>
  )
}

function Memo({ d }: { d: Detail }) {
  const download = () => {
    const url = URL.createObjectURL(new Blob([d.cam], { type: 'text/markdown' }))
    const a = document.createElement('a'); a.href = url; a.download = d.cam_filename; a.click(); URL.revokeObjectURL(url)
  }
  return (
    <section className="card">
      <div className="card-head"><div><h2>Credit appraisal memo</h2><p>One page for an investment committee note, generated from the figures on this screen</p></div></div>
      <button className="btn btn-primary" onClick={download}><Download /> Download memo (.md)</button>
      <details className="disc" style={{ marginTop: 20 }}>
        <summary><span>Preview</span><ChevronDown /></summary>
        <pre style={{ margin: 0, font: '12px/18px var(--mono)', whiteSpace: 'pre-wrap', color: 'var(--ink-2)', maxHeight: 280, overflow: 'auto' }}>{d.cam}</pre>
      </details>
      <p className="label" style={{ marginTop: 12, lineHeight: '20px' }}>A drafting aid, not a substitute for analyst review. Verify every figure against source documents.</p>
    </section>
  )
}

function Peers({ company, companies }: { company: string; companies: string[] }) {
  const [peers, setPeers] = useState<string[]>([])
  useEffect(() => { setPeers([company]) }, [company])
  const qs = peers.map((p) => `c=${encodeURIComponent(p)}`).join('&')
  const { data } = useAsync(() => (peers.length >= 2 ? api<{ company: string; short: string; debt_ratio: number | null; asset_turnover: number | null; roa: number | null; z_score: number | null }[]>(`/api/compare?${qs}`) : Promise.resolve(null)), [qs])
  const metrics: { key: 'debt_ratio' | 'asset_turnover' | 'roa' | 'z_score'; label: string; fmt: (v: number | null) => string }[] = [
    { key: 'debt_ratio', label: 'Debt-to-asset', fmt: (v) => pct(v) },
    { key: 'asset_turnover', label: 'Asset turnover', fmt: mult },
    { key: 'roa', label: 'Return on assets', fmt: (v) => pct(v) },
    { key: 'z_score', label: 'Z-Score', fmt: (v) => num(v) },
  ]
  return (
    <section className="card" style={{ marginBottom: 16 }}>
      <div className="card-head"><div><h2>Peer comparison</h2><p>Up to three issuers, latest fiscal period</p></div></div>
      <div className="peers">
        {peers.map((p) => (
          <span className="peer-chip" key={p}>{p}
            {peers.length > 1 && <button aria-label={`Remove ${p}`} onClick={() => setPeers(peers.filter((x) => x !== p))}><X size={12} /></button>}
          </span>
        ))}
        {peers.length < 3 && (
          <Select value="" onChange={(v) => v && setPeers([...peers, v])}
            options={[{ value: '', label: 'Add issuer' }, ...companies.filter((c) => !peers.includes(c)).map((c) => ({ value: c, label: c }))]} />
        )}
      </div>
      {peers.length < 2 || !data ? (
        <p className="empty" style={{ padding: 0 }}>Add at least one more issuer for a side-by-side comparison.</p>
      ) : (
        <div className="peer-metrics">
          {metrics.map((m) => {
            const max = Math.max(...data.map((r) => Math.abs((r[m.key] as number) ?? 0)), 1e-9)
            return (
              <div className="pm" key={m.key}>
                <h3>{m.label}</h3>
                {data.map((r) => (
                  <div className="pm-row" key={r.company}>
                    <span className="tk">{r.short}</span>
                    <span className="pm-bar"><i style={{ width: `${(Math.abs((r[m.key] as number) ?? 0) / max) * 100}%` }} /></span>
                    <span className="pm-val">{m.fmt(r[m.key])}</span>
                  </div>
                ))}
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}

function Calibration() {
  const { data } = useAsync(() => api<{ rows: CalRow[]; accuracy: number | null; n: number; tickered_total: number }>('/api/calibration'), [])
  return (
    <section className="card">
      <div className="card-head">
        <div><h2>Model against agencies</h2><p>{data ? `${data.n} issuers with a rating on file, out of ${data.tickered_total} listed. Small hand-curated sample, not a backtest.` : ' '}</p></div>
        {data?.accuracy != null && <span className="serif" style={{ fontSize: 32, letterSpacing: '-0.02em' }}>{pct(data.accuracy, 0)}</span>}
      </div>
      <div className="tbl-wrap">
        <table className="tbl">
          <thead><tr><th>Ticker</th><th>Model</th><th>Agency bucket</th><th className="r">Match</th></tr></thead>
          <tbody>
            {data?.rows.map((r) => (
              <tr key={r.ticker}>
                <td className="m">{r.short}</td>
                <td><RiskTag risk={r.model} /></td>
                <td className="muted">{r.agency_bucket.replace(' Risk', '')}</td>
                <td className="r">{r.match ? <i className="dot low" /> : <i className="dot high" />}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function Drift({ d }: { d: Detail }) {
  const pts = d.drift.filter((r) => r.z_score != null).map((r) => ({ x: new Date(r.timestamp).getTime(), y: r.z_score }))
  return (
    <section className="card">
      <div className="card-head"><div><h2>Rating drift and audit trail</h2><p>What this monitor predicted for this issuer across logged runs</p></div></div>
      {d.drift.length === 0 ? (
        <p className="empty" style={{ padding: 0 }}>No earlier predictions logged yet. Open this issuer again after the next data refresh.</p>
      ) : (
        <>
          {pts.length > 1 && (
            <LineChart series={[{ id: 'z', label: 'Z-Score', color: 'var(--accent)', points: pts }]} height={180}
              yFormat={(v) => v.toFixed(1)} xFormat={(x) => new Date(x).toLocaleDateString('en-GB', { day: '2-digit', month: 'short' })} />
          )}
          <div className="tbl-wrap" style={{ marginTop: pts.length > 1 ? 16 : 0 }}>
            <table className="tbl">
              <thead><tr><th>Logged</th><th>Prediction</th><th className="r">Z-Score</th><th className="r">Confidence</th></tr></thead>
              <tbody>
                {d.drift.slice(-6).reverse().map((r, i) => (
                  <tr key={i}>
                    <td className="m">{r.timestamp.replace('T', ' ').slice(0, 16)}</td>
                    <td><RiskTag risk={r.predicted_risk} /></td>
                    <td className="r m">{num(r.z_score)}</td>
                    <td className="r m">{pct(r.confidence, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}
