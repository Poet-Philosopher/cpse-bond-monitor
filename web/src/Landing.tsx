import { useEffect, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import BlurText from './bits/BlurText'
import CountUp from './bits/CountUp'
import AnimatedContent from './bits/AnimatedContent'
import { LineChart, RiskTag, useAsync } from './components'
import { api, dateLabel, fy, mult, pct, type CalRow, type Detail, type Meta } from './lib'

export function Brand({ href = '#/' }: { href?: string }) {
  return (
    <a className="brand" href={href} aria-label="CPSE Bond Monitor home">
      <span className="brand-mark">
        <svg viewBox="0 0 16 16" fill="none" stroke="#f4f3f0" strokeWidth="1.8" strokeLinecap="round"><path d="M3 12V6M6.5 12V8.5M10 12V7M13 12V3.5" /></svg>
      </span>
      CPSE Bond Monitor
    </a>
  )
}

function Nav() {
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    const on = () => setScrolled(window.scrollY > 8)
    on(); window.addEventListener('scroll', on, { passive: true })
    return () => window.removeEventListener('scroll', on)
  }, [])
  const jump = (id: string) => (e: React.MouseEvent) => { e.preventDefault(); document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' }) }
  return (
    <header className={`nav ${scrolled ? 'scrolled' : ''}`}>
      <div className="wrap nav-in">
        <Brand />
        <nav className="nav-links" aria-label="Sections">
          <a href="#coverage" onClick={jump('coverage')}>Coverage</a>
          <a href="#method" onClick={jump('method')}>Method</a>
          <a href="#calibration" onClick={jump('calibration')}>Calibration</a>
          <a href="#data" onClick={jump('data')}>Data</a>
        </nav>
        <div className="nav-end">
          <a className="btn btn-primary btn-sm" href="#/app">Open the monitor</a>
        </div>
      </div>
    </header>
  )
}

function HeroWindow() {
  const { data: d } = useAsync(() => api<Detail>('/api/issuer?company=NTPC%20Ltd&log=false'), [])
  const points = d?.history.map((h) => ({ x: new Date(h.period).getTime(), y: h.debt_ratio })) ?? []
  return (
    <AnimatedContent trigger="mount" distance={48} duration={1} delay={0.35}>
      <div className="window" role="img" aria-label="Preview of the issuer analysis screen for NTPC">
        <div className="window-bar"><i /><i /><i /><span>Issuer analysis</span></div>
        <div className="window-body">
          <div className="win-head">
            <div>
              <div className="win-title">{d?.company ?? 'NTPC Ltd'}</div>
              <div className="win-sub">{d ? `${d.sector} · fiscal period ${dateLabel(d.period)}` : ' '}</div>
            </div>
            {d && <RiskTag risk={d.risk} />}
          </div>
          <div className="win-stats">
            <div className="win-stat"><span className="label">Debt-to-asset</span><b>{pct(d?.debt_ratio)}</b></div>
            <div className="win-stat"><span className="label">Return on assets</span><b>{pct(d?.roa)}</b></div>
            <div className="win-stat"><span className="label">Asset turnover</span><b>{mult(d?.asset_turnover)}</b></div>
            <div className="win-stat"><span className="label">Model confidence</span><b>{pct(d?.confidence, 0)}</b></div>
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8, fontSize: 13 }}>
              <span>Debt-to-asset ratio</span><span className="muted">Medium above 68%</span>
            </div>
            {d && points.length > 1
              ? <LineChart height={220} series={[{ id: 'd', label: 'Debt-to-asset', color: 'var(--accent)', points }]}
                  yFormat={(v) => `${(v * 100).toFixed(0)}%`} xFormat={(x) => fy(new Date(x).toISOString())}
                  yDomain={[0.4, 0.8]} refLines={[{ y: 0.68, label: 'Medium' }]} />
              : <div className="skel" style={{ height: 220 }} />}
          </div>
        </div>
      </div>
    </AnimatedContent>
  )
}

function Hero() {
  return (
    <section className="hero">
      <div className="wrap hero-grid">
        <div className="hero-copy">
          <BlurText as="h1" text="Credit risk for India's public-sector bond issuers" trigger="load" delay={60} className="" />
          <AnimatedContent trigger="mount" distance={16} delay={0.5} duration={0.8}>
            <p className="hero-sub">
              Balance-sheet ratios, an Altman Z-Score and a sector-aware classifier for 37 central public sector enterprises, checked against CRISIL, ICRA and CARE ratings.
            </p>
            <div className="hero-actions">
              <a className="btn btn-primary" href="#/app">Open the monitor <ArrowRight /></a>
              <a className="btn btn-ghost" href="#method" onClick={(e) => { e.preventDefault(); document.getElementById('method')?.scrollIntoView({ behavior: 'smooth' }) }}>See how it scores</a>
            </div>
            <div className="hero-fact"><span className="rule" /> Issuer universe from CAG Report No. 23 of 2025</div>
          </AnimatedContent>
        </div>
        <div className="hero-stage"><HeroWindow /></div>
      </div>
    </section>
  )
}

function Coverage({ meta }: { meta: Meta | null }) {
  const cells = [
    { n: meta?.tracked_issuers ?? 37, cap: 'bond issuers tracked, from the CAG universe', suffix: '' },
    { n: meta?.dual_listed ?? 21, cap: 'with listed equity and listed debt', suffix: '' },
    { n: meta?.debt_only ?? 16, cap: 'debt-only issuers and statutory corporations', suffix: '' },
    { n: meta?.calibration_n ?? 12, cap: 'issuers with an agency rating on file', suffix: '' },
    { n: Math.round((meta?.calibration_accuracy ?? 0.917) * 100), cap: 'agreement between model and agency bucket', suffix: '%' },
  ]
  return (
    <section className="section" id="coverage">
      <div className="wrap">
        <div className="sec-head">
          <h2>One scoring method across the whole universe</h2>
          <p>From NTPC and ONGC to NHAI and BSNL, every issuer is measured the same way, with the differences between lenders and industrials handled explicitly.</p>
        </div>
        <div className="ledger">
          {cells.map((c, i) => (
            <div className="ledger-cell" key={i}>
              <span className="big"><CountUp to={c.n} suffix={c.suffix} duration={1.4} /></span>
              <span className="cap">{c.cap}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

function Method() {
  const steps = [
    ['Ratios from filings', 'Debt-to-asset, asset turnover and return on assets are computed for each fiscal year from annual balance sheets and income statements. A failed ticker is logged and skipped, never fatal.'],
    ['Sector-aware classification', 'Lenders such as PFC, REC and IRFC run 80 to 90% leverage by design, so they are scored on NBFC thresholds. A random forest then cross-checks the rule-based label.'],
    ['Altman Z-Score', 'The emerging-markets non-manufacturing variant, built from working capital, retained earnings, EBIT and book equity, with zone cut-offs at 1.1 and 2.6.'],
    ['Stress test and drift', 'Shock interest rates by 50 to 300 bps and revenue by −30% to +10%, then watch ROA, Z-Score and rating respond. Every prediction is logged, so a rating change leaves a trail.'],
  ]
  return (
    <section className="section" id="method">
      <div className="wrap">
        <div className="sec-head">
          <h2>Four checks on every issuer</h2>
          <p>Each step is a rule or a formula you can read, so an analyst can challenge any number on the screen.</p>
        </div>
        <div className="method">
          <ol className="steps">
            {steps.map(([t, p], i) => (
              <li className="step" key={t}>
                <span className="n">0{i + 1}</span>
                <div><h3>{t}</h3><p>{p}</p></div>
              </li>
            ))}
          </ol>
          <AnimatedContent distance={24}>
            <div className="formula">
              <span className="eyebrow">Altman Z-Score, emerging markets</span>
              <div className="eq">
                <i>Z</i> = 6.56<i>X</i><sub>1</sub> + 3.26<i>X</i><sub>2</sub> + 6.72<i>X</i><sub>3</sub> + 1.05<i>X</i><sub>4</sub>
              </div>
              <div className="terms">
                {[['X₁', 'Working capital ÷ total assets', '6.56'], ['X₂', 'Retained earnings ÷ total assets', '3.26'], ['X₃', 'EBIT ÷ total assets', '6.72'], ['X₄', 'Book equity ÷ total liabilities', '1.05']].map(([k, t, w]) => (
                  <div className="term" key={k}><span className="k">{k}</span><span>{t}</span><span className="w">× {w}</span></div>
                ))}
              </div>
              <div className="zbar">
                <div className="zbar-track"><span /><span /><span /></div>
                <div className="zbar-ticks">
                  <span><b>Distress</b>≤ 1.1</span><span><b>Grey</b>1.1 to 2.6</span><span><b>Safe</b>&gt; 2.6</span>
                </div>
              </div>
            </div>
          </AnimatedContent>
        </div>
      </div>
    </section>
  )
}

function Calibration({ meta }: { meta: Meta | null }) {
  const { data } = useAsync(() => api<{ rows: CalRow[]; accuracy: number; n: number }>('/api/calibration'), [])
  return (
    <section className="section" id="calibration">
      <div className="wrap calib">
        <div>
          <table className="cal-table">
            <thead><tr><th>Ticker</th><th>Model</th><th>Agency rating</th><th>Match</th></tr></thead>
            <tbody>
              {data?.rows.map((r) => (
                <tr key={r.ticker}>
                  <td>{r.short}</td>
                  <td><RiskTag risk={r.model} /></td>
                  <td className="muted">{r.agency_bucket.replace(' Risk', '')}</td>
                  <td><i className={`dot ${r.match ? 'low' : 'high'}`} /></td>
                </tr>
              )) ?? Array.from({ length: 8 }, (_, i) => <tr key={i}><td colSpan={4}><div className="skel" style={{ height: 16 }} /></td></tr>)}
            </tbody>
          </table>
        </div>
        <div className="cal-aside">
          <h3>Checked against the agencies, not only against itself</h3>
          <p>Each issuer with a CRISIL, ICRA or CARE rating on file is compared with the model’s bucket. Ratings inferred from issuer-class precedent, rather than a dated rating action, are marked as such.</p>
          <div className="big"><CountUp to={Math.round((meta?.calibration_accuracy ?? data?.accuracy ?? 0.917) * 100)} suffix="%" /></div>
          <div className="cap">Agreement across {meta?.calibration_n ?? data?.n ?? 12} issuers. A small hand-curated sample, not a backtest.</div>
        </div>
      </div>
    </section>
  )
}

function Ledgers() {
  const { data: p } = useAsync(() => api<{ issuances: { cpse_issuer: string; proposed_issue_size_cr: number; coupon_bidding_date: string | null }[] }>('/api/pipeline'), [])
  const { data: f } = useAsync(() => api<{ legend: Record<string, string>; counts: Record<string, number> }>('/api/policy'), [])
  return (
    <section className="section">
      <div className="wrap">
        <div className="sec-head">
          <h2>The primary market and the policy backdrop</h2>
          <p>Credit risk is not only ratios. New issuance and the state’s plans for each issuer change how a bond should be read.</p>
        </div>
        <div className="twoup">
          <div className="panel">
            <h3>Primary pipeline</h3>
            <p>Bond and NCD issuances with size, tenor, bidding date and the rating rationale behind them, each with a dated source.</p>
            <div className="mini">
              {p?.issuances.slice(0, 5).map((r) => (
                <div className="mini-row" key={r.cpse_issuer + r.coupon_bidding_date}>
                  <span>{r.cpse_issuer.replace(/ (Ltd|Limited)$/, '')}</span>
                  <span className="m">{r.proposed_issue_size_cr != null ? `₹${r.proposed_issue_size_cr.toLocaleString('en-IN')} cr` : '–'}</span>
                  <span className="m">{dateLabel(r.coupon_bidding_date)}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="panel">
            <h3>Privatisation flags</h3>
            <p>Where each issuer sits between retained under government control and privatised, following DIPAM’s classification.</p>
            <div className="flags">
              {f && Object.entries(f.legend).map(([k, label]) => (
                <div className="flag-row" key={k}>
                  <span className="m">Flag {k}</span><span>{label}</span><span className="m num">{f.counts[k]}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}

function Honest() {
  const items: [string, string][] = [
    ['Universe', 'Taken from CAG Report No. 23 of 2025, Annexures XVIII and XIX, then updated for IREDA’s listing and NaBFID’s new issuance.'],
    ['Financials', 'Annual statements from Yahoo Finance, about four years per issuer. NPCIL and IIFCL are sourced separately and flagged where approximate. NHAI is left blank on purpose, because its accounts do not map to total assets.'],
    ['Ledgers', 'The pipeline and policy ledgers are curated by hand and dated. They are not live exchange or DIPAM feeds.'],
    ['Risk label', 'A rule-derived screening label with a model on top. It is not a credit rating and has not been validated against defaults.'],
  ]
  return (
    <section className="section" id="data">
      <div className="wrap honest">
        <h2>What the data is, and is not</h2>
        <dl className="honest-list">
          {items.map(([k, v]) => <div className="honest-item" key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        </dl>
      </div>
    </section>
  )
}

export default function Landing() {
  const { data: meta } = useAsync(() => api<Meta>('/api/meta'), [])
  return (
    <div className="land">
      <Nav />
      <main>
        <Hero />
        <Coverage meta={meta} />
        <Method />
        <Calibration meta={meta} />
        <Ledgers />
        <Honest />
      </main>
      <section className="cta">
        <div className="wrap cta-in">
          <h2>See all issuers on a single risk map</h2>
          <a className="btn btn-primary" href="#/app">Open the monitor <ArrowRight /></a>
        </div>
      </section>
      <footer className="foot">
        <div className="wrap foot-in">
          <span>CPSE Bond Monitor</span>
          <span>A screening tool for analysts. Not investment advice.</span>
        </div>
      </footer>
    </div>
  )
}
