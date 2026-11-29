import { useState } from 'react'
import { Activity, CalendarClock, Flag, LayoutGrid, ArrowLeft } from 'lucide-react'
import { Brand } from '../Landing'
import Overview from './Overview'
import Issuer from './Issuer'
import { Pipeline, Policy } from './Ledgers'

const NAV = [
  { to: '/app', label: 'Overview', icon: LayoutGrid },
  { to: '/app/issuer', label: 'Issuer analysis', icon: Activity },
  { to: '/app/pipeline', label: 'Primary pipeline', icon: CalendarClock },
  { to: '/app/policy', label: 'Policy tracker', icon: Flag },
]

export default function Shell({ route, go }: { route: string; go: (r: string) => void }) {
  const [selected, setSelected] = useState('NTPC Ltd')
  const pick = (c: string) => { setSelected(c); go('/app/issuer') }

  const links = NAV.map((n) => (
    <a key={n.to} href={`#${n.to}`} className={`nav-item ${route === n.to ? 'active' : ''}`} aria-current={route === n.to ? 'page' : undefined}>
      <n.icon /> {n.label}
    </a>
  ))

  return (
    <div className="app">
      <aside className="side">
        <Brand />
        <div className="side-label">Monitor</div>
        <nav className="side-nav" aria-label="Monitor">{links}</nav>
        <div className="side-foot">
          <span>Pipeline and policy ledgers are curated by hand, not live exchange or DIPAM feeds.</span>
          <a href="#/"><ArrowLeft size={14} /> Back to overview</a>
        </div>
      </aside>
      <div className="main">
        <div className="mobile-bar">
          <Brand />
          {links}
        </div>
        <div className="main-in">
          {route === '/app' && <Overview onSelect={pick} />}
          {route === '/app/issuer' && <Issuer company={selected} setCompany={setSelected} />}
          {route === '/app/pipeline' && <Pipeline />}
          {route === '/app/policy' && <Policy />}
        </div>
      </div>
    </div>
  )
}
