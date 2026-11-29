import { useEffect, useState } from 'react'

export type Risk = 'Low Risk' | 'Medium Risk' | 'High Risk' | 'Insufficient Data'

export interface Summary {
  company: string; ticker: string | null; short: string | null; sector: string
  period: string | null
  total_assets: number | null; total_liabilities: number | null
  total_revenue: number | null; net_income: number | null
  debt_ratio: number | null; asset_turnover: number | null; roa: number | null
  risk: Risk; confidence: number | null; rule_risk: Risk
  z_score: number | null; z_zone: string; z_source: string | null
  agency_rating: string | null; agency_confidence: string | null; periods: number
}

export interface Meta {
  tracked_issuers: number; dual_listed: number; debt_only: number; with_data: number; tickered: number
  model_accuracy: number | null; calibration_accuracy: number | null; calibration_n: number
  fiscal_years: number[]; companies: string[]; source_note: string
}

export interface Detail extends Summary {
  model_accuracy: number | null
  z_inputs: Record<string, number | null> | null
  agency: null | { rating: string; confidence: string; source: string; bucket: string; match: boolean }
  data_note: string | null
  history: { period: string; debt_ratio: number | null; asset_turnover: number | null; roa: number | null }[]
  drift: { timestamp: string; predicted_risk: string; z_score: number | null; confidence: number | null }[]
  cam: string; cam_filename: string
  raw: Record<string, string | number | null>[]
  thresholds: { debt_ratio: { medium: number; high: number }; roa: { medium: number; high: number } }
}

export interface Stress {
  available: boolean; reason?: string
  debt_ratio: number | null; roa: number | null; zscore: number | null; risk: Risk
  base: { debt_ratio: number | null; roa: number | null; zscore: number | null }
  z_note: string | null
}

export interface CalRow {
  ticker: string; short: string; company: string; model: Risk; agency_bucket: string
  agency_rating: string; confidence: string; match: boolean
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init)
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}

// ---- formatting (one format everywhere) -------------------------------------------
export const pct = (v: number | null | undefined, d = 1) => (v == null ? '–' : `${(v * 100).toFixed(d)}%`)
export const mult = (v: number | null | undefined) => (v == null ? '–' : `${v.toFixed(2)}x`)
export const num = (v: number | null | undefined, d = 2) => (v == null ? '–' : v.toFixed(d))
/** rupees -> crore, Indian digit grouping */
export const crore = (v: number | null | undefined) =>
  v == null ? '–' : `₹${Math.round(v / 1e7).toLocaleString('en-IN')} cr`
export const dateLabel = (s: string | null | undefined) =>
  !s ? '–' : new Date(s).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
export const fy = (s: string) => `FY${String(new Date(s).getFullYear()).slice(2)}`

export const RISK_SLUG: Record<string, string> = {
  'Low Risk': 'low', 'Medium Risk': 'med', 'High Risk': 'high', 'Insufficient Data': 'na',
}
export const RISK_SHORT: Record<string, string> = {
  'Low Risk': 'Low', 'Medium Risk': 'Medium', 'High Risk': 'High', 'Insufficient Data': 'No data',
}
export const RISK_ORDER: Record<string, number> = { 'High Risk': 0, 'Medium Risk': 1, 'Low Risk': 2, 'Insufficient Data': 3 }

export function useHashRoute(): [string, (r: string) => void] {
  const get = () => window.location.hash.replace(/^#/, '') || '/'
  const [route, setRoute] = useState(get)
  useEffect(() => {
    const on = () => { setRoute(get()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return [route, (r: string) => { window.location.hash = r }]
}
