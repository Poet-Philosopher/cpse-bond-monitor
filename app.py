"""
============================================================================
CPSE Bond Monitor — Phase 2 (Upgraded): Credit Risk Scoring Classifier,
Altman Z-Score Engine, Stress Testing & Peer Comparison Dashboard
============================================================================

Purpose
-------
1. Load Phase 1 output, fill (not drop) missing ratios per-ticker, and
   fold in a fallback dataset so all known bond issuers are selectable.
2. Derive a rule-based Risk_Category, train a RandomForestClassifier,
   and separately compute an Altman Z-Score (EM/Non-Manufacturing
   variant) pulled live from yfinance for the fields not in the CSV.
3. Offer an interactive single-period stress test (interest-rate shock +
   revenue shock) and a 3-way peer comparison, inside a 3-tab dashboard.

DATA HONESTY NOTE — READ BEFORE DEMOING THIS
----------------------------------------------------------------------
* FALLBACK_UNLISTED_DATA below covers NHAI, BSNL, FCI, IIFCL, and NPCIL
  so they're selectable per the brief. CAG Report No. 23 of 2025 does NOT
  publish full balance sheets for these entities (it covers bond-listing
  status and governance compliance, not company financials at that
  granularity), so each entity's figures were sourced independently and
  are labelled with an honest confidence level, not presented uniformly
  as "from the CAG report":
    - NPCIL: VERIFIED against its own FY24 financials (revenue, net
      income, total assets, total equity all sourced).
    - IIFCL: PARTIALLY VERIFIED — net profit and net worth are solid
      reported figures; Total Assets is a rounded MD verbal estimate
      (~₹80,000 cr), not an audited line item.
    - BSNL: ONE verified figure (FY23 net loss, ₹8,162 cr, CAG Rpt
      23/2025 Table 1.13) — no balance sheet available.
    - NHAI: DELIBERATELY LEFT BLANK — not a missing-data gap but a
      structural incompatibility. NHAI's accounting doesn't produce a
      conventional Total Assets figure (CAG Rpt 23/2025 itself notes its
      losses are adjusted directly against fixed assets), so Altman
      Z-Score / debt-ratio math doesn't meaningfully apply to it.
    - FCI: NOT VERIFIED — its public disclosures are subsidy/procurement
      figures, not a standard corporate balance sheet.
  Re-verify all of these against each entity's own audited annual report
  before relying on this for real decisions — see the inline comments
  and `data_source` field on each entry for exact provenance.
* Altman Z-Score inputs (Working Capital, Retained Earnings, EBIT, Book
  Value of Equity) are NOT in the Phase 1 CSV, so this script fetches
  them live from yfinance at runtime for tickered companies only. This
  requires internet access when you run `streamlit run app.py` locally.
  Debt-only issuers with no equity ticker will show "Insufficient Data"
  for Z-Score — there's no yfinance data to pull.
* The stress-test model (see `compute_stress()`) is an explicitly
  SIMPLIFIED single-period P&L stress, not a bank-grade framework. It
  assumes a constant profit margin under revenue shocks and estimates
  incremental interest cost off an assumed average cost of debt (since
  actual interest expense isn't in the dataset). Read the docstring on
  `compute_stress()` for the exact assumptions before trusting the output.
* Tab 2 (bond pipeline) and Tab 3 (privatisation flags) remain CLEARLY
  LABELLED MOCK DATA as before — not sourced from live NSE-EBP/BSE-BOND
  or DIPAM feeds.
* "Risk_Category" is a rule-derived heuristic label, not a credit rating,
  and is not validated against actual bond defaults.

Requirements
------------
    pip install streamlit pandas numpy scikit-learn plotly yfinance

Run with:
    streamlit run app.py
============================================================================
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

import db as db_module

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    st.error("Plotly is required. Install it with: pip install plotly")
    st.stop()

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
except ImportError:
    st.error("scikit-learn is required. Install it with: pip install scikit-learn")
    st.stop()

# yfinance is only needed for the live Z-Score component fetch. It's
# optional at import time so the rest of the dashboard still works
# (with Z-Score showing "Insufficient Data") if it's missing or offline.
try:
    import yfinance as yf
    _YFINANCE_AVAILABLE = True
except ImportError:
    _YFINANCE_AVAILABLE = False

# Reuse the master target list from Phase 1.
try:
    from engine import DUAL_LISTED_CPSES, DEBT_ONLY_CPSES
    _ENGINE_IMPORT_OK = True
except ImportError:
    DUAL_LISTED_CPSES, DEBT_ONLY_CPSES = {}, {}
    _ENGINE_IMPORT_OK = False


# ============================================================================
# CONSTANTS
# ============================================================================

DATA_PATH = "cpse_dual_listed_financial_ratios.csv"
FEATURE_COLS = ["debt_to_asset_ratio", "asset_turnover_ratio", "roa"]
TARGET_COL = "Risk_Category"
RISK_COLORS = {
    "Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c",
    "Insufficient Data": "#95a5a6",
}
RISK_ICONS = {
    "Low Risk": "🟢", "Medium Risk": "🟠", "High Risk": "🔴", "Insufficient Data": "⚪",
}

ZSCORE_ZONES = {
    "Safe / Low Risk": "#2ecc71",
    "Grey / Medium Risk": "#f39c12",
    "Distress / High Risk": "#e74c3c",
    "Insufficient Data": "#95a5a6",
}

POLICY_FLAGS = {
    0: "Retained under Government Control",
    1: "In-Principle Approval for Strategic Sale",
    2: "PIM / EoI Issued",
    3: "Privatisation Complete",
}

DB_PATH = "cpse_bond_monitor.db"
EBP_PIPELINE_PATH = "ebp_pipeline.json"
DIPAM_STATUS_PATH = "dipam_status.json"

# --------------------------------------------------------------------------
# GROUND-TRUTH AGENCY RATINGS for Model Calibration (Tab 1).
# "confidence" reflects how this rating was sourced — NOT the rating agency's
# own confidence:
#   verified  = a specific, dated rating-action document/article found and
#               read in this research session (see "source").
#   inferred  = not individually confirmed this session, but consistent with
#               strong, well-established public precedent (large Maharatna/
#               Navratna CPSEs are near-universally AAA-rated; multiple
#               unrelated sources name the entity in an AAA PSU context).
# Entities absent from this dict were not assessed at all and are excluded
# from the confusion matrix rather than guessed.
# --------------------------------------------------------------------------
AGENCY_RATINGS: dict[str, dict] = {
    "NTPC.NS": {
        "rating": "ICRA AAA (Stable)", "confidence": "verified",
        "source": "ICRA rating rationale, 18 May 2026 — reaffirmed, rated amount enhanced.",
    },
    "PFC.NS": {
        "rating": "ICRA AAA (Stable)", "confidence": "verified",
        "source": "ICRA rating rationale re: PFC-REC merger in-principle approval, citing figures as on 31 Dec 2025.",
    },
    "RECLTD.NS": {
        "rating": "ICRA AAA (Stable) / CRISIL AAA (Stable) / CARE AAA (Stable)", "confidence": "verified",
        "source": "ICRA rating rationale (Dec 2025 data) + REC Section 85 Bonds Information Memorandum, 31 Mar 2026.",
    },
    "IFCI.NS": {
        "rating": "Weak / sub-investment-grade territory (exact current letter grade uncertain)",
        "confidence": "verified-partial",
        "source": "ICRA rating rationale, 16 Sep 2025 — Tier I capital of -23.04% as on 31 Mar 2025, net profit of only Rs 44 cr in FY25. Historical trajectory (2019-2024) moved BBB+ -> BBB with negative outlook; exact grade as of research date not independently re-confirmed due to conflicting source dates.",
    },
    "MTNL.NS": {
        "rating": "AAA(CE) on GoI-guaranteed bonds ONLY / standalone credit distressed",
        "confidence": "verified",
        "source": "India Ratings/Business Standard, Jul 2024 — MTNL failed to fund its escrow account for guaranteed bond interest, triggering the GoI guarantee; CARE downgraded MTNL's non-guaranteed instruments per a Sep 2024 BSE filing. The AAA(CE) label reflects the sovereign guarantee wrapper, not MTNL's own standalone strength.",
    },
    "ONGC.NS": {
        "rating": "AAA (typical for this issuer class)", "confidence": "inferred",
        "source": "Not individually re-confirmed this session; Maharatna national oil major, consistent with near-universal AAA precedent for this tier of CPSE.",
    },
    "IOC.NS": {
        "rating": "AAA (typical for this issuer class)", "confidence": "inferred",
        "source": "Not individually re-confirmed this session; Maharatna national oil major, consistent with near-universal AAA precedent for this tier of CPSE.",
    },
    "POWERGRID.NS": {
        "rating": "AAA (typical for this issuer class)", "confidence": "inferred",
        "source": "Only PowerGrid Infrastructure Investment Trust (a related but distinct entity) was independently confirmed AAA/Stable by CRISIL, 19 Dec 2025 — POWERGRID Ltd itself not individually re-checked, but consistent with precedent.",
    },
    "GAIL.NS": {
        "rating": "AAA (typical for this issuer class)", "confidence": "inferred",
        "source": "Not individually re-confirmed this session; Maharatna national gas major, consistent with near-universal AAA precedent for this tier of CPSE.",
    },
    "SAIL.NS": {
        "rating": "AA range (typical for this issuer class — steel sector is more cyclical than oil/gas/power)",
        "confidence": "inferred",
        "source": "Not individually re-confirmed this session — flagged as lower-confidence than the oil/gas/power Maharatnas since steel-sector CPSEs are more cyclical and less uniformly AAA.",
    },
    "IRFC.NS": {
        "rating": "AAA (typical for this issuer class)", "confidence": "inferred",
        "source": "Named explicitly alongside PFC/REC/HUDCO in multiple independent 54EC-bond and NCD sources as AAA-rated; not individually re-confirmed with a dedicated rating-action document this session.",
    },
    "HUDCO.NS": {
        "rating": "AAA (typical for this issuer class)", "confidence": "inferred",
        "source": "ICRA rating-rationale document, 13 May 2026, confirms HUDCO's overall creditworthiness/GoI backing in a AAA context, though it covers a specific withdrawn instrument rather than a fresh issuer-level reaffirmation.",
    },
}


def agency_rating_to_bucket(rating_str: str) -> str:
    """Collapse an agency letter-grade string to our Low/Medium/High buckets
    for confusion-matrix comparison. Checked in order of specificity:
    explicit distress language first (so a string like MTNL's, which
    contains both "AAA(CE)" and "distressed", correctly reads as High —
    the guarantee-wrapped bond rating isn't the issuer's real credit
    quality), then AAA/AA, then BBB/single-A, else Unknown."""
    if not rating_str:
        return "Unknown"
    r = rating_str.upper()
    if any(kw in r for kw in ["DISTRESSED", "WEAK", "SUB-INVESTMENT", "DEFAULT"]):
        return "High Risk"
    if "AAA" in r or "AA" in r:
        return "Low Risk"
    if "BBB" in r:
        return "Medium Risk"
    if r.strip().startswith("A") or " A " in r or r.rstrip().endswith(" A"):
        return "Medium Risk"
    if r.strip() in ("D",) or r.strip().startswith("BB") or r.strip().startswith("B "):
        return "High Risk"
    return "Unknown"


@st.cache_data(show_spinner=False)
def load_ebp_pipeline(path: str = EBP_PIPELINE_PATH) -> tuple[Optional[pd.DataFrame], Optional[dict]]:
    """Load the curated bond-issuance ledger. Returns (DataFrame, meta) or
    (None, None) on any failure — never raises."""
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data.get("issuances", []))
        return df, data.get("_meta", {})
    except Exception:
        return None, None


@st.cache_data(show_spinner=False)
def load_dipam_status(path: str = DIPAM_STATUS_PATH) -> tuple[Optional[pd.DataFrame], Optional[dict]]:
    """Load the curated DIPAM disinvestment-status ledger. Returns
    (DataFrame, meta) or (None, None) on any failure — never raises."""
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data.get("issuers", []))
        if not df.empty:
            # Defensive coercion: if a future edit to the JSON puts a flag
            # in as a string ("0") or float (0.0) instead of int, a naive
            # .map(POLICY_FLAGS) would silently produce NaN for that row
            # and the Tab 3 counters would undercount without any error.
            df["flag"] = pd.to_numeric(df["flag"], errors="coerce").astype("Int64")
            df["Status"] = df["flag"].map(POLICY_FLAGS)
            df["Status"] = df["Status"].fillna("Unknown Flag Value")
        return df, data.get("_meta", {})
    except Exception:
        return None, None

# Simplified stress-test assumptions (no real interest-expense line item
# exists in the Phase 1 dataset, so we assume a baseline average cost of
# debt and apply the slider's shock on top of it). See compute_stress().
ASSUMED_TAX_RATE = 0.25

# --------------------------------------------------------------------------
# FALLBACK DATASET for unlisted debt-only CPSEs (NHAI, BSNL, FCI, IIFCL,
# NPCIL) so they appear in the selector per the brief. See the module
# docstring above for why most fields here are None rather than invented.
# --------------------------------------------------------------------------
FALLBACK_UNLISTED_DATA: dict[str, dict] = {
    "Bharat Sanchar Nigam Ltd": {
        "ticker": None,
        "fiscal_period_end": "2024-03-31",
        # VERIFIED, multi-sourced for FY24 (year ended 31 Mar 2024):
        # Total assets/equity from Wikipedia's BSNL infobox (dated 2024,
        # itself sourced to BSNL's balance sheet); revenue and net loss
        # independently corroborated by Business Standard (27 May 2025,
        # reporting BSNL's FY25 results and comparing them to FY24:
        # "loss...down from ₹5,370 crore in FY24" and "operating revenue
        # rose...to ₹20,841 cr in FY25, up from ₹19,330 cr a year back").
        "total_assets": 1_670_860_000_000,       # ₹167,086 cr
        "total_liabilities": 604_600_000_000,     # derived: total_assets − total_equity (₹106,626 cr)
        "total_revenue": 193_300_000_000,         # ₹19,330 cr (operating revenue, FY24)
        "net_income": -53_700_000_000,            # VERIFIED: FY24 net loss ₹5,370 cr (Business Standard, 27 May 2025)
        "data_source": "VERIFIED, multi-sourced (Wikipedia BSNL infobox for FY24 balance sheet + Business Standard 27-May-2025 for FY24 revenue/net loss, cross-checked against each other) — NOT from CAG Report 23/2025 (that report's FY23 figure, ₹8,162 cr net loss, is a different year and was superseded). Cross-check against BSNL's own FY24 annual report PDF (bsnl.co.in) before relying on this for decisions.",
    },
    "National Highways Authority of India": {
        "ticker": None,
        "fiscal_period_end": None,
        "total_assets": None,       # deliberately left unavailable — see note below
        "total_liabilities": None,  # NHAI's total OUTSTANDING DEBT was ~₹3.42 lakh cr (₹3,420,000,000,000) as of 30 Jun 2023 (unaudited, per Brickworks Ratings citing NHAI/Parliament disclosures) — NOT the same thing as total liabilities on a conventional balance sheet, so intentionally not plugged in here
        "total_revenue": None,
        "net_income": None,
        "data_source": "NOT VERIFIED as a standard balance sheet — NHAI's accounting doesn't map cleanly onto Total Assets/Liabilities the way a company's does (CAG Rpt 23/2025 itself notes NHAI's annual losses are adjusted directly against fixed assets rather than run through a normal P&L). This is a structural incompatibility with Altman Z-Score inputs, not a missing-data gap. Total debt outstanding was ~₹3.42 lakh crore as of 30 Jun 2023 (unaudited) if useful for narrative context, but do not force it into total_liabilities for ratio math.",
    },
    "Food Corporation of India": {
        "ticker": None,
        "fiscal_period_end": None,
        "total_assets": None,
        "total_liabilities": None,
        "total_revenue": None,
        "net_income": None,
        "data_source": "NOT VERIFIED — FCI's public disclosures are dominated by subsidy/procurement figures (e.g. GoI equity infusion of ₹10,157 cr in FY23-24, per Deccan Herald/PIB), not a conventional corporate balance sheet. Populate from FCI's own audited annual accounts if/when available in that format.",
    },
    "India Infrastructure Finance Company Ltd": {
        "ticker": None,
        "fiscal_period_end": "2024-03-31",
        # APPROXIMATE — IIFCL's MD stated in a Jan 2025 interview (The Tribune) that
        # "our balance sheet today stands with a total size of about 80,000 crores" —
        # a rounded verbal figure, not a line-itemed audited Total Assets number.
        "total_assets": 800_000_000_000,          # ≈ ₹80,000 cr, APPROXIMATE (MD statement, not exact)
        "total_liabilities": 657_340_000_000,     # derived: approx total_assets − net worth (₹14,266 cr), NOT independently sourced
        "total_revenue": None,                     # not found in a clean, citable figure
        "net_income": 15_520_000_000,             # VERIFIED: FY24 net profit ₹1,552 cr (Business Standard/Outlook Business, May 2024)
        "data_source": "PARTIALLY VERIFIED — Net profit ₹1,552 cr (FY24) and net worth ₹14,266 cr (FY24) are solid, reported figures. Total Assets (~₹80,000 cr) is a rounded MD verbal statement (Jan 2025), not an audited line item — treat debt_to_asset_ratio/roa for this entity as directional, not precise. Total Revenue not sourced. Replace with exact figures from IIFCL's audited annual accounts (iifcl.in) for production use.",
    },
    "Nuclear Power Corporation of India Ltd": {
        "ticker": None,
        "fiscal_period_end": "2024-03-31",
        # VERIFIED against NPCIL's own FY24 figures (Wikipedia infobox, sourced to
        # NPCIL's FY24 balance sheet) — NOT from the CAG report, which doesn't
        # publish this. Cross-check against NPCIL's own annual report PDF before
        # relying on this for decisions.
        "total_assets": 1_682_340_000_000,      # ₹168,234 cr
        "total_liabilities": 1_066_150_000_000,  # derived: total_assets − total_equity (₹61,619 cr)
        "total_revenue": 191_960_000_000,        # ₹19,196 cr
        "net_income": 64_860_000_000,            # ₹6,486 cr
        "data_source": "VERIFIED against NPCIL's own FY24 financials (revenue ₹19,196 cr, operating income ₹10,322 cr, net income ₹6,486 cr, total assets ₹168,234 cr, total equity ₹61,619 cr) — sourced via a secondary compilation citing NPCIL's FY24 balance sheet, NOT from CAG Report 23/2025 (which does not publish this). Cross-check against NPCIL's own annual report PDF (npcil.nic.in) before relying on this for decisions.",
    },
}


# ============================================================================
# 1. DATA LOADING, FILLING & FALLBACK MERGE
# ============================================================================

@st.cache_data(show_spinner="Loading Phase 1 dataset...")
def load_data(path: str = DATA_PATH) -> Optional[pd.DataFrame]:
    """Load the Phase 1 CSV. Returns None on failure (never raises)."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty:
        return None
    if "fiscal_period_end" in df.columns:
        df["fiscal_period_end"] = pd.to_datetime(df["fiscal_period_end"], errors="coerce")
        df["fiscal_year"] = df["fiscal_period_end"].dt.year
    return df


def fill_missing_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing ratio values per-ticker using forward-fill then
    backward-fill, instead of dropping rows outright. This preserves a
    row (e.g. the yfinance-unreachable FY22 row) by carrying the nearest
    known value across it, rather than losing that fiscal year entirely
    from charts/tables.

    NOTE: ffill/bfill cannot invent data for a ticker with NO valid
    values at all in any period — those rows remain NaN and are handled
    downstream as "Insufficient Data", not silently zero-filled.
    """
    df = df.copy()
    if "ticker" not in df.columns:
        return df

    fill_cols = [c for c in FEATURE_COLS + ["total_assets", "total_liabilities",
                                              "total_revenue", "net_income"]
                 if c in df.columns]
    if not fill_cols:
        return df

    df = df.sort_values(["ticker", "fiscal_period_end"])
    df[fill_cols] = df.groupby("ticker")[fill_cols].transform(lambda s: s.ffill().bfill())
    return df.reset_index(drop=True)


def build_fallback_dataframe() -> pd.DataFrame:
    """Turn FALLBACK_UNLISTED_DATA into a DataFrame matching the main schema."""
    rows = []
    for company, data in FALLBACK_UNLISTED_DATA.items():
        row = {
            "ticker": data.get("ticker"),
            "company": company,
            "fiscal_period_end": pd.to_datetime(data.get("fiscal_period_end"), errors="coerce"),
            "total_assets": data.get("total_assets"),
            "total_liabilities": data.get("total_liabilities"),
            "total_revenue": data.get("total_revenue"),
            "net_income": data.get("net_income"),
            "data_source": data.get("data_source"),
        }
        ta, tl, tr, ni = row["total_assets"], row["total_liabilities"], row["total_revenue"], row["net_income"]
        row["debt_to_asset_ratio"] = (tl / ta) if ta not in (None, 0) and tl is not None else np.nan
        row["asset_turnover_ratio"] = (tr / ta) if ta not in (None, 0) and tr is not None else np.nan
        row["roa"] = (ni / ta) if ta not in (None, 0) and ni is not None else np.nan
        rows.append(row)

    fallback_df = pd.DataFrame(rows)
    fallback_df["fiscal_year"] = fallback_df["fiscal_period_end"].dt.year
    return fallback_df


def merge_with_fallback(main_df: pd.DataFrame) -> pd.DataFrame:
    """Combine the (filled) dual-listed dataset with the fallback issuers."""
    fallback_df = build_fallback_dataframe()
    if "data_source" not in main_df.columns:
        main_df = main_df.copy()
        main_df["data_source"] = "yfinance (Phase 1 engine.py)"
    combined = pd.concat([main_df, fallback_df], ignore_index=True, sort=False)
    return combined


# ============================================================================
# 2. RULE-BASED RISK LABELLING — sector-aware
# ============================================================================

# NBFCs/financial-sector CPSEs run high leverage as their normal business
# model (they borrow cheap, on-lend at a spread) — a 75-85% debt-to-asset
# ratio is healthy for PFC/REC, not distressed, unlike for an industrial
# or oil & gas CPSE. Applying one universal threshold set was why the
# rule-based label disagreed with real CRISIL/ICRA AAA ratings for this
# group specifically (see the Model Calibration confusion matrix in Tab 1
# before this fix — PFC/REC/IRFC/HUDCO were being labelled High/Medium
# Risk purely on leverage despite genuine AAA credit quality).
FINANCIAL_TICKERS = ["PFC.NS", "RECLTD.NS", "IRFC.NS", "HUDCO.NS", "IREDA.NS", "IFCI.NS", "SBICARD.NS"]


def assign_risk_category(debt_to_asset: float, roa: float, ticker: Optional[str] = None) -> str:
    """
    High -> Medium -> Low priority order resolves overlapping bounds.

    Sector-aware: entities in FINANCIAL_TICKERS get NBFC-appropriate
    leverage thresholds (routinely 80-95% debt-to-asset is normal for a
    lending institution); everything else uses the sovereign-backed
    non-financial CPSE thresholds, which are far stricter on leverage
    since a debt-to-asset ratio that high on an industrial/infrastructure
    balance sheet genuinely signals distress. `ticker=None` (e.g. the
    fallback debt-only entities with no equity ticker) falls through to
    the non-financial thresholds, which is the more conservative default.
    """
    if pd.isna(debt_to_asset) or pd.isna(roa):
        return "Insufficient Data"

    is_financial = ticker in FINANCIAL_TICKERS

    if is_financial:
        if debt_to_asset > 0.95 or roa < 0.0:
            return "High Risk"
        if (0.90 < debt_to_asset <= 0.95) or (0.0 <= roa < 0.01):
            return "Medium Risk"
        if debt_to_asset <= 0.90 and roa >= 0.01:
            return "Low Risk"
        return "Medium Risk"
    else:
        if debt_to_asset > 0.80 or roa < 0.0:
            return "High Risk"
        if (0.68 < debt_to_asset <= 0.80) or (0.0 <= roa < 0.02):
            return "Medium Risk"
        if debt_to_asset <= 0.68 and roa >= 0.02:
            return "Low Risk"
        return "Medium Risk"


def add_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET_COL] = df.apply(
        lambda row: assign_risk_category(
            row.get("debt_to_asset_ratio"), row.get("roa"), row.get("ticker")
        ),
        axis=1,
    )
    return df


# ============================================================================
# 3. MACHINE LEARNING MODEL
# ============================================================================

@st.cache_resource(show_spinner="Training risk classifier...")
def train_model(df: pd.DataFrame):
    """Train on rows with real (non-'Insufficient Data') labels only."""
    usable = df[df[TARGET_COL] != "Insufficient Data"].dropna(subset=FEATURE_COLS)

    if len(usable) < 10 or usable[TARGET_COL].nunique() < 2:
        return None, None

    X, y = usable[FEATURE_COLS], usable[TARGET_COL]
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42, class_weight="balanced"
        )
        model.fit(X_train, y_train)
        return model, model.score(X_test, y_test)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Model training failed, falling back to rule-based labels only: {exc}")
        return None, None


def predict_risk(model, debt_to_asset: float, asset_turnover: float, roa: float, ticker: Optional[str] = None):
    if model is None or any(pd.isna(v) for v in [debt_to_asset, asset_turnover, roa]):
        return assign_risk_category(debt_to_asset, roa, ticker), None
    try:
        X = pd.DataFrame([[debt_to_asset, asset_turnover, roa]], columns=FEATURE_COLS)
        proba = model.predict_proba(X)[0]
        best_idx = int(np.argmax(proba))
        return model.classes_[best_idx], float(proba[best_idx])
    except Exception:
        return assign_risk_category(debt_to_asset, roa, ticker), None


# ============================================================================
# 4. ALTMAN Z-SCORE ENGINE
# ============================================================================

def _first_available(df: pd.DataFrame, keys: list[str], column) -> Optional[float]:
    for key in keys:
        if key in df.index:
            try:
                val = df.loc[key, column]
                if pd.notna(val):
                    return float(val)
            except Exception:
                continue
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_zscore_components(ticker: str) -> pd.DataFrame:
    """
    Fetch Working Capital, Retained Earnings, EBIT, and Book Value of
    Equity per fiscal period from yfinance — fields not present in the
    Phase 1 CSV. Requires internet access at runtime. Returns an empty
    DataFrame (never raises) if yfinance is unavailable, offline, or the
    ticker has no data — callers must handle that as "Insufficient Data".
    """
    if not ticker or not _YFINANCE_AVAILABLE:
        return pd.DataFrame()
    try:
        tk = yf.Ticker(ticker)
        bs, fin = tk.balance_sheet, tk.financials
        if bs is None or bs.empty or fin is None or fin.empty:
            return pd.DataFrame()

        rows = []
        for period in [c for c in bs.columns if c in fin.columns]:
            current_assets = _first_available(bs, ["Current Assets", "Total Current Assets"], period)
            current_liabilities = _first_available(bs, ["Current Liabilities", "Total Current Liabilities"], period)
            working_capital = (
                current_assets - current_liabilities
                if current_assets is not None and current_liabilities is not None
                else None
            )
            rows.append({
                "fiscal_period_end": period,
                "working_capital": working_capital,
                "retained_earnings": _first_available(bs, ["Retained Earnings"], period),
                "book_value_equity": _first_available(
                    bs, ["Stockholders Equity", "Common Stock Equity",
                         "Total Equity Gross Minority Interest"], period
                ),
                "ebit": _first_available(fin, ["EBIT", "Operating Income"], period),
            })
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


def compute_altman_zscore(total_assets, total_liabilities, working_capital,
                           retained_earnings, ebit, book_value_equity) -> float:
    """Altman Z-Score, Emerging Markets / Non-Manufacturing variant."""
    vals = [total_assets, total_liabilities, working_capital, retained_earnings, ebit, book_value_equity]
    if any(v is None or pd.isna(v) for v in vals) or total_assets == 0 or total_liabilities == 0:
        return np.nan
    return (
        6.56 * (working_capital / total_assets)
        + 3.26 * (retained_earnings / total_assets)
        + 6.72 * (ebit / total_assets)
        + 1.05 * (book_value_equity / total_liabilities)
    )


def classify_zscore(z: float) -> str:
    if pd.isna(z):
        return "Insufficient Data"
    if z > 2.6:
        return "Safe / Low Risk"
    if z > 1.1:
        return "Grey / Medium Risk"
    return "Distress / High Risk"


def get_latest_zscore_inputs(ticker: Optional[str], fiscal_period_end) -> dict:
    """
    Returns the Z-Score component dict for the given ticker at (or nearest
    before) the given fiscal period. All-None dict if unavailable.
    """
    empty = {"working_capital": None, "retained_earnings": None, "ebit": None, "book_value_equity": None}
    if not ticker:
        return empty

    components_df = fetch_zscore_components(ticker)
    if components_df.empty:
        return empty

    components_df = components_df.dropna(subset=["fiscal_period_end"])
    if pd.notna(fiscal_period_end):
        exact = components_df[components_df["fiscal_period_end"] == fiscal_period_end]
        if not exact.empty:
            return exact.iloc[0].to_dict()
        # fall back to the most recent period available if exact match fails
        components_df = components_df.sort_values("fiscal_period_end", ascending=False)
        if not components_df.empty:
            return components_df.iloc[0].to_dict()
    return empty


# ============================================================================
# 5. STRESS TESTING (simplified single-period P&L model)
# ============================================================================

def compute_stress(total_assets, total_liabilities, total_revenue, net_income,
                    zscore_inputs: dict, interest_shock_bps: float, revenue_shock_pct: float,
                    ticker: Optional[str] = None) -> dict:
    """
    Re-computes Debt Ratio, ROA, and Altman Z-Score under a revenue shock
    and an interest-rate shock.

    MODEL ASSUMPTIONS (this is a simplified illustrative model, not a
    bank-grade stress-testing framework):
      - Revenue shock scales Total Revenue AND (constant-margin
        simplification) Net Income and EBIT by the same percentage.
      - Interest-rate shock estimates incremental interest cost as
        (shock_bps / 10000) * Total Liabilities, applied post-tax
        (ASSUMED_TAX_RATE), and subtracts it from Net Income only — EBIT
        is pre-interest by definition, so the Z-Score's EBIT/TA term is
        NOT affected by the interest shock, only by the revenue shock.
      - Debt-to-Asset ratio, Working Capital, Retained Earnings, and Book
        Value of Equity are held constant within this single-period
        stress (a full multi-period balance-sheet stress is out of scope).
      - No real per-company interest-expense line item exists in the
        dataset, so the interest shock is applied directly as an assumed
        incremental cost on Total Liabilities — treat results as
        directional, not precise forecasts.
    """
    if total_assets in (None, 0) or pd.isna(total_assets):
        return {"debt_ratio": np.nan, "roa": np.nan, "zscore": np.nan, "risk_category": "Insufficient Data"}

    revenue_multiplier = 1 + (revenue_shock_pct / 100.0)

    stressed_net_income = (net_income * revenue_multiplier) if net_income is not None else None

    incremental_interest_cost = (interest_shock_bps / 10000.0) * total_liabilities if total_liabilities else 0.0
    post_tax_interest_hit = incremental_interest_cost * (1 - ASSUMED_TAX_RATE)
    if stressed_net_income is not None:
        stressed_net_income -= post_tax_interest_hit

    stressed_ebit = (
        zscore_inputs.get("ebit") * revenue_multiplier
        if zscore_inputs.get("ebit") is not None and pd.notna(zscore_inputs.get("ebit"))
        else None
    )

    stressed_debt_ratio = (total_liabilities / total_assets) if total_liabilities is not None else np.nan
    stressed_roa = (stressed_net_income / total_assets) if stressed_net_income is not None else np.nan

    stressed_z = compute_altman_zscore(
        total_assets, total_liabilities,
        zscore_inputs.get("working_capital"), zscore_inputs.get("retained_earnings"),
        stressed_ebit, zscore_inputs.get("book_value_equity"),
    )

    return {
        "debt_ratio": stressed_debt_ratio,
        "roa": stressed_roa,
        "zscore": stressed_z,
        "risk_category": assign_risk_category(stressed_debt_ratio, stressed_roa, ticker),
    }


# ============================================================================
# 5b. CREDIT APPRAISAL MEMO (CAM) EXPORT
# ============================================================================

def build_credit_appraisal_memo(
    company: str, ticker: Optional[str], period, debt_ratio: float,
    asset_turnover: float, roa: float, z_score: float, z_zone: str,
    predicted_category: str, confidence: Optional[float], model_accuracy: Optional[float],
    agency_info: Optional[dict], data_source,
) -> str:
    """
    Build a one-page Markdown Credit Appraisal Memo from the metrics
    currently on screen for the selected issuer. Pure string formatting —
    no new data is fetched, so the memo is exactly what the analyst was
    looking at, timestamped for the audit trail.
    """
    generated_at = datetime.now().strftime("%d %b %Y, %H:%M")
    period_str = period.date().isoformat() if pd.notna(period) else "Unknown"

    debt_ratio_str = f"{debt_ratio:.2%}" if pd.notna(debt_ratio) else "N/A"
    asset_turnover_str = f"{asset_turnover:.2f}x" if pd.notna(asset_turnover) else "N/A"
    roa_str = f"{roa:.2%}" if pd.notna(roa) else "N/A"
    z_score_str = f"{z_score:.2f}" if pd.notna(z_score) else "N/A"
    confidence_str = f"{confidence:.1%}" if confidence is not None else "N/A (rule-based fallback)"
    model_acc_str = f"{model_accuracy:.1%}" if model_accuracy is not None else "N/A (model not trained)"

    sector_label = "Financial / NBFC (sector-adjusted leverage thresholds applied)" \
        if ticker in FINANCIAL_TICKERS else "Non-Financial / Sovereign-Backed (standard thresholds applied)"

    if agency_info:
        agency_bucket = agency_rating_to_bucket(agency_info["rating"])
        agency_rating_str = agency_info["rating"]
        agency_confidence_str = agency_info["confidence"]
        agency_source_str = agency_info["source"]
        match_str = "✅ MATCH" if agency_bucket == predicted_category else "⚠️ MISMATCH"
    else:
        agency_rating_str = "Not on file"
        agency_confidence_str = "n/a"
        agency_source_str = "No ground-truth agency rating recorded for this issuer in AGENCY_RATINGS."
        match_str = "N/A — no agency rating on file"

    data_source_str = str(data_source) if pd.notna(data_source) else "yfinance (via engine.py)"

    memo = f"""# Credit Appraisal Memo

**Issuer:** {company}
**Ticker:** {ticker or "N/A (no listed equity)"}
**Latest Fiscal Period:** {period_str}
**Memo Generated:** {generated_at}
**Sector Classification:** {sector_label}

---

## 1. Quantitative Summary

| Metric | Value |
|---|---|
| Debt-to-Asset Ratio | {debt_ratio_str} |
| Asset Turnover Ratio | {asset_turnover_str} |
| Return on Assets (ROA) | {roa_str} |
| Altman Z-Score (EM variant) | {z_score_str} |
| Altman Z-Score Zone | {z_zone} |

## 2. AI Model Assessment

**Predicted Risk Category:** {predicted_category}
**Prediction Confidence:** {confidence_str}
**Model Hold-out Accuracy (overall, not issuer-specific):** {model_acc_str}

Risk category is derived from a rule-based heuristic (sector-aware: NBFC/financial
leverage thresholds vs. non-financial sovereign-backed thresholds), then cross-checked
against a RandomForestClassifier trained on the same rule-derived labels. This is a
heuristic screening tool, **not a validated credit rating**.

## 3. Agency Rating Comparison

**Official Agency Rating:** {agency_rating_str}
**Sourcing Confidence:** {agency_confidence_str}
**Source:** {agency_source_str}
**AI Prediction vs. Agency Rating:** {match_str}

## 4. Data Provenance

**Underlying financial data source:** {data_source_str}

---

*This memo is auto-generated from figures displayed in the CPSE Bond Monitor
dashboard at the time of export. It is a drafting aid for an Investment
Committee note, not a substitute for independent analyst review — verify
every figure against primary source documents (audited financials, official
rating rationales) before circulating externally or relying on it for a
credit decision.*
"""
    return memo


# ============================================================================
# 6. MOCK DATA GENERATORS (Tabs 2 & 3 — clearly labelled, illustrative only)
# ============================================================================

def build_master_issuer_table() -> pd.DataFrame:
    rows = []
    for ticker, name in DUAL_LISTED_CPSES.items():
        rows.append({"Company": name, "Ticker": ticker, "Category": "Dual-Listed"})
    for name, ticker in DEBT_ONLY_CPSES.items():
        rows.append({"Company": name, "Ticker": ticker or "N/A", "Category": "Debt-Only"})
    return pd.DataFrame(rows)


# ============================================================================
# 7. STREAMLIT UI
# ============================================================================

def render_sidebar(df: pd.DataFrame):
    st.sidebar.header("🔎 Filters")
    company_options = sorted(df["company"].dropna().unique().tolist()) if "company" in df.columns else []

    if not company_options:
        st.sidebar.warning("No companies found in the dataset.")
        selected_company = None
    else:
        selected_company = st.sidebar.selectbox("Target CPSE", company_options, index=0)

    if "fiscal_year" in df.columns and df["fiscal_year"].notna().any():
        years = sorted(df["fiscal_year"].dropna().unique().astype(int).tolist())
        if len(years) > 1:
            year_range = st.sidebar.select_slider("Fiscal Year Range", options=years, value=(years[0], years[-1]))
        else:
            year_range = (years[0], years[0])
            st.sidebar.caption(f"Only one fiscal year available: {years[0]}")
    else:
        year_range = None
        st.sidebar.caption("No fiscal year data available for filtering.")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "⚠️ Tabs 2 & 3 use clearly-labelled mock data. Z-Score requires "
        "live internet access to yfinance and is 'Insufficient Data' for "
        "issuers with no equity ticker."
    )
    return selected_company, year_range


def get_latest_row(df: pd.DataFrame, company: str, year_range: Optional[tuple]):
    company_df = df[df["company"] == company].copy()
    if year_range and "fiscal_year" in company_df.columns:
        lo, hi = year_range
        company_df = company_df[(company_df["fiscal_year"] >= lo) & (company_df["fiscal_year"] <= hi)]
    if company_df.empty:
        return None
    company_df = company_df.sort_values("fiscal_period_end", ascending=False)
    return company_df.iloc[0], company_df


def render_risk_badge(label: str, colors: dict, icons: dict, subtitle: str = ""):
    color = colors.get(label, "#7f8c8d")
    icon = icons.get(label, "⚪")
    st.markdown(
        f"""
        <div style="display:inline-block; padding: 10px 20px; border-radius: 10px;
            background-color:{color}22; border: 2px solid {color};
            font-size: 18px; font-weight: 600; color:{color};">
            {icon} {label}
            {f'<span style="font-size:13px; font-weight:400; color:#555;"> &nbsp;·&nbsp; {subtitle}</span>' if subtitle else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab1(df: pd.DataFrame, model, model_accuracy, selected_company: Optional[str], year_range):
    st.subheader("Quantitative Risk Engine & AI Rating")

    if selected_company is None:
        st.info("No company selected.")
        return

    result = get_latest_row(df, selected_company, year_range)
    if result is None:
        st.warning(f"No data available for **{selected_company}** in the selected year range.")
        return
    latest, company_df = result

    ticker = latest.get("ticker")
    total_assets = latest.get("total_assets")
    total_liabilities = latest.get("total_liabilities")
    total_revenue = latest.get("total_revenue")
    net_income = latest.get("net_income")
    debt_ratio = latest.get("debt_to_asset_ratio")
    asset_turnover = latest.get("asset_turnover_ratio")
    roa = latest.get("roa")

    predicted_category, confidence = predict_risk(model, debt_ratio, asset_turnover, roa, ticker)

    data_source = latest.get("data_source")
    if pd.notna(data_source) and "engine.py" not in str(data_source):
        st.info(f"ℹ️ Data source note for {selected_company}: {data_source}")

    # --- Key Metrics ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Debt-to-Asset Ratio", f"{debt_ratio:.2%}" if pd.notna(debt_ratio) else "N/A")
    col2.metric("Asset Turnover", f"{asset_turnover:.2f}x" if pd.notna(asset_turnover) else "N/A")
    col3.metric("Return on Assets (ROA)", f"{roa:.2%}" if pd.notna(roa) else "N/A")
    col4.metric("Predicted Risk Category", predicted_category or "N/A")

    period = latest.get("fiscal_period_end")
    st.caption(f"Latest fiscal period: {period.date() if pd.notna(period) else 'Unknown'}")
    st.markdown("---")

    # --- AI Model Prediction Card ---
    st.markdown("#### 🤖 AI Model Prediction")
    conf_text = f"{confidence:.1%} confidence" if confidence is not None else "rule-based fallback"
    render_risk_badge(predicted_category, RISK_COLORS, RISK_ICONS, conf_text)
    if model_accuracy is not None:
        st.caption(f"Model hold-out test accuracy: {model_accuracy:.1%} (rule-derived labels, not a validated credit rating).")
    else:
        st.caption("⚠️ Not enough labelled data to train a reliable classifier — showing the rule-based label.")

    st.markdown("---")

    # --- Altman Z-Score ---
    st.markdown("#### 🧮 Altman Z-Score (Emerging Markets Variant)")
    with st.spinner("Fetching Z-Score components from yfinance..."):
        zscore_inputs = get_latest_zscore_inputs(ticker, period)
    z = compute_altman_zscore(
        total_assets, total_liabilities,
        zscore_inputs.get("working_capital"), zscore_inputs.get("retained_earnings"),
        zscore_inputs.get("ebit"), zscore_inputs.get("book_value_equity"),
    )
    z_zone = classify_zscore(z)
    zcol1, zcol2 = st.columns([1, 2])
    with zcol1:
        st.metric("Z-Score", f"{z:.2f}" if pd.notna(z) else "N/A")
    with zcol2:
        render_risk_badge(z_zone, ZSCORE_ZONES, {}, "")
    if z_zone == "Insufficient Data":
        st.caption(
            "⚠️ Working Capital / Retained Earnings / EBIT / Book Value of Equity "
            "unavailable for this issuer (no equity ticker, or yfinance didn't "
            "return the field) — Z-Score cannot be computed."
        )

    st.markdown("---")

    # --- Historical Ratios Chart ---
    st.markdown("#### 📈 Historical Ratio Trends")
    chart_df = company_df.dropna(subset=FEATURE_COLS, how="all").sort_values("fiscal_period_end")
    if len(chart_df) < 2:
        st.info("Not enough historical data points for a trend chart.")
    else:
        melted = chart_df.melt(id_vars=["fiscal_period_end"], value_vars=FEATURE_COLS,
                                var_name="Metric", value_name="Value")
        label_map = {"debt_to_asset_ratio": "Debt-to-Asset Ratio",
                     "asset_turnover_ratio": "Asset Turnover Ratio", "roa": "ROA"}
        melted["Metric"] = melted["Metric"].map(label_map)
        fig = px.line(melted, x="fiscal_period_end", y="Value", color="Metric", markers=True,
                      title=f"{selected_company} — Ratio Trends")
        fig.update_layout(xaxis_title="Fiscal Period End", yaxis_title="Ratio Value", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Interactive Stress Test ---
    with st.expander("🧪 Interactive Stress Test", expanded=False):
        st.caption(
            "Simplified single-period P&L stress model — see `compute_stress()` "
            "docstring in app.py for exact assumptions. Directional only, not a "
            "precise forecast."
        )
        s1, s2 = st.columns(2)
        with s1:
            interest_shock = st.slider("Interest Rate Shock (bps)", min_value=50, max_value=300, value=50, step=25)
        with s2:
            revenue_shock = st.slider("Revenue Shock (%)", min_value=-30, max_value=10, value=0, step=5)

        if pd.isna(total_assets):
            st.warning("Cannot run stress test — Total Assets unavailable for this issuer.")
        else:
            stressed = compute_stress(
                total_assets, total_liabilities, total_revenue, net_income,
                zscore_inputs, interest_shock, revenue_shock, ticker,
            )
            st.markdown("##### Stressed Metrics")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Debt-to-Asset Ratio",
                f"{stressed['debt_ratio']:.2%}" if pd.notna(stressed['debt_ratio']) else "N/A",
            )
            c2.metric(
                "Stressed ROA",
                f"{stressed['roa']:.2%}" if pd.notna(stressed['roa']) else "N/A",
                delta=f"{(stressed['roa'] - roa):.2%}" if pd.notna(stressed['roa']) and pd.notna(roa) else None,
            )
            c3.metric(
                "Stressed Z-Score",
                f"{stressed['zscore']:.2f}" if pd.notna(stressed['zscore']) else "N/A",
                delta=f"{(stressed['zscore'] - z):.2f}" if pd.notna(stressed['zscore']) and pd.notna(z) else None,
            )
            with c4:
                st.markdown("**New Risk Rating**")
                render_risk_badge(stressed["risk_category"], RISK_COLORS, RISK_ICONS)

    st.markdown("---")

    # --- Model Calibration & Agency Mapping ---
    st.markdown("#### 🎯 Model Calibration & Agency Mapping")
    agency_info = AGENCY_RATINGS.get(ticker) if ticker else None

    if agency_info is None:
        st.info(
            "No ground-truth agency rating on file for this issuer in "
            "`AGENCY_RATINGS` — this entity is excluded from calibration "
            "checks rather than assumed."
        )
    else:
        agency_bucket = agency_rating_to_bucket(agency_info["rating"])
        match = agency_bucket == predicted_category
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Our AI Prediction", predicted_category or "N/A")
        mcol2.metric("Agency Rating", agency_info["rating"])
        mcol3.metric("Agree?", "✅ Match" if match else "⚠️ Mismatch")
        st.caption(
            f"Sourcing confidence: **{agency_info['confidence']}**. {agency_info['source']}"
        )
        if agency_info["confidence"] == "inferred":
            st.caption(
                "⚠️ This agency rating was not individually re-confirmed "
                "this session — treat the match/mismatch above as "
                "lower-confidence than for a 'verified' entity."
            )

    st.markdown("---")

    # --- Credit Appraisal Memo (CAM) Export ---
    st.markdown("#### 📄 Credit Appraisal Memo")
    cam_text = build_credit_appraisal_memo(
        company=selected_company, ticker=ticker, period=period,
        debt_ratio=debt_ratio, asset_turnover=asset_turnover, roa=roa,
        z_score=z, z_zone=z_zone, predicted_category=predicted_category,
        confidence=confidence, model_accuracy=model_accuracy,
        agency_info=agency_info, data_source=data_source,
    )
    cam_filename = f"{(ticker or selected_company).replace('.NS', '').replace(' ', '_')}_Credit_Appraisal_Memo.md"
    st.download_button(
        label="⬇️ Download Credit Appraisal Memo (.md)",
        data=cam_text,
        file_name=cam_filename,
        mime="text/markdown",
        help="A one-page Markdown memo summarizing this issuer's current metrics, AI rating, and agency comparison — for pasting into an Investment Committee note.",
    )
    st.caption(
        "Auto-generated from the figures currently on screen. This is a "
        "drafting aid, not a substitute for analyst review — verify every "
        "figure against source documents before circulating externally."
    )

    with st.expander("📊 Confusion Matrix — model vs agency ratings (all covered issuers)"):
        cm_rows = []
        for tk, info in AGENCY_RATINGS.items():
            row_data = get_latest_row(df, DUAL_LISTED_CPSES.get(tk, tk), year_range) if tk in DUAL_LISTED_CPSES else None
            if row_data is None:
                # Fall back to searching by ticker directly in the full df.
                match_rows = df[df["ticker"] == tk]
                if match_rows.empty:
                    continue
                r = match_rows.sort_values("fiscal_period_end", ascending=False).iloc[0]
            else:
                r, _ = row_data
            pred, _ = predict_risk(model, r.get("debt_to_asset_ratio"), r.get("asset_turnover_ratio"), r.get("roa"), tk)
            cm_rows.append({
                "Ticker": tk,
                "Model Prediction": pred,
                "Agency Bucket": agency_rating_to_bucket(info["rating"]),
                "Confidence": info["confidence"],
                "Match": "✅" if pred == agency_rating_to_bucket(info["rating"]) else "⚠️",
            })

        if not cm_rows:
            st.info("No issuers with both model predictions and agency ratings available.")
        else:
            cm_df = pd.DataFrame(cm_rows)
            accuracy = (cm_df["Match"] == "✅").mean()
            st.metric("Calibration Accuracy (this small sample)", f"{accuracy:.0%}")
            st.dataframe(cm_df, use_container_width=True, hide_index=True)
            st.caption(
                f"n={len(cm_df)} issuers with an agency rating on file, out "
                f"of {len(df['ticker'].dropna().unique())} total tickered "
                f"issuers — this is a small, hand-curated sample, NOT a "
                f"comprehensive backtest. Treat this accuracy figure as "
                f"illustrative, not statistically robust."
            )

    st.markdown("---")

    # --- Rating Drift & Audit Trail ---
    with st.expander("🕰️ Rating Drift & Audit Trail", expanded=False):
        st.caption(
            "History of what this dashboard has predicted for this company "
            "across past runs, logged locally to SQLite. Empty until this "
            "company has been viewed more than once."
        )
        drift = db_module.get_rating_drift(selected_company, db_path=DB_PATH)
        if not drift:
            st.info("No prior logged predictions for this company yet — check back after another run.")
        else:
            drift_df = pd.DataFrame(drift)
            drift_df["timestamp"] = pd.to_datetime(drift_df["timestamp"])
            fig = px.line(
                drift_df, x="timestamp", y="z_score", markers=True,
                hover_data=["predicted_risk", "confidence"],
                title=f"{selected_company} — Z-Score Drift Over Logged Runs",
            )
            fig.update_layout(xaxis_title="Run Timestamp", yaxis_title="Z-Score")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                drift_df[["timestamp", "predicted_risk", "z_score", "confidence"]],
                use_container_width=True, hide_index=True,
            )

    # --- Log this run to SQLite (best-effort, never blocks the UI) ---
    db_module.log_metrics_snapshot(
        ticker=ticker, company=selected_company,
        fiscal_period_end=str(period.date()) if pd.notna(period) else None,
        total_assets=total_assets, total_liabilities=total_liabilities,
        debt_ratio=debt_ratio, roa=roa, z_score=z,
        predicted_risk=predicted_category, db_path=DB_PATH,
    )
    db_module.log_prediction(
        ticker=ticker, company=selected_company, predicted_risk=predicted_category,
        confidence=confidence, z_score=z, z_zone=z_zone,
        model_accuracy=model_accuracy, db_path=DB_PATH,
    )

    st.markdown("---")

    # --- Peer Comparison ---
    st.markdown("#### ⚖️ Peer Comparison")
    all_companies = sorted(df["company"].dropna().unique().tolist())
    default_peers = [selected_company] if selected_company in all_companies else []
    peers = st.multiselect(
        "Select up to 3 CPSEs to compare (Debt Ratio, Asset Turnover, ROA, Z-Score)",
        options=all_companies, default=default_peers, max_selections=3,
    )

    if len(peers) < 2:
        st.info("Select at least 2 companies to see a side-by-side comparison.")
    else:
        comparison_rows = []
        with st.spinner("Fetching peer comparison data..."):
            for peer in peers:
                peer_result = get_latest_row(df, peer, year_range)
                if peer_result is None:
                    comparison_rows.append({"Company": peer, "Debt-to-Asset Ratio": np.nan,
                                             "Asset Turnover": np.nan, "ROA": np.nan, "Z-Score": np.nan})
                    continue
                peer_latest, _ = peer_result
                peer_z_inputs = get_latest_zscore_inputs(peer_latest.get("ticker"), peer_latest.get("fiscal_period_end"))
                peer_z = compute_altman_zscore(
                    peer_latest.get("total_assets"), peer_latest.get("total_liabilities"),
                    peer_z_inputs.get("working_capital"), peer_z_inputs.get("retained_earnings"),
                    peer_z_inputs.get("ebit"), peer_z_inputs.get("book_value_equity"),
                )
                comparison_rows.append({
                    "Company": peer,
                    "Debt-to-Asset Ratio": peer_latest.get("debt_to_asset_ratio"),
                    "Asset Turnover": peer_latest.get("asset_turnover_ratio"),
                    "ROA": peer_latest.get("roa"),
                    "Z-Score": peer_z,
                })

        comp_df = pd.DataFrame(comparison_rows).set_index("Company")
        st.dataframe(
            comp_df.style.format({
                "Debt-to-Asset Ratio": "{:.2%}", "Asset Turnover": "{:.2f}x",
                "ROA": "{:.2%}", "Z-Score": "{:.2f}",
            }, na_rep="N/A"),
            use_container_width=True,
        )

        melted_comp = comp_df.reset_index().melt(id_vars="Company", var_name="Metric", value_name="Value")
        fig = px.bar(melted_comp, x="Metric", y="Value", color="Company", barmode="group",
                     title="Peer Comparison")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("View raw data for this company"):
        st.dataframe(company_df, use_container_width=True)


def render_tab2():
    st.subheader("Primary Market Debt Pipeline")

    pipeline_df, meta = load_ebp_pipeline()

    if pipeline_df is None:
        st.error(
            f"Could not load `{EBP_PIPELINE_PATH}` — make sure it's in the "
            "same directory as app.py."
        )
        return

    if meta:
        st.warning(
            f"⚠️ **{meta.get('description', 'Curated data — not a live feed.')}**"
        )
        st.caption(f"Last manually verified: {meta.get('last_manually_verified', 'unknown')}")
        if meta.get("coverage_note"):
            st.caption(f"Coverage note: {meta['coverage_note']}")

    if pipeline_df.empty:
        st.info("No issuances in the ledger.")
        return

    display_df = pipeline_df.rename(columns={
        "cpse_issuer": "CPSE Issuer",
        "proposed_issue_size_cr": "Proposed Issue Size (₹ Cr)",
        "tenor_years": "Tenor (Years)",
        "coupon_bidding_date": "Coupon/Bidding Date",
        "rating_agency": "Rating Agency",
        "rationale_summary": "Rating Rationale Summary",
    })

    st.dataframe(
        display_df[["CPSE Issuer", "Proposed Issue Size (₹ Cr)", "Tenor (Years)",
                     "Coupon/Bidding Date", "Rating Agency"]],
        use_container_width=True, hide_index=True,
    )

    col1, col2 = st.columns(2)
    total_size = pipeline_df["proposed_issue_size_cr"].dropna().sum()
    col1.metric("Total Sourced Issuance (₹ Cr)", f"{total_size:,.0f}" if total_size else "N/A")
    col2.metric("Ledger Entries", len(pipeline_df))

    st.markdown("---")
    st.markdown("#### Rating Rationale Detail")
    for _, row in pipeline_df.iterrows():
        with st.expander(f"{row['cpse_issuer']} — {row.get('coupon_bidding_date') or 'date not sourced'}"):
            st.write(row.get("rationale_summary", "No summary available."))
            st.caption(f"Source: {row.get('source', 'Not cited')}")


def render_tab3():
    st.subheader("Privatisation & Policy Flag Tracker")

    flagged_df, meta = load_dipam_status()

    if flagged_df is None:
        st.error(
            f"Could not load `{DIPAM_STATUS_PATH}` — make sure it's in the "
            "same directory as app.py."
        )
        return

    if meta:
        st.warning(f"⚠️ **{meta.get('description', 'Curated data — not a live DIPAM feed.')}**")
        st.caption(f"Last manually verified: {meta.get('last_manually_verified', 'unknown')}")
        if meta.get("note_on_user_supplied_examples"):
            with st.expander("ℹ️ Note on example data used to originally request this ledger"):
                st.write(meta["note_on_user_supplied_examples"])

    if flagged_df.empty:
        st.info("No issuer master list available.")
        return

    st.markdown("#### Policy Flag Legend")
    legend_cols = st.columns(4)
    for i, (flag_num, flag_desc) in enumerate(POLICY_FLAGS.items()):
        with legend_cols[i]:
            st.markdown(f"**Flag {flag_num}**")
            st.caption(flag_desc)

    st.markdown("---")
    st.markdown(f"#### Status for All {len(flagged_df)} Tracked Bond Issuers")

    verified_count = int(flagged_df["verified"].sum()) if "verified" in flagged_df.columns else 0
    st.caption(
        f"{verified_count} of {len(flagged_df)} entries were individually "
        f"fact-checked this session (see the 'verified' column and each "
        f"row's note); the rest default to Flag 0 by base rate, not "
        f"individual confirmation."
    )

    summary = flagged_df["Status"].value_counts().reindex(POLICY_FLAGS.values(), fill_value=0)
    summary_cols = st.columns(len(POLICY_FLAGS))
    for i, (status, count) in enumerate(summary.items()):
        summary_cols[i].metric(status, int(count))

    if int(summary.sum()) == len(flagged_df) and summary.get(POLICY_FLAGS[0], 0) == len(flagged_df):
        st.caption(
            "ℹ️ All 37 tracked bond issuers currently show Flag 0 "
            "('Retained'). That's not a display bug — it reflects that "
            f"only {verified_count} of {len(flagged_df)} entries were "
            "individually fact-checked this session, and none of the "
            "issuers actually in this 37-name bond universe currently has "
            "a confirmed active privatisation process. (Note: well-known "
            "privatisation cases like Air India, NINL, CONCOR, and SCI are "
            "NOT part of this specific 37-issuer bond-listing universe — "
            "see engine.py's issuer lists.)"
        )

    st.markdown("---")
    display_cols = ["company", "ticker", "flag", "Status", "verified", "note"]
    display_cols = [c for c in display_cols if c in flagged_df.columns]
    st.dataframe(
        flagged_df[display_cols].rename(columns={
            "company": "Company", "ticker": "Ticker", "flag": "Policy Flag",
            "verified": "Verified This Session", "note": "Note",
        }),
        use_container_width=True, hide_index=True,
    )


def main():
    st.set_page_config(page_title="CPSE Bond Monitor", layout="wide")
    st.title("🏛️ CPSE Bond Monitor")
    st.caption(
        "Phase 3 — Persistence & Rating Drift, Curated Data Ledgers, "
        "Agency Calibration & Test Coverage"
    )

    db_module.init_db(DB_PATH)

    raw_df = load_data()
    if raw_df is None:
        st.error(f"Could not load `{DATA_PATH}`. Run engine.py first.")
        st.stop()

    for col in FEATURE_COLS:
        if col not in raw_df.columns:
            st.error(f"Expected column `{col}` not found in the dataset.")
            st.stop()

    filled_df = fill_missing_ratios(raw_df)
    combined_df = merge_with_fallback(filled_df)
    labelled_df = add_risk_labels(combined_df)

    still_missing = labelled_df[FEATURE_COLS].isna().all(axis=1).sum()
    if still_missing > 0:
        st.sidebar.caption(
            f"ℹ️ {still_missing} row(s) still have no usable ratios after "
            "fill (ticker had no valid data in any period, or fallback "
            "entity has unverified financials)."
        )

    model, model_accuracy = train_model(labelled_df)
    selected_company, year_range = render_sidebar(labelled_df)

    tab1, tab2, tab3 = st.tabs([
        "📊 Quantitative Risk Engine & AI Rating",
        "🗓️ Primary Market Pipeline",
        "🏳️ Privatisation & Policy Flag Tracker",
    ])

    with tab1:
        render_tab1(labelled_df, model, model_accuracy, selected_company, year_range)
    with tab2:
        render_tab2()
    with tab3:
        render_tab3()


if __name__ == "__main__":
    main()
