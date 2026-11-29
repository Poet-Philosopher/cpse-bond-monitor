"""
core.py - UI-independent credit-risk logic extracted from the original Streamlit app.py.
Same rules, same thresholds, same model; no Streamlit dependency.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import db as db_module

try:
    import yfinance as yf
    _YFINANCE_AVAILABLE = True
except ImportError:
    _YFINANCE_AVAILABLE = False

from engine import DUAL_LISTED_CPSES, DEBT_ONLY_CPSES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# CONSTANTS
# ============================================================================

DATA_PATH = os.path.join(BASE_DIR, "cpse_dual_listed_financial_ratios.csv")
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

DB_PATH = os.path.join(BASE_DIR, "cpse_bond_monitor.db")
EBP_PIPELINE_PATH = os.path.join(BASE_DIR, "ebp_pipeline.json")
DIPAM_STATUS_PATH = os.path.join(BASE_DIR, "dipam_status.json")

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
        pass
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


def _fetch_zscore_components_live(ticker: str) -> pd.DataFrame:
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
# Z-SCORE COMPONENT CACHE (disk) - live yfinance first, last good copy offline
# ============================================================================
_ZCACHE_PATH = os.path.join(BASE_DIR, "zscore_cache.json")
_ZCACHE_MEM: dict[str, pd.DataFrame] = {}
_ZCOLS = ["fiscal_period_end", "working_capital", "retained_earnings", "book_value_equity", "ebit"]


def _zcache_read() -> dict:
    try:
        with open(_ZCACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def fetch_zscore_components(ticker: str) -> pd.DataFrame:
    """Live yfinance components when reachable (saved to zscore_cache.json),
    otherwise the last saved copy, otherwise an empty frame."""
    if not ticker:
        return pd.DataFrame()
    if ticker in _ZCACHE_MEM:
        return _ZCACHE_MEM[ticker]
    df = _fetch_zscore_components_live(ticker)
    if df is not None and not df.empty:
        cache = _zcache_read()
        rec = df.copy()
        rec["fiscal_period_end"] = rec["fiscal_period_end"].astype(str)
        cache[ticker] = rec.replace({np.nan: None}).to_dict("records")
        try:
            with open(_ZCACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f)
        except Exception:
            pass
    else:
        rows = _zcache_read().get(ticker)
        df = pd.DataFrame(rows, columns=_ZCOLS) if rows else pd.DataFrame()
        if not df.empty:
            df["fiscal_period_end"] = pd.to_datetime(df["fiscal_period_end"], errors="coerce")
    _ZCACHE_MEM[ticker] = df
    return df
