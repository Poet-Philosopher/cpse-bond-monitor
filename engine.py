"""
============================================================================
CPSE Bond Monitor — Phase 1: Core System Architecture & Data Ingestion Engine
============================================================================

Purpose
-------
1. Maintain the master target list of CPSE bond issuers (dual-listed +
   debt-only).
2. For the dual-listed (equity + debt) CPSEs, pull historical annual
   Balance Sheet / Income Statement data via yfinance and compute three
   risk metrics per fiscal year:
       - Debt-to-Asset Ratio = Total Liabilities / Total Assets
       - Asset Turnover Ratio = Total Revenue / Total Assets
       - Return on Assets (ROA) = Net Income / Total Assets
3. Return a clean, unified pandas DataFrame with graceful per-ticker /
   per-field error handling (a bad ticker never kills the run).

IMPORTANT DATA CAVEATS (read before treating output as ground truth)
----------------------------------------------------------------------
* Yahoo Finance's free API generally exposes only ~4 years of ANNUAL
  financial statements (not a fixed FY20-FY26 window). This script pulls
  whatever annual periods Yahoo returns and labels each column by its
  actual fiscal period-end date rather than assuming 5/7 fixed years.
* The DUAL_LISTED_CPSES / DEBT_ONLY_CPSES lists below start from CAG
  Report No. 23 of 2025, Annexures XVIII & XIX (bond/debenture-listed
  CPSEs as on 31 March 2023: 20 dual-listed + 16 debt-only = 36), and are
  then UPDATED to reflect confirmed changes since that cutoff, verified
  via web search as of August 2026:
    - IREDA completed its equity IPO and listed on NSE/BSE on
      29 Nov 2023 -> moved from debt-only to dual-listed.
    - NaBFID (National Bank for Financing Infrastructure and
      Development) began issuing and listing NCDs/bonds on BSE/NSE from
      2023 onward -> added as a new debt-only issuer (it post-dates the
      2023 report and has no listed equity).
  Net result: 21 dual-listed + 16 debt-only = 37 as of today. This is
  Claude's best-effort reconciliation, NOT an audited government figure —
  no FY24/FY25 CAG bonds-annexure was available to verify against, so
  re-check against a live source (NSE/BSE debt segment, DIPAM, or the
  next CAG report) before treating this as final.
* Indian NSE-listed tickers require the ".NS" suffix for yfinance.

Requirements
------------
    pip install yfinance pandas
============================================================================
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "yfinance is required. Install it with: pip install yfinance"
    ) from exc

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cpse_bond_monitor")


# ============================================================================
# 1. TARGET LIST SETUP
# ============================================================================
# SOURCE: CAG "Report No. 23 of 2025 — General Purpose Financial Reports of
# Central Public Sector Enterprises" (period ended 31 March 2023),
# Annexure-XVIII (all 36 CPSEs/Statutory Corporations whose bonds/
# debentures were listed on stock exchange) and Annexure-XIX (the 20 of
# those 36 whose shares were ALSO listed). Names below are transcribed
# verbatim from the report.
#
# IMPORTANT: The report's own split is 20 dual-listed + 16 debt-only = 36,
# NOT 21 + 15 as originally assumed. Structure: {yfinance_ticker: name}.
# Where a company has no genuinely listed equity ticker, the ticker is
# left as None and it is excluded from the yfinance-fetch dict below.

DUAL_LISTED_CPSES: dict[str, str] = {
    # From Annexure-XIX (CAG Report 23/2025) — shares AND bonds/debentures
    # both listed as on 31 March 2023 (20)
    "SAIL.NS": "Steel Authority of India Ltd",
    "BPCL.NS": "Bharat Petroleum Corporation Ltd",
    "ONGC.NS": "Oil and Natural Gas Corporation Ltd",
    "HUDCO.NS": "Housing and Urban Development Corporation Ltd",
    "IRFC.NS": "Indian Railway Finance Corporation Ltd",
    "RCF.NS": "Rashtriya Chemicals and Fertilizers Ltd",
    "NTPC.NS": "NTPC Ltd",
    "POWERGRID.NS": "Power Grid Corporation of India Ltd",
    "IOC.NS": "Indian Oil Corporation Ltd",
    "GAIL.NS": "GAIL (India) Ltd",
    "RECLTD.NS": "REC Ltd",
    "NHPC.NS": "NHPC Ltd",
    "PFC.NS": "Power Finance Corporation Ltd",
    "SJVN.NS": "SJVN Ltd",
    "CHENNPETRO.NS": "Chennai Petroleum Corporation Ltd",
    "NLCINDIA.NS": "NLC India Ltd",
    "MRPL.NS": "Mangalore Refinery and Petrochemicals Ltd",
    "SBICARD.NS": "SBI Cards and Payment Services Ltd",
    "IFCI.NS": "IFCI Ltd",
    "MTNL.NS": "Mahanagar Telephone Nigam Ltd",
    # --- Added post-March-2023 (verified via web search, Aug 2026) ---
    "IREDA.NS": "Indian Renewable Energy Development Agency Ltd",  # equity IPO'd & listed 29 Nov 2023; bonds were already listed pre-IPO
}

# From Annexure-XVIII minus Annexure-XIX (CAG Report 23/2025) — bonds/
# debentures listed but NO listed equity as on 31 March 2023, MINUS IREDA
# (moved above, now dual-listed), PLUS NaBFID (new issuer since 2023).
# Ticker is None where no equity ticker exists.
DEBT_ONLY_CPSES: dict[str, Optional[str]] = {
    "ONGC Petro Additions Ltd": None,                                  # unlisted ONGC subsidiary
    "Inland Waterways Authority of India": None,                       # statutory corporation
    "AI Asset Holding Ltd": None,                                      # SPV (ex-Air India assets)
    "National Highways Authority of India": None,                      # statutory corporation
    "DME Development Ltd": None,                                       # NHAI subsidiary SPV
    "Nuclear Power Corporation of India Ltd": None,                    # unlisted (strategic/atomic energy)
    "Food Corporation of India": None,                                 # statutory corporation
    "National Cooperative Development Corporation": None,              # statutory corporation
    "National Insurance Company Ltd": None,                            # unlisted PSU insurer; merger/listing plan still under consideration as of Nov 2025, not finalized
    "THDC India Ltd": None,                                            # unlisted; majority-owned by NTPC since 2020, still a separate CPSE with listed bonds
    "Energy Efficiency Services Ltd": None,                            # unlisted JV
    "NLC Tamilnadu Power Ltd": None,                                   # unlisted NLC India subsidiary
    "India Infrastructure Finance Company Ltd": None,                  # unlisted
    "The Oriental Insurance Company Ltd": None,                        # unlisted PSU insurer; same merger plan as National Insurance, not finalized
    "Bharat Sanchar Nigam Ltd": None,                                  # unlisted (BSNL)
    # --- Added post-March-2023 (verified via web search, Aug 2026) ---
    "National Bank for Financing Infrastructure and Development": None,  # NaBFID; began lending Dec 2022, actively issuing/listing NCDs on BSE/NSE since 2023-2025, no listed equity
}


# ============================================================================
# 2. DATA MODEL
# ============================================================================

@dataclass
class FetchResult:
    ticker: str
    company: str
    success: bool
    error: Optional[str] = None
    rows: list[dict] = field(default_factory=list)


# ============================================================================
# 3. FINANCIAL DATA RETRIEVAL & FEATURE ENGINEERING
# ============================================================================

# Candidate field names — yfinance's schema varies by ticker/version, so we
# try several aliases and take the first that resolves.
_TOTAL_ASSETS_KEYS = ["Total Assets"]
_TOTAL_LIABILITIES_KEYS = [
    "Total Liabilities Net Minority Interest",
    "Total Liab",
    "Total Liabilities",
]
_TOTAL_REVENUE_KEYS = ["Total Revenue", "TotalRevenue", "Operating Revenue"]
_NET_INCOME_KEYS = ["Net Income", "Net Income Common Stockholders"]


def _first_available(df: pd.DataFrame, candidate_keys: list[str], column) -> Optional[float]:
    """Return the first matching row value for a set of candidate index
    labels, or None if none are present / value is NaN."""
    for key in candidate_keys:
        if key in df.index:
            try:
                val = df.loc[key, column]
                if pd.notna(val):
                    return float(val)
            except (KeyError, ValueError, TypeError):
                continue
    return None


def fetch_company_financials(ticker: str, company_name: str, max_retries: int = 2) -> FetchResult:
    """
    Pull annual balance sheet + income statement data for a single ticker
    and compute the three risk ratios for each fiscal period available.

    Never raises — all failures are captured in the returned FetchResult so
    the calling loop can continue processing the remaining tickers.
    """
    last_error: Optional[str] = None

    for attempt in range(1, max_retries + 1):
        try:
            tk = yf.Ticker(ticker)

            balance_sheet = tk.balance_sheet          # annual, columns = period-end dates
            income_stmt = tk.financials                # annual

            if balance_sheet is None or balance_sheet.empty:
                raise ValueError("Empty/missing balance sheet from yfinance")
            if income_stmt is None or income_stmt.empty:
                raise ValueError("Empty/missing income statement from yfinance")

            rows: list[dict] = []

            # Only compute for fiscal periods present in BOTH statements
            common_periods = [c for c in balance_sheet.columns if c in income_stmt.columns]
            if not common_periods:
                raise ValueError("No overlapping fiscal periods between statements")

            for period in sorted(common_periods, reverse=True):
                total_assets = _first_available(balance_sheet, _TOTAL_ASSETS_KEYS, period)
                total_liabilities = _first_available(balance_sheet, _TOTAL_LIABILITIES_KEYS, period)
                total_revenue = _first_available(income_stmt, _TOTAL_REVENUE_KEYS, period)
                net_income = _first_available(income_stmt, _NET_INCOME_KEYS, period)

                if total_assets in (None, 0):
                    # Can't compute any ratio without a non-zero asset base
                    logger.warning(
                        "%s | %s: Total Assets missing/zero — skipping ratios for this period",
                        ticker, period.date() if hasattr(period, "date") else period,
                    )
                    debt_to_asset = asset_turnover = roa = None
                else:
                    debt_to_asset = (
                        round(total_liabilities / total_assets, 4)
                        if total_liabilities is not None else None
                    )
                    asset_turnover = (
                        round(total_revenue / total_assets, 4)
                        if total_revenue is not None else None
                    )
                    roa = (
                        round(net_income / total_assets, 4)
                        if net_income is not None else None
                    )

                rows.append({
                    "ticker": ticker,
                    "company": company_name,
                    "fiscal_period_end": period.date() if hasattr(period, "date") else period,
                    "total_assets": total_assets,
                    "total_liabilities": total_liabilities,
                    "total_revenue": total_revenue,
                    "net_income": net_income,
                    "debt_to_asset_ratio": debt_to_asset,
                    "asset_turnover_ratio": asset_turnover,
                    "roa": roa,
                })

            return FetchResult(ticker=ticker, company=company_name, success=True, rows=rows)

        except Exception as exc:  # noqa: BLE001 — intentionally broad; we log & continue
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Attempt %d/%d failed for %s (%s): %s",
                            attempt, max_retries, ticker, company_name, last_error)
            if attempt < max_retries:
                time.sleep(1.5)  # brief backoff before retry

    return FetchResult(ticker=ticker, company=company_name, success=False, error=last_error)


# ============================================================================
# 4. ORCHESTRATION — BUILD THE UNIFIED DATAFRAME
# ============================================================================

def build_dual_listed_dataset(
    tickers: dict[str, str] = DUAL_LISTED_CPSES,
    pause_between_calls: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loop over all dual-listed CPSEs, fetch financials, and return:
        (data_df, failures_df)

    data_df      : one row per (company, fiscal period) with the 3 ratios
    failures_df  : one row per ticker that failed, with the error reason
    """
    all_rows: list[dict] = []
    failures: list[dict] = []

    total = len(tickers)
    for i, (ticker, company_name) in enumerate(tickers.items(), start=1):
        logger.info("[%d/%d] Fetching %s (%s)...", i, total, ticker, company_name)

        result = fetch_company_financials(ticker, company_name)

        if result.success and result.rows:
            all_rows.extend(result.rows)
        else:
            logger.error("FAILED: %s (%s) — %s", ticker, company_name, result.error)
            failures.append({
                "ticker": ticker,
                "company": company_name,
                "error": result.error or "No data rows returned",
            })

        time.sleep(pause_between_calls)  # be polite to the Yahoo endpoint

    data_df = pd.DataFrame(all_rows)
    failures_df = pd.DataFrame(failures)

    if not data_df.empty:
        data_df = data_df.sort_values(["company", "fiscal_period_end"], ascending=[True, False])
        data_df = data_df.reset_index(drop=True)

    return data_df, failures_df


def get_master_target_list() -> pd.DataFrame:
    """Return a single DataFrame describing all 36 target CPSE bond issuers."""
    dual_rows = [
        {"company": name, "ticker": ticker, "category": "Dual-Listed (Equity + Debt)"}
        for ticker, name in DUAL_LISTED_CPSES.items()
    ]
    debt_rows = [
        {"company": name, "ticker": ticker or "N/A", "category": "Debt-Only / Statutory Corporation"}
        for name, ticker in DEBT_ONLY_CPSES.items()
    ]
    return pd.DataFrame(dual_rows + debt_rows)


# ============================================================================
# 5. MAIN — RUN THE ENGINE
# ============================================================================

def main():
    logger.info("=" * 70)
    logger.info("CPSE Bond Monitor — Phase 1 Data Ingestion Engine")
    logger.info("=" * 70)

    master_list = get_master_target_list()
    logger.info(
        "Master target list: %d issuers (%d dual-listed, %d debt-only)",
        len(master_list), len(DUAL_LISTED_CPSES), len(DEBT_ONLY_CPSES),
    )
    master_list.to_csv("cpse_master_target_list.csv", index=False)

    logger.info("Beginning financial data retrieval for dual-listed CPSEs...")
    data_df, failures_df = build_dual_listed_dataset()

    logger.info("-" * 70)
    logger.info("Successfully retrieved data for %d company-period rows.", len(data_df))
    logger.info("Failed tickers: %d", len(failures_df))
    logger.info("-" * 70)

    if not data_df.empty:
        data_df.to_csv("cpse_dual_listed_financial_ratios.csv", index=False)
        logger.info("Saved: cpse_dual_listed_financial_ratios.csv")
        print("\nSample output:")
        print(data_df.head(10).to_string(index=False))

    if not failures_df.empty:
        failures_df.to_csv("cpse_fetch_failures.csv", index=False)
        logger.info("Saved: cpse_fetch_failures.csv (review these tickers manually)")
        print("\nFailures:")
        print(failures_df.to_string(index=False))

    return data_df, failures_df


if __name__ == "__main__":
    main()
