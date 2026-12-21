"""
FastAPI service for the CPSE Bond Monitor.
Reuses core.py (the original credit-risk logic) and serves the built React app.

Run:  uvicorn server:app --port 8000
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import core
import db as db_module
from engine import DEBT_ONLY_CPSES, DUAL_LISTED_CPSES

app = FastAPI(title="CPSE Bond Monitor")

# ---------------------------------------------------------------- bootstrap
db_module.init_db(core.DB_PATH)
_raw = core.load_data(core.DATA_PATH)
if _raw is None:
    raise RuntimeError("cpse_dual_listed_financial_ratios.csv missing - run engine.py first")
DF = core.add_risk_labels(core.merge_with_fallback(core.fill_missing_ratios(_raw)))
MODEL, MODEL_ACC = core.train_model(DF)
COMPANIES = sorted(DF["company"].dropna().unique().tolist())


# ---------------------------------------------------------------- helpers
def clean(v):
    """Make anything JSON-safe: NaN -> None, numpy -> python, Timestamp -> ISO."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp,)):
        return None if pd.isna(v) else v.date().isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if (math.isnan(float(v)) or math.isinf(float(v))) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def logged_z(company: str) -> Optional[float]:
    """Latest non-null Z-Score the app logged for this company (offline fallback)."""
    try:
        with db_module.get_connection(core.DB_PATH) as conn:
            r = conn.execute(
                "SELECT z_score FROM predictions_log WHERE company=? AND z_score IS NOT NULL "
                "ORDER BY timestamp DESC LIMIT 1", (company,)
            ).fetchone()
        return float(r["z_score"]) if r else None
    except Exception:
        return None


def latest_row(company: str, lo: Optional[int] = None, hi: Optional[int] = None):
    cdf = DF[DF["company"] == company].copy()
    if lo and hi and "fiscal_year" in cdf.columns:
        cdf = cdf[(cdf["fiscal_year"] >= lo) & (cdf["fiscal_year"] <= hi)]
    if cdf.empty:
        return None, cdf
    cdf = cdf.sort_values("fiscal_period_end", ascending=False)
    return cdf.iloc[0], cdf


def zscore_for(ticker, period, total_assets, total_liabilities, company, allow_live=True):
    """Returns (z, zone, source, inputs)."""
    inputs = {"working_capital": None, "retained_earnings": None, "ebit": None, "book_value_equity": None}
    if ticker and allow_live:
        inputs = core.get_latest_zscore_inputs(ticker, period)
    z = core.compute_altman_zscore(
        total_assets, total_liabilities,
        inputs.get("working_capital"), inputs.get("retained_earnings"),
        inputs.get("ebit"), inputs.get("book_value_equity"),
    )
    source = "components" if pd.notna(z) else None
    if pd.isna(z):
        lz = logged_z(company)
        if lz is not None:
            z, source = lz, "audit log"
    return z, core.classify_zscore(z), source, inputs


def entity_kind(company: str, ticker) -> str:
    if ticker in core.FINANCIAL_TICKERS:
        return "Financial / NBFC"
    return "Non-financial"


def issuer_summary(company: str) -> Optional[dict]:
    latest, cdf = latest_row(company)
    if latest is None:
        return None
    ticker = latest.get("ticker") if pd.notna(latest.get("ticker")) else None
    pred, conf = core.predict_risk(
        MODEL, latest.get("debt_to_asset_ratio"), latest.get("asset_turnover_ratio"), latest.get("roa"), ticker
    )
    z, zone, zsrc, _ = zscore_for(
        ticker, latest.get("fiscal_period_end"), latest.get("total_assets"),
        latest.get("total_liabilities"), company, allow_live=False,
    )
    agency = core.AGENCY_RATINGS.get(ticker) if ticker else None
    return clean({
        "company": company, "ticker": ticker,
        "short": (ticker or "").replace(".NS", "") or None,
        "sector": entity_kind(company, ticker),
        "period": latest.get("fiscal_period_end"),
        "total_assets": latest.get("total_assets"),
        "total_liabilities": latest.get("total_liabilities"),
        "total_revenue": latest.get("total_revenue"),
        "net_income": latest.get("net_income"),
        "debt_ratio": latest.get("debt_to_asset_ratio"),
        "asset_turnover": latest.get("asset_turnover_ratio"),
        "roa": latest.get("roa"),
        "risk": pred, "confidence": conf,
        "rule_risk": latest.get("Risk_Category"),
        "z_score": z, "z_zone": zone, "z_source": zsrc,
        "agency_rating": agency["rating"] if agency else None,
        "agency_confidence": agency["confidence"] if agency else None,
        "periods": int(len(cdf)),
    })


def calibration_rows() -> list[dict]:
    rows = []
    for tk, info in core.AGENCY_RATINGS.items():
        match = DF[DF["ticker"] == tk]
        if match.empty:
            continue
        r = match.sort_values("fiscal_period_end", ascending=False).iloc[0]
        pred, _ = core.predict_risk(MODEL, r.get("debt_to_asset_ratio"), r.get("asset_turnover_ratio"), r.get("roa"), tk)
        bucket = core.agency_rating_to_bucket(info["rating"])
        rows.append({
            "ticker": tk, "short": tk.replace(".NS", ""), "company": r.get("company"),
            "model": pred, "agency_bucket": bucket, "agency_rating": info["rating"],
            "confidence": info["confidence"], "match": pred == bucket,
        })
    return clean(rows)


# ---------------------------------------------------------------- API
@app.api_route("/healthz", methods=["GET", "HEAD"])
def healthz():
    """Cheap liveness check for Render and uptime monitors (many of them send HEAD)."""
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    cal = calibration_rows()
    acc = (sum(1 for r in cal if r["match"]) / len(cal)) if cal else None
    tickered = DF["ticker"].dropna().unique()
    return clean({
        "tracked_issuers": len(DUAL_LISTED_CPSES) + len(DEBT_ONLY_CPSES),
        "dual_listed": len(DUAL_LISTED_CPSES),
        "debt_only": len(DEBT_ONLY_CPSES),
        "with_data": len(COMPANIES),
        "tickered": int(len(tickered)),
        "model_accuracy": MODEL_ACC,
        "calibration_accuracy": acc,
        "calibration_n": len(cal),
        "fiscal_years": sorted(DF["fiscal_year"].dropna().unique().astype(int).tolist()),
        "companies": COMPANIES,
        "source_note": "CAG Report No. 23 of 2025, Annexures XVIII and XIX",
    })


@app.get("/api/issuers")
def issuers():
    rows = [s for s in (issuer_summary(c) for c in COMPANIES) if s]
    return rows


@app.get("/api/issuer")
def issuer(company: str, lo: Optional[int] = None, hi: Optional[int] = None, log: bool = True):
    latest, cdf = latest_row(company, lo, hi)
    if latest is None:
        raise HTTPException(404, f"No data for {company} in the selected range")
    ticker = latest.get("ticker") if pd.notna(latest.get("ticker")) else None
    period = latest.get("fiscal_period_end")
    pred, conf = core.predict_risk(
        MODEL, latest.get("debt_to_asset_ratio"), latest.get("asset_turnover_ratio"), latest.get("roa"), ticker
    )
    z, zone, zsrc, zin = zscore_for(
        ticker, period, latest.get("total_assets"), latest.get("total_liabilities"), company
    )
    agency = core.AGENCY_RATINGS.get(ticker) if ticker else None
    agency_bucket = core.agency_rating_to_bucket(agency["rating"]) if agency else None

    series = (
        cdf.dropna(subset=core.FEATURE_COLS, how="all").sort_values("fiscal_period_end")
        [["fiscal_period_end", "debt_to_asset_ratio", "asset_turnover_ratio", "roa"]]
    )
    history = clean([
        {"period": r.fiscal_period_end, "debt_ratio": r.debt_to_asset_ratio,
         "asset_turnover": r.asset_turnover_ratio, "roa": r.roa}
        for r in series.itertuples()
    ])

    drift = db_module.get_rating_drift(company, db_path=core.DB_PATH)

    data_source = latest.get("data_source")
    note = None
    if pd.notna(data_source) and "engine.py" not in str(data_source):
        note = str(data_source)

    cam = core.build_credit_appraisal_memo(
        company=company, ticker=ticker, period=period,
        debt_ratio=latest.get("debt_to_asset_ratio"), asset_turnover=latest.get("asset_turnover_ratio"),
        roa=latest.get("roa"), z_score=z, z_zone=zone, predicted_category=pred,
        confidence=conf, model_accuracy=MODEL_ACC, agency_info=agency, data_source=data_source,
    )

    # audit trail (best effort, same as the Streamlit app)
    if log:
      db_module.log_metrics_snapshot(
        ticker=ticker, company=company,
        fiscal_period_end=str(period.date()) if pd.notna(period) else None,
        total_assets=latest.get("total_assets"), total_liabilities=latest.get("total_liabilities"),
        debt_ratio=latest.get("debt_to_asset_ratio"), roa=latest.get("roa"), z_score=z if zsrc == "components" else None,
        predicted_risk=pred, db_path=core.DB_PATH,
      )
      db_module.log_prediction(
        ticker=ticker, company=company, predicted_risk=pred, confidence=conf,
        z_score=z if zsrc == "components" else None, z_zone=zone if zsrc == "components" else "Insufficient Data",
        model_accuracy=MODEL_ACC, db_path=core.DB_PATH,
      )

    raw = cdf.copy()
    raw["fiscal_period_end"] = raw["fiscal_period_end"].dt.date.astype(str)
    raw_cols = ["fiscal_period_end", "total_assets", "total_liabilities", "total_revenue",
                "net_income", "debt_to_asset_ratio", "asset_turnover_ratio", "roa", "Risk_Category"]
    return clean({
        "company": company, "ticker": ticker,
        "sector": entity_kind(company, ticker),
        "period": period,
        "total_assets": latest.get("total_assets"), "total_liabilities": latest.get("total_liabilities"),
        "total_revenue": latest.get("total_revenue"), "net_income": latest.get("net_income"),
        "debt_ratio": latest.get("debt_to_asset_ratio"),
        "asset_turnover": latest.get("asset_turnover_ratio"), "roa": latest.get("roa"),
        "risk": pred, "confidence": conf, "rule_risk": latest.get("Risk_Category"),
        "model_accuracy": MODEL_ACC,
        "z_score": z, "z_zone": zone, "z_source": zsrc,
        "z_inputs": zin if zsrc == "components" else None,
        "agency": ({**agency, "bucket": agency_bucket, "match": agency_bucket == pred} if agency else None),
        "data_note": note,
        "history": history,
        "drift": drift,
        "cam": cam,
        "cam_filename": f"{(ticker or company).replace('.NS', '').replace(' ', '_')}_Credit_Appraisal_Memo.md",
        "raw": raw[[c for c in raw_cols if c in raw.columns]].to_dict("records"),
        "thresholds": {
            "debt_ratio": ({"medium": 0.90, "high": 0.95} if ticker in core.FINANCIAL_TICKERS
                           else {"medium": 0.68, "high": 0.80}),
            "roa": ({"medium": 0.01, "high": 0.0} if ticker in core.FINANCIAL_TICKERS
                    else {"medium": 0.02, "high": 0.0}),
        },
    })


class StressIn(BaseModel):
    company: str
    interest_bps: float = 50
    revenue_pct: float = 0


@app.post("/api/stress")
def stress(body: StressIn):
    latest, _ = latest_row(body.company)
    if latest is None:
        raise HTTPException(404, "Unknown issuer")
    ta = latest.get("total_assets")
    if pd.isna(ta):
        return {"available": False, "reason": "Total assets unavailable for this issuer"}
    ticker = latest.get("ticker") if pd.notna(latest.get("ticker")) else None
    z, zone, zsrc, zin = zscore_for(
        ticker, latest.get("fiscal_period_end"), ta, latest.get("total_liabilities"), body.company
    )
    out = core.compute_stress(
        ta, latest.get("total_liabilities"), latest.get("total_revenue"), latest.get("net_income"),
        zin, body.interest_bps, body.revenue_pct, ticker,
    )
    return clean({
        "available": True,
        "debt_ratio": out["debt_ratio"], "roa": out["roa"], "zscore": out["zscore"],
        "risk": out["risk_category"],
        "base": {"debt_ratio": latest.get("debt_to_asset_ratio"), "roa": latest.get("roa"),
                 "zscore": z if zsrc == "components" else None},
        "z_note": None if zsrc == "components" else
        "Stressed Z-Score needs live yfinance components, which are not available for this issuer right now.",
    })


@app.get("/api/compare")
def compare(c: list[str] = Query(default=[])):
    out = []
    for company in c[:3]:
        latest, _ = latest_row(company)
        if latest is None:
            continue
        ticker = latest.get("ticker") if pd.notna(latest.get("ticker")) else None
        z, zone, zsrc, _ = zscore_for(
            ticker, latest.get("fiscal_period_end"), latest.get("total_assets"),
            latest.get("total_liabilities"), company,
        )
        out.append({
            "company": company, "short": (ticker or company).replace(".NS", ""),
            "debt_ratio": latest.get("debt_to_asset_ratio"),
            "asset_turnover": latest.get("asset_turnover_ratio"),
            "roa": latest.get("roa"), "z_score": z,
        })
    return clean(out)


@app.get("/api/calibration")
def calibration():
    rows = calibration_rows()
    acc = (sum(1 for r in rows if r["match"]) / len(rows)) if rows else None
    return {"rows": rows, "accuracy": acc, "n": len(rows),
            "tickered_total": int(DF["ticker"].dropna().nunique())}


@app.get("/api/pipeline")
def pipeline():
    df, meta_ = core.load_ebp_pipeline(core.EBP_PIPELINE_PATH)
    if df is None:
        raise HTTPException(500, "ebp_pipeline.json could not be loaded")
    return clean({"meta": meta_, "issuances": df.to_dict("records")})


@app.get("/api/policy")
def policy():
    df, meta_ = core.load_dipam_status(core.DIPAM_STATUS_PATH)
    if df is None:
        raise HTTPException(500, "dipam_status.json could not be loaded")
    recs = df.to_dict("records")
    for r in recs:
        r["flag"] = int(r["flag"]) if pd.notna(r["flag"]) else None
    counts = {str(k): int((df["flag"] == k).sum()) for k in core.POLICY_FLAGS}
    return clean({
        "meta": {k: v for k, v in (meta_ or {}).items() if k != "flag_legend"},
        "legend": {str(k): v for k, v in core.POLICY_FLAGS.items()},
        "counts": counts,
        "verified": int(df["verified"].sum()) if "verified" in df.columns else 0,
        "issuers": recs,
    })


@app.get("/api/cam", response_class=PlainTextResponse)
def cam(company: str):
    data = issuer(company, log=False)
    return PlainTextResponse(
        data["cam"], media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{data["cam_filename"]}"'},
    )


# ---------------------------------------------------------------- static React build
DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "dist")
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(DIST, path)
        if path and os.path.isfile(f):
            return FileResponse(f)
        return FileResponse(os.path.join(DIST, "index.html"))
