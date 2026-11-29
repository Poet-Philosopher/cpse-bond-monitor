"""
============================================================================
CPSE Bond Monitor — test_engine.py
============================================================================

Pytest suite covering:
  1. engine.fetch_company_financials() retry/failure handling (mocked
     yfinance — no real network calls, so this runs offline and fast).
  2. Ratio math: zero division, negative net income, missing fields.
  3. app.compute_altman_zscore() boundary conditions.
  4. db.py SQLite read/write integrity.

Run with:
    pip install pytest --break-system-packages
    pytest test_engine.py -v

Notes
-----
* engine.py imports yfinance at module load time. Tests that exercise
  fetch_company_financials() monkeypatch `engine.yf.Ticker` directly
  rather than hitting the network — this suite must pass with zero
  internet access.
* app.py imports streamlit and calls st.cache_data/st.cache_resource as
  decorators, which work fine outside a running Streamlit server (they
  just skip caching), so app.py's pure functions are testable directly.
* Each test uses a temporary SQLite file (via the tmp_path fixture) so
  the suite never touches a real cpse_bond_monitor.db.
============================================================================
"""

from __future__ import annotations

import math
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import db as db_module

# app.py and engine.py both do real work at import time (e.g. checking for
# streamlit/yfinance) but neither makes network calls on import, so a plain
# import is safe and fast.
import engine
import app as app_module


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def temp_db_path(tmp_path):
    """A fresh SQLite file path per test, auto-cleaned by pytest's tmp_path."""
    return str(tmp_path / "test_cpse_bond_monitor.db")


def _make_fake_yf_ticker(balance_sheet: pd.DataFrame | None, financials: pd.DataFrame | None):
    """Build a MagicMock standing in for yfinance.Ticker(ticker)."""
    fake_ticker = MagicMock()
    fake_ticker.balance_sheet = balance_sheet
    fake_ticker.financials = financials
    return fake_ticker


# ============================================================================
# 1. engine.fetch_company_financials() — retry & failure handling
# ============================================================================

class TestFetchCompanyFinancials:
    def test_success_single_period(self, monkeypatch):
        """Happy path: one fiscal period, all fields present, ratios computed correctly."""
        period = pd.Timestamp("2024-03-31")
        balance_sheet = pd.DataFrame({period: {
            "Total Assets": 1000.0,
            "Total Liabilities Net Minority Interest": 400.0,
        }})
        financials = pd.DataFrame({period: {
            "Total Revenue": 500.0,
            "Net Income": 50.0,
        }})

        fake_ticker = _make_fake_yf_ticker(balance_sheet, financials)
        monkeypatch.setattr(engine.yf, "Ticker", lambda t: fake_ticker)

        result = engine.fetch_company_financials("FAKE.NS", "Fake Co")

        assert result.success is True
        assert result.error is None
        assert len(result.rows) == 1
        row = result.rows[0]
        assert row["debt_to_asset_ratio"] == pytest.approx(0.4)
        assert row["asset_turnover_ratio"] == pytest.approx(0.5)
        assert row["roa"] == pytest.approx(0.05)

    def test_empty_balance_sheet_triggers_retry_then_fails(self, monkeypatch):
        """Empty balance sheet on every attempt -> exhausts retries -> success=False."""
        fake_ticker = _make_fake_yf_ticker(pd.DataFrame(), pd.DataFrame())
        monkeypatch.setattr(engine.yf, "Ticker", lambda t: fake_ticker)
        # Skip the real 1.5s backoff sleep so the test runs instantly.
        monkeypatch.setattr(engine.time, "sleep", lambda s: None)

        result = engine.fetch_company_financials("BAD.NS", "Bad Co", max_retries=2)

        assert result.success is False
        assert result.rows == []
        assert result.error is not None
        assert "Empty" in result.error or "empty" in result.error.lower()

    def test_retry_recovers_on_second_attempt(self, monkeypatch):
        """First call raises, second call (retry) succeeds -> overall success=True."""
        period = pd.Timestamp("2024-03-31")
        good_bs = pd.DataFrame({period: {"Total Assets": 100.0, "Total Liab": 50.0}})
        good_fin = pd.DataFrame({period: {"Total Revenue": 20.0, "Net Income": 5.0}})

        call_count = {"n": 0}

        def flaky_ticker(t):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ConnectionError("simulated transient network failure")
            return _make_fake_yf_ticker(good_bs, good_fin)

        monkeypatch.setattr(engine.yf, "Ticker", flaky_ticker)
        monkeypatch.setattr(engine.time, "sleep", lambda s: None)

        result = engine.fetch_company_financials("FLAKY.NS", "Flaky Co", max_retries=2)

        assert call_count["n"] == 2
        assert result.success is True
        assert len(result.rows) == 1

    def test_no_overlapping_periods_fails_gracefully(self, monkeypatch):
        """Balance sheet and income statement have disjoint period columns."""
        bs = pd.DataFrame({pd.Timestamp("2024-03-31"): {"Total Assets": 100.0}})
        fin = pd.DataFrame({pd.Timestamp("2023-03-31"): {"Total Revenue": 10.0}})
        fake_ticker = _make_fake_yf_ticker(bs, fin)
        monkeypatch.setattr(engine.yf, "Ticker", lambda t: fake_ticker)
        monkeypatch.setattr(engine.time, "sleep", lambda s: None)

        result = engine.fetch_company_financials("MISMATCH.NS", "Mismatch Co", max_retries=1)

        assert result.success is False
        assert "overlapping" in result.error.lower()

    def test_never_raises_even_on_unexpected_exception(self, monkeypatch):
        """A totally unexpected exception type must still be caught, not propagated."""
        def explode(t):
            raise RuntimeError("something bizarre happened")

        monkeypatch.setattr(engine.yf, "Ticker", explode)
        monkeypatch.setattr(engine.time, "sleep", lambda s: None)

        # Must not raise -- the whole point of fetch_company_financials is
        # that a single bad ticker can never crash the calling loop.
        result = engine.fetch_company_financials("EXPLODE.NS", "Explode Co", max_retries=2)
        assert result.success is False
        assert "RuntimeError" in result.error


# ============================================================================
# 2. Ratio math — zero division, negative net income, missing fields
# ============================================================================

class TestRatioMath:
    def test_zero_total_assets_produces_none_not_crash(self, monkeypatch):
        """Total Assets == 0 must short-circuit to None ratios, never ZeroDivisionError."""
        period = pd.Timestamp("2024-03-31")
        bs = pd.DataFrame({period: {"Total Assets": 0.0, "Total Liab": 100.0}})
        fin = pd.DataFrame({period: {"Total Revenue": 50.0, "Net Income": -10.0}})
        fake_ticker = _make_fake_yf_ticker(bs, fin)
        monkeypatch.setattr(engine.yf, "Ticker", lambda t: fake_ticker)

        result = engine.fetch_company_financials("ZERO.NS", "Zero Assets Co")

        assert result.success is True
        row = result.rows[0]
        assert row["debt_to_asset_ratio"] is None
        assert row["asset_turnover_ratio"] is None
        assert row["roa"] is None

    def test_negative_net_income_produces_negative_roa(self, monkeypatch):
        """A loss-making company must yield a negative (not clamped/absolute) ROA."""
        period = pd.Timestamp("2024-03-31")
        bs = pd.DataFrame({period: {"Total Assets": 1000.0, "Total Liab": 700.0}})
        fin = pd.DataFrame({period: {"Total Revenue": 200.0, "Net Income": -150.0}})
        fake_ticker = _make_fake_yf_ticker(bs, fin)
        monkeypatch.setattr(engine.yf, "Ticker", lambda t: fake_ticker)

        result = engine.fetch_company_financials("LOSS.NS", "Loss Co")
        row = result.rows[0]
        assert row["roa"] == pytest.approx(-0.15)
        assert row["roa"] < 0

    def test_missing_liabilities_field_yields_none_debt_ratio_only(self, monkeypatch):
        """Missing Total Liabilities should not block computing the other two ratios."""
        period = pd.Timestamp("2024-03-31")
        bs = pd.DataFrame({period: {"Total Assets": 500.0}})  # no liabilities row at all
        fin = pd.DataFrame({period: {"Total Revenue": 100.0, "Net Income": 25.0}})
        fake_ticker = _make_fake_yf_ticker(bs, fin)
        monkeypatch.setattr(engine.yf, "Ticker", lambda t: fake_ticker)

        result = engine.fetch_company_financials("PARTIAL.NS", "Partial Co")
        row = result.rows[0]
        assert row["debt_to_asset_ratio"] is None
        assert row["asset_turnover_ratio"] == pytest.approx(0.2)
        assert row["roa"] == pytest.approx(0.05)

    def test_assign_risk_category_boundaries_non_financial(self):
        """Non-financial (sovereign-backed) thresholds: no ticker, or a
        ticker not in FINANCIAL_TICKERS, uses the stricter leverage bounds."""
        f = app_module.assign_risk_category
        assert f(0.81, 0.10) == "High Risk"           # debt > 0.80
        assert f(0.30, -0.001) == "High Risk"          # roa < 0
        assert f(0.80, 0.10) == "Medium Risk"          # debt == 0.80, upper bound of medium band
        assert f(0.68, 0.019) == "Medium Risk"         # roa just under 0.02 medium upper bound
        assert f(0.68, 0.021) == "Low Risk"            # exact debt boundary + roa just above 0.02
        assert f(np.nan, 0.10) == "Insufficient Data"
        assert f(0.30, np.nan) == "Insufficient Data"
        # Explicitly non-financial ticker behaves identically to no ticker
        assert f(0.81, 0.10, "ONGC.NS") == "High Risk"

    def test_assign_risk_category_boundaries_financial(self):
        """Financial/NBFC tickers (FINANCIAL_TICKERS) get the wider,
        NBFC-appropriate leverage bounds — high leverage alone should NOT
        flag PFC/REC-style lenders as risky the way it would an industrial
        CPSE, since high leverage is their normal business model."""
        f = app_module.assign_risk_category
        assert f(0.96, 0.02, "PFC.NS") == "High Risk"       # debt > 0.95
        assert f(0.85, -0.001, "RECLTD.NS") == "High Risk"  # roa < 0 overrides leverage
        assert f(0.95, 0.02, "IRFC.NS") == "Medium Risk"    # debt == 0.95, upper bound of medium band
        assert f(0.90, 0.009, "HUDCO.NS") == "Medium Risk"  # roa just under 0.01 medium upper bound
        assert f(0.90, 0.011, "IREDA.NS") == "Low Risk"     # exact debt boundary + roa just above 0.01
        # The same 0.85 debt ratio that's fine for a financial ticker...
        assert f(0.85, 0.02, "IFCI.NS") == "Low Risk"
        # ...would be High Risk for a non-financial one at the old-style threshold
        assert f(0.85, 0.02, "SAIL.NS") == "High Risk"


# ============================================================================
# 3. app.compute_altman_zscore() — boundary conditions
# ============================================================================

class TestAltmanZScore:
    def test_normal_healthy_company(self):
        z = app_module.compute_altman_zscore(
            total_assets=1000, total_liabilities=400,
            working_capital=200, retained_earnings=300,
            ebit=150, book_value_equity=600,
        )
        expected = 6.56 * (200 / 1000) + 3.26 * (300 / 1000) + 6.72 * (150 / 1000) + 1.05 * (600 / 400)
        assert z == pytest.approx(expected)
        assert app_module.classify_zscore(z) in ("Safe / Low Risk", "Grey / Medium Risk", "Distress / High Risk")

    def test_zero_total_assets_returns_nan_not_crash(self):
        z = app_module.compute_altman_zscore(
            total_assets=0, total_liabilities=400,
            working_capital=200, retained_earnings=300,
            ebit=150, book_value_equity=600,
        )
        assert pd.isna(z)

    def test_zero_total_liabilities_returns_nan_not_crash(self):
        """The 1.05 * BVE/TL term would divide by zero -- must short-circuit to NaN."""
        z = app_module.compute_altman_zscore(
            total_assets=1000, total_liabilities=0,
            working_capital=200, retained_earnings=300,
            ebit=150, book_value_equity=600,
        )
        assert pd.isna(z)

    def test_missing_component_returns_nan(self):
        z = app_module.compute_altman_zscore(
            total_assets=1000, total_liabilities=400,
            working_capital=None, retained_earnings=300,
            ebit=150, book_value_equity=600,
        )
        assert pd.isna(z)

    def test_extreme_leverage_classifies_as_distress(self):
        """Extreme leverage (liabilities >> assets, negative equity) -> deep Distress zone."""
        z = app_module.compute_altman_zscore(
            total_assets=1000, total_liabilities=5000,
            working_capital=-2000, retained_earnings=-3000,
            ebit=-500, book_value_equity=-4000,
        )
        assert z < 1.1
        assert app_module.classify_zscore(z) == "Distress / High Risk"

    def test_extremely_strong_balance_sheet_classifies_as_safe(self):
        """Near-zero liabilities, strong equity/earnings -> comfortably Safe zone."""
        z = app_module.compute_altman_zscore(
            total_assets=1000, total_liabilities=50,
            working_capital=700, retained_earnings=600,
            ebit=400, book_value_equity=950,
        )
        assert z > 2.6
        assert app_module.classify_zscore(z) == "Safe / Low Risk"

    def test_classify_zscore_exact_boundaries(self):
        assert app_module.classify_zscore(2.61) == "Safe / Low Risk"
        assert app_module.classify_zscore(2.6) == "Grey / Medium Risk"   # not > 2.6
        assert app_module.classify_zscore(1.11) == "Grey / Medium Risk"
        assert app_module.classify_zscore(1.1) == "Distress / High Risk"  # not > 1.1
        assert app_module.classify_zscore(np.nan) == "Insufficient Data"


# ============================================================================
# 4. db.py — SQLite read/write integrity
# ============================================================================

class TestDatabaseIntegrity:
    def test_init_db_creates_both_tables(self, temp_db_path):
        assert db_module.init_db(temp_db_path) is True
        with db_module.get_connection(temp_db_path) as conn:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()}
        assert "metrics_history" in tables
        assert "predictions_log" in tables

    def test_init_db_is_idempotent(self, temp_db_path):
        """Calling init_db twice must not error or duplicate tables."""
        assert db_module.init_db(temp_db_path) is True
        assert db_module.init_db(temp_db_path) is True  # second call, same path

    def test_log_and_read_metrics_snapshot_roundtrip(self, temp_db_path):
        db_module.init_db(temp_db_path)
        ok = db_module.log_metrics_snapshot(
            ticker="ONGC.NS", company="Oil and Natural Gas Corporation Ltd",
            fiscal_period_end="2026-03-31", total_assets=1000.0,
            total_liabilities=400.0, debt_ratio=0.4, roa=0.05,
            z_score=2.1, predicted_risk="Medium Risk", db_path=temp_db_path,
        )
        assert ok is True

        history = db_module.get_metrics_history("Oil and Natural Gas Corporation Ltd", db_path=temp_db_path)
        assert len(history) == 1
        assert history[0]["ticker"] == "ONGC.NS"
        assert history[0]["debt_ratio"] == pytest.approx(0.4)
        assert history[0]["predicted_risk"] == "Medium Risk"

    def test_log_and_read_prediction_roundtrip(self, temp_db_path):
        db_module.init_db(temp_db_path)
        ok = db_module.log_prediction(
            ticker="NTPC.NS", company="NTPC Ltd", predicted_risk="Low Risk",
            confidence=0.87, z_score=3.2, z_zone="Safe / Low Risk",
            model_accuracy=0.81, db_path=temp_db_path,
        )
        assert ok is True

        log = db_module.get_predictions_log("NTPC Ltd", db_path=temp_db_path)
        assert len(log) == 1
        assert log[0]["predicted_risk"] == "Low Risk"
        assert log[0]["confidence"] == pytest.approx(0.87)

    def test_rating_drift_dedupes_unchanged_consecutive_runs(self, temp_db_path):
        """Three identical predictions in a row should collapse to one drift point."""
        db_module.init_db(temp_db_path)
        for _ in range(3):
            db_module.log_prediction(
                ticker="SAIL.NS", company="Steel Authority of India Ltd",
                predicted_risk="High Risk", confidence=0.9, z_score=0.8,
                z_zone="Distress / High Risk", model_accuracy=0.8, db_path=temp_db_path,
            )
        # A genuine change on the 4th run.
        db_module.log_prediction(
            ticker="SAIL.NS", company="Steel Authority of India Ltd",
            predicted_risk="Medium Risk", confidence=0.7, z_score=1.5,
            z_zone="Grey / Medium Risk", model_accuracy=0.8, db_path=temp_db_path,
        )

        drift = db_module.get_rating_drift("Steel Authority of India Ltd", db_path=temp_db_path)
        # 3 identical runs -> 1 point, + 1 changed run -> 1 point = 2 total.
        assert len(drift) == 2
        assert drift[0]["predicted_risk"] == "High Risk"
        assert drift[1]["predicted_risk"] == "Medium Risk"

    def test_missing_company_returns_empty_list_not_error(self, temp_db_path):
        db_module.init_db(temp_db_path)
        assert db_module.get_metrics_history("Nonexistent Co", db_path=temp_db_path) == []
        assert db_module.get_predictions_log("Nonexistent Co", db_path=temp_db_path) == []
        assert db_module.get_rating_drift("Nonexistent Co", db_path=temp_db_path) == []

    def test_clear_all_empties_both_tables(self, temp_db_path):
        db_module.init_db(temp_db_path)
        db_module.log_metrics_snapshot(
            ticker="X.NS", company="X Co", fiscal_period_end="2026-03-31",
            total_assets=1, total_liabilities=1, debt_ratio=1, roa=0,
            z_score=1, predicted_risk="Medium Risk", db_path=temp_db_path,
        )
        db_module.log_prediction(
            ticker="X.NS", company="X Co", predicted_risk="Medium Risk",
            confidence=0.5, z_score=1, z_zone="Grey / Medium Risk",
            model_accuracy=0.5, db_path=temp_db_path,
        )
        assert db_module.clear_all(temp_db_path) is True
        assert db_module.get_metrics_history("X Co", db_path=temp_db_path) == []
        assert db_module.get_predictions_log("X Co", db_path=temp_db_path) == []

    def test_write_functions_never_raise_on_bad_path(self):
        """An unwritable/invalid db path must degrade to a False return, not an exception."""
        bad_path = "/nonexistent_directory_xyz/should_fail.db"
        result = db_module.log_metrics_snapshot(
            ticker="X.NS", company="X Co", fiscal_period_end="2026-03-31",
            total_assets=1, total_liabilities=1, debt_ratio=1, roa=0,
            z_score=1, predicted_risk="Medium Risk", db_path=bad_path,
        )
        assert result is False  # never raises


# ============================================================================
# 5. Credit Appraisal Memo (CAM) export
# ============================================================================

class TestCreditAppraisalMemo:
    def test_memo_contains_all_required_fields(self):
        """The CAM must surface company name, ratios, Z-Score, AI prediction,
        and agency rating match — the exact fields the brief specified."""
        agency_info = {"rating": "ICRA AAA (Stable)", "confidence": "verified", "source": "Test source"}
        memo = app_module.build_credit_appraisal_memo(
            company="Test CPSE Ltd", ticker="TEST.NS", period=pd.Timestamp("2026-03-31"),
            debt_ratio=0.55, asset_turnover=0.8, roa=0.03, z_score=2.1,
            z_zone="Grey / Medium Risk", predicted_category="Medium Risk",
            confidence=0.87, model_accuracy=0.81, agency_info=agency_info,
            data_source="yfinance (Phase 1 engine.py)",
        )
        assert "Test CPSE Ltd" in memo
        assert "TEST.NS" in memo
        assert "55.00%" in memo          # debt ratio
        assert "3.00%" in memo           # roa
        assert "2.10" in memo            # z-score
        assert "Medium Risk" in memo
        assert "ICRA AAA (Stable)" in memo
        assert "MATCH" in memo           # match/mismatch verdict present

    def test_memo_handles_missing_agency_rating_gracefully(self):
        """No crash and a clear 'not on file' message when AGENCY_RATINGS has no entry."""
        memo = app_module.build_credit_appraisal_memo(
            company="Untracked Co", ticker="UNTRACKED.NS", period=pd.NaT,
            debt_ratio=np.nan, asset_turnover=np.nan, roa=np.nan, z_score=np.nan,
            z_zone="Insufficient Data", predicted_category="Insufficient Data",
            confidence=None, model_accuracy=None, agency_info=None,
            data_source=None,
        )
        assert "Untracked Co" in memo
        assert "Not on file" in memo
        assert "N/A" in memo


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
