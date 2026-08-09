# 🏛️ CPSE Bond Monitor & Credit Risk Intelligence Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![SQLite](https://img.shields.io/badge/SQLite-3.0%2B-003B57.svg)](https://www.sqlite.org/)
[![Pytest Passed](https://img.shields.io/badge/Pytest-Passed-brightgreen.svg)](https://docs.pytest.org/)

An automated quantitative finance platform for tracking, evaluating, and predicting credit risk across **37 Central Public Sector Enterprises (CPSEs) and Statutory Corporations** in India. 

Ground-tested against **CAG Report No. 23 of 2025**, the platform combines machine learning credit classification, sector-aware balance sheet analysis, Altman Z-Score modeling, interactive stress testing, and real-time rating drift tracking.

---

## 🌟 Key Features

* **Sector-Aware AI Credit Classifier:** Automatically differentiates between Non-Banking Financial Corporations (NBFCs like PFC, REC, IRFC) and Industrial CPSEs, preventing high-leverage penalties and achieving **>90% calibration accuracy** against CRISIL/ICRA AAA rating benchmarks.
* **Altman Z-Score Engine (Emerging Markets Variant):** Fetches live financial statement components via `yfinance` to calculate four-factor Z-Scores for emerging market non-manufacturing entities.
* **Interactive Scenario & P&L Stress Tester:** Allows credit analysts to simulate real-time interest-rate shocks (+50 to +300 bps) and revenue contractions (-30% to +10%) to observe dynamic changes in ROA, Z-Scores, and default risk ratings.
* **Credit Appraisal Memo (CAM) Exporter:** One-click automated generation of formatted Markdown (`.md`) credit memos for Investment Committee presentations.
* **SQLite Persistence & Rating Drift Audit Trail:** Stores run-time predictions in `cpse_bond_monitor.db` to log historical rating changes over time.
* **Primary Debt Market (DCM) Pipeline:** Tracks active private placements, bidding dates, and rating agency rationales across BSE-BOND and NSE-EBP frameworks.
* **DIPAM Policy Flag Tracker:** Monitors strategic disinvestment and privatisation stages (Flags 0 to 3) as classified by DIPAM and NITI Aayog.

---

## 🧮 Quantitative Framework

### 1. Altman Z-Score (Emerging Markets Non-Manufacturing)

$$Z = 6.56X_1 + 3.26X_2 + 6.72X_3 + 1.05X_4$$

Where:
* $X_1 = \frac{\text{Working Capital}}{\text{Total Assets}}$
* $X_2 = \frac{\text{Retained Earnings}}{\text{Total Assets}}$
* $X_3 = \frac{\text{EBIT}}{\text{Total Assets}}$
* $X_4 = \frac{\text{Book Value of Equity}}{\text{Total Liabilities}}$

**Classification Zones:**
* $Z > 2.6$: Safe / Low Risk 🟢
* $1.1 < Z \le 2.6$: Grey / Medium Risk 🟠
* $Z \le 1.1$: Distress / High Risk 🔴

---

## 📁 Repository Structure

| File | Description |
| :--- | :--- |
| `app.py` | Full Streamlit intelligence dashboard and machine learning execution engine |
| `engine.py` | Phase 1 automated data ingestion engine with `yfinance` retry logic |
| `db.py` | SQLite database manager for tracking historical rating drift |
| `test_engine.py` | Pytest suite covering ratio math, Z-Score edge cases, and SQLite integrity |
| `ebp_pipeline.json` | Curated primary market debt issuance ledger |
| `dipam_status.json` | Curated DIPAM privatisation status ledger for all 37 CPSEs |
| `cpse_dual_listed_financial_ratios.csv` | Extracted 4-year historical financial ratio dataset |

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/Poet-Philosopher/cpse-bond-monitor.git](https://github.com/Poet-Philosopher/cpse-bond-monitor.git)
cd cpse-bond-monitor