# CPSE Bond Monitor

Credit-risk monitor for bond-issuing Indian Central Public Sector Enterprises (CPSEs) and statutory corporations. The issuer list is drawn from CAG Report No. 23 of 2025, Annexures XVIII and XIX.

**Live app:** https://cpse-bond-monitor.onrender.com

## Coverage

| | Issuers |
| :--- | ---: |
| Tracked | 37 (21 dual-listed, 16 debt-only) |
| With financial data | 26 |
| With an equity ticker | 21 |

## What it does

- **Overview:** a risk map and list of issuers by risk category.
- **Issuer analysis:** ratio trends, model assessment, Altman Z-Score, stress test, peer comparison (up to three issuers), rating drift log and a downloadable credit appraisal memo in Markdown.
- **Primary pipeline:** a curated ledger of bond issuances and rating rationales.
- **Policy tracker:** DIPAM disinvestment status (flags 0 to 3).

## Method

### Risk labels

Thresholds depend on the sector, because high leverage is normal for lenders.

| | Medium risk | High risk |
| :--- | :--- | :--- |
| Financial / NBFC | debt-to-asset above 90%, or ROA below 1% | debt-to-asset above 95%, or ROA below 0 |
| Non-financial | debt-to-asset above 68%, or ROA below 2% | debt-to-asset above 80%, or ROA below 0 |

A random forest is trained on these rule-based labels using debt-to-asset, asset turnover and ROA.

### Altman Z-Score (emerging markets, non-manufacturing)

$$Z = 6.56X_1 + 3.26X_2 + 6.72X_3 + 1.05X_4$$

$X_1$ = working capital / total assets, $X_2$ = retained earnings / total assets, $X_3$ = EBIT / total assets, $X_4$ = book equity / total liabilities.

Above 2.6 is safe, above 1.1 up to 2.6 is grey, and 1.1 or below is distress.

### Stress test

Interest-rate shocks of +50 to +300 bps and revenue changes of -30% to +10%, using a simplified single-period model with an assumed 25% tax rate.

## Limitations

- The model learns the rule-based labels, so its hold-out accuracy shows agreement with those rules, not an ability to predict defaults.
- Against agency ratings it matches 11 of 12 issuers. This is a small hand-curated sample, not a backtest, and 7 of the 12 ratings are inferred rather than individually verified.
- Full balance sheets are not available for every issuer. Some fallback figures are approximate and are noted in the app.
- Z-Score components come from live `yfinance` data and may be unavailable or rate-limited. The app then falls back to the last logged value, if there is one.
- The hosted app runs on Render's free plan, where the SQLite audit log is reset on every restart or redeploy.

This is a student project for analysis and learning, not investment advice.

## Run locally

Needs Python 3 (Render uses 3.12) and Node.js 20.19 or later.

```bash
git clone https://github.com/Poet-Philosopher/cpse-bond-monitor.git
cd cpse-bond-monitor
./run.sh
```

Then open http://localhost:8000.

For development, run these in two terminals:

```bash
cd backend && uvicorn server:app --reload
cd web && npm install && npm run dev
```

## Tests

The tests cover the original Streamlit app, so they need two extra packages:

```bash
cd backend
pip install -r requirements.txt streamlit plotly
pytest
```

## Project layout

| Path | Contents |
| :--- | :--- |
| `backend/core.py` | Risk rules, random forest, Z-Score, stress test, memo |
| `backend/server.py` | FastAPI endpoints, `/healthz`, serves the built front end |
| `backend/engine.py` | Issuer universe and `yfinance` data ingestion |
| `backend/db.py` | SQLite prediction and drift log |
| `backend/*.json`, `backend/*.csv` | Issuance ledger, DIPAM status and financial ratios |
| `web/` | React, TypeScript and Vite front end |
| `render.yaml` | Render deployment settings |

The Python files at the repository root belong to the earlier Streamlit version.

## Deployment

Pushes to `main` deploy to Render. An external UptimeRobot monitor checks `/healthz` every 5 minutes to keep the free instance awake, and a GitHub Actions job runs a backup check every 6 hours.
