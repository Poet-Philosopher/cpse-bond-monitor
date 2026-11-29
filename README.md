# CPSE Bond Monitor

Same credit-risk engine as the Streamlit version, with a React front end.

- `backend/core.py` – the original logic (risk rules, random forest, Altman Z, stress test, CAM) with Streamlit removed
- `backend/server.py` – FastAPI endpoints + serves the built app
- `web/` – React + Vite + React Bits (CountUp, BlurText, AnimatedContent)

Run: `./run.sh` then open http://localhost:8000
Dev: `cd backend && uvicorn server:app --reload` and `cd web && npm run dev`

Z-Scores use live yfinance components when online (cached to `zscore_cache.json`); offline they fall back to the last value in the audit log.
