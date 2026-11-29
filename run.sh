#!/usr/bin/env bash
# One command: builds the React app (first run) and serves app + API on http://localhost:8000
set -e
cd "$(dirname "$0")"
pip install -q -r backend/requirements.txt
[ -d web/dist ] || (cd web && npm install && npm run build)
cd backend && uvicorn server:app --port 8000
