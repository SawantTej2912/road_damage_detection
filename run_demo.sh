#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="${RDD_DEMO_VENV:-$ROOT/.venv}"
if [[ ! -x "$VENV/bin/streamlit" ]]; then
  echo "Missing demo venv at $VENV"
  echo "Create: python3 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt -r requirements.txt"
  exit 1
fi
cd "$ROOT"
exec "$VENV/bin/streamlit" run dashboard/app.py
