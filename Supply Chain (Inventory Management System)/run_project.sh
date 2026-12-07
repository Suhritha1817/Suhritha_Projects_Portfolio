#!/usr/bin/env bash
set -e

# Create venv if missing
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Initialize DB (app will also init on startup)
python - <<'PY'
import sqlite3, os
BASE = os.path.dirname(__file__)
DB = os.path.join(BASE, 'app.db')
SCHEMA = os.path.join(BASE, 'app_schema.sql')
if not os.path.exists(DB):
    print('Creating database...')
    with open(SCHEMA,'r') as f:
        sql=f.read()
    conn=sqlite3.connect(DB)
    conn.executescript(sql)
    conn.commit()
    conn.close()
else:
    print('Database exists, skipping creation')
PY

echo 'Starting server on http://127.0.0.1:8000'
uvicorn app:app --reload --host 127.0.0.1 --port 8000
