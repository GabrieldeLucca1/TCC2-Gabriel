#!/usr/bin/env bash
set -e

echo "=== Cloud Calculator ==="

# 1. Start PostgreSQL (if Docker is available)
if command -v docker &> /dev/null; then
  echo "Starting PostgreSQL via Docker..."
  docker compose up -d db
  sleep 3
fi

# 2. Run ETL if database is empty
echo "Checking database..."
python scripts/run_etl.py --providers Azure

# 3. Train ML models
echo "Training ML models..."
python scripts/train.py

# 4. Start API
echo "Starting API server..."
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# 5. Start frontend
echo "Starting frontend..."
cd web && npm run dev &
FRONT_PID=$!

echo ""
echo "API:      http://localhost:8000"
echo "Frontend: http://localhost:3000"
echo ""

trap "kill $API_PID $FRONT_PID 2>/dev/null" EXIT
wait
