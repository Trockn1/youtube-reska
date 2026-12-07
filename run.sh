#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Создание виртуального окружения .venv и установка зависимостей..."
  python3 -m venv .venv
  ./.venv/bin/pip install -r requirements.txt
fi

echo "Запуск ClipPulse на http://127.0.0.1:8000 ..."
exec ./.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
