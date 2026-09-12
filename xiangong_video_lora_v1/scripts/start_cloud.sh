#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-7860}"
cd "$PROJECT_ROOT"

[[ -x .venv/bin/python ]] || { echo "[FAIL] 请先运行 bash scripts/install_cloud.sh"; exit 1; }
[[ -f .env ]] || { echo "[FAIL] 缺少 .env，请先运行安装脚本"; exit 1; }

.venv/bin/python scripts/doctor.py
.venv/bin/python scripts/validate_diffsynth.py
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT" --workers 1
