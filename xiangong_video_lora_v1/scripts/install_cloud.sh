#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DIFFSYNTH_ROOT="${DIFFSYNTH_ROOT:-/workspace/DiffSynth-Studio}"
DIFFSYNTH_COMMIT="${DIFFSYNTH_COMMIT:-50e5efbc8c4170b72878e826ddc735f926408c2d}"
DIFFSYNTH_REPOSITORY="https://github.com/modelscope/DiffSynth-Studio.git"

cd "$PROJECT_ROOT"
command -v nvidia-smi >/dev/null || { echo "[FAIL] nvidia-smi 不可用"; exit 1; }
command -v ffmpeg >/dev/null || { echo "[FAIL] ffmpeg 不可用"; exit 1; }

if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv --system-site-packages .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [[ -d "$DIFFSYNTH_ROOT/.git" ]]; then
  if [[ -n "$(git -C "$DIFFSYNTH_ROOT" status --porcelain --untracked-files=no)" ]]; then
    echo "[FAIL] DiffSynth-Studio 有未提交的源码修改，拒绝覆盖"
    exit 1
  fi
else
  mkdir -p "$(dirname "$DIFFSYNTH_ROOT")"
  git clone "$DIFFSYNTH_REPOSITORY" "$DIFFSYNTH_ROOT"
fi

git -C "$DIFFSYNTH_ROOT" fetch --depth 1 origin "$DIFFSYNTH_COMMIT"
git -C "$DIFFSYNTH_ROOT" checkout --detach "$DIFFSYNTH_COMMIT"
.venv/bin/python -m pip install -e "$DIFFSYNTH_ROOT"

if [[ ! -f .env ]]; then
  cp .env.cloud-smoke.example .env
  echo "[OK] 已创建云端验证配置 .env"
else
  echo "[OK] 保留现有 .env"
fi

.venv/bin/python scripts/doctor.py
.venv/bin/python scripts/validate_diffsynth.py
.venv/bin/python -m pytest -q
echo "[OK] 云端安装与验证完成"
