#!/usr/bin/env bash
set -uo pipefail
cd /workspace/a2
export PATH=$HOME/.local/bin:$PATH HF_HOME=/root/hf UV_PROJECT_ENVIRONMENT=/root/venv UV_CACHE_DIR=/root/uvcache PYTHONUNBUFFERED=1
PARALLEL=${PARALLEL:-6}

step() {
  echo "=== $(date -u +%H:%M:%S) $*"
  uv run python "$@" || echo "!!! FAILED: $*"
}

step scripts/extract.py --batch 64
mkdir -p results/encoders && for d in cache/*/; do [ -f "$d/meta.json" ] && cp "$d/meta.json" "results/encoders/$(basename "$d").json"; done
[ -f results/recipe_cv.json ] || step scripts/recipe.py

echo "=== $(date -u +%H:%M:%S) grid"
mkdir -p runs
for enc in dinov2_s14 dinov3_s16 dino_s16; do for seed in 0 1 2; do echo "$enc $seed"; done; done |
  xargs -P "$PARALLEL" -L 1 bash -c 'uv run python scripts/run_al.py --encoders $0 --seeds $1 > runs/grid_$0_s$1.log 2>&1; echo "finished $0 s$1 exit $?"'

step scripts/viz_uncertainty.py --encoder dinov2_s14
step scripts/viz_uncertainty.py --encoder dinov3_s16
echo "=== $(date -u +%H:%M:%S) ALL DONE"
