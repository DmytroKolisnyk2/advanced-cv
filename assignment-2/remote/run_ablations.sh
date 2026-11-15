#!/usr/bin/env bash
set -uo pipefail
cd /workspace/a2
export PATH=$HOME/.local/bin:$PATH HF_HOME=/root/hf UV_PROJECT_ENVIRONMENT=/root/venv UV_CACHE_DIR=/root/uvcache PYTHONUNBUFFERED=1
mkdir -p runs
for enc in dinov2_s14 dinov3_s16; do for seed in 0 1 2; do
  echo "$enc $seed results/runs_ablation/cls maxherding,uherding_ent al.image_vector=cls"
  echo "$enc $seed results/runs_ablation/sigma1 maxherding al.maxherding_sigma=1.0"
done; done |
  xargs -P "${PARALLEL:-6}" -L 1 bash -c 'uv run python scripts/run_al.py --skip-full --encoders $0 --seeds $1 --out $2 --methods ${3//,/ } --set $4 > runs/abl_$(basename $2)_$0_s$1.log 2>&1; echo "finished $2 $0 s$1 exit $?"'
echo "ABLATIONS DONE"
