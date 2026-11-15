#!/usr/bin/env bash
set -uo pipefail
cd /workspace/a2
export PATH=$HOME/.local/bin:$PATH HF_HOME=/root/hf UV_PROJECT_ENVIRONMENT=/root/venv UV_CACHE_DIR=/root/uvcache PYTHONUNBUFFERED=1
mkdir -p runs results/encoders
uv run python scripts/extract.py --batch 64
for d in cache/*/; do [ -f "$d/meta.json" ] && cp "$d/meta.json" "results/encoders/$(basename "$d").json"; done
{
  for seed in 0 1 2; do echo "dinov2r_s14 $seed results/runs random,unc_ent,maxherding,uherding_ent none=0 main"; done
  for enc in dinov2_s14 dinov3_s16; do for seed in 0 1 2; do
    echo "$enc $seed results/runs_ablation/uncertainty unc_entmean,unc_margin,uherding_margin none=0 skip"
    echo "$enc $seed results/runs_ablation/sigma_nn uherding_ent al.uherding_sigma=nn_median skip"
    echo "$enc $seed results/runs_ablation/coldstart unc_ent,uherding_ent al.cold_start=random skip"
  done; done
} | xargs -P "${PARALLEL:-6}" -L 1 bash -c '
  full=""; [ "$5" = skip ] && full="--skip-full"
  set_arg=""; [ "$4" != none=0 ] && set_arg="--set $4"
  uv run python scripts/run_al.py $full --encoders $0 --seeds $1 --out $2 --methods ${3//,/ } $set_arg > runs/extra_$(basename $2)_$0_s$1.log 2>&1
  echo "finished $2 $0 s$1 exit $?"'
uv run python scripts/viz_uncertainty.py --encoder dinov2r_s14 > runs/viz_reg.log 2>&1
echo "EXTRA DONE"
