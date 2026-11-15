#!/usr/bin/env bash
set -euo pipefail
cd /workspace/a2
export PATH=$HOME/.local/bin:$PATH HF_HOME=/root/hf UV_PROJECT_ENVIRONMENT=/root/venv UV_CACHE_DIR=/root/uvcache
set -a; [ -f .env ] && . ./.env; set +a

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv run python -c "import torch, timm; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), timm.__version__)"

if [ ! -d data/raw/VOC2012_train_val ]; then
  mkdir -p data/raw
  uv run kaggle datasets download gopalbhattrai/pascal-voc-2012-dataset -p data/raw
  (cd data/raw && unzip -q -o ./*.zip && rm -f ./*.zip && rm -rf VOC2012_test)
fi
du -sh data/raw
wc -l data/raw/VOC2012_train_val/VOC2012_train_val/ImageSets/Segmentation/*.txt
