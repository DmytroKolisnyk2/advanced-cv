#!/usr/bin/env bash
set -euo pipefail
config=$1
name=$2
parts=$3
shift 3
uv run python scripts/train.py --config "$config" --set name="$name" "$@"
uv run python scripts/evaluate.py --run "$name" --suite ground --split val --parts $parts
