#!/usr/bin/env bash
set -euo pipefail
config=$1
name=$2
shift 2
uv run python scripts/train.py --config "$config" --set name="$name" "$@"
uv run python scripts/evaluate.py --run "$name" --suite flickr --split val --parts loss captions kl --beams ${BEAMS:-1}
