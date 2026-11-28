#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$(git -C "$here" rev-parse --show-toplevel)"
branch=${1:-a3-results}
git fetch -q origin "$branch"
git archive FETCH_HEAD results 2>/dev/null | tar x -C "$here" 2>/dev/null || true
echo "done:   $(git ls-tree --name-only FETCH_HEAD done/ 2>/dev/null | sed 's#done/##' | tr '\n' ' ')"
echo "failed: $(git ls-tree --name-only FETCH_HEAD failed/ 2>/dev/null | sed 's#failed/##' | tr '\n' ' ')"
for file in $(git ls-tree --name-only FETCH_HEAD | grep '^status-' || true); do
  echo "--- $file"
  git show "FETCH_HEAD:$file" | head -n 14
done
