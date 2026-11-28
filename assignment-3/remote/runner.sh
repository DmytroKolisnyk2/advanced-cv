#!/usr/bin/env bash
set -uo pipefail
WORK=${RUNNER_WORK:-/workspace}
[ -f "$WORK/runner.env" ] && . "$WORK/runner.env"
REPO_DIR=$WORK/advanced-cv
A=$REPO_DIR/assignment-3
RES=$WORK/results-branch
QUEUE=${RUNNER_QUEUE:-queue.txt}
RESULTS_URL=${RUNNER_RESULTS_URL:-git@github.com:$RUNNER_REPO.git}
ME=${CONTAINER_ID:-$(hostname)}
IDLE_LIMIT=${RUNNER_IDLE_MINUTES:-25}
export PATH=$HOME/.local/bin:$PATH HF_HOME=$WORK/hf UV_PROJECT_ENVIRONMENT=$WORK/venv UV_CACHE_DIR=$WORK/uvcache PYTHONUNBUFFERED=1

say() { echo "$(date -u +%m-%dT%H:%M:%S) $*"; }
fingerprint() { cat "$A"/remote/*.sh "$A"/remote/*.txt "$A"/scripts/*.py "$A"/src/ownvlm/*.py "$A"/config.yaml "$A"/configs/*.yaml 2>/dev/null | md5sum | cut -c1-8; }

publish() {
  (
    flock 9
    mkdir -p "$RES/results" "$RES/logs"
    [ -d "$A/results" ] && rsync -a "$A/results/" "$RES/results/"
    tail -n 400 "$WORK/runner.log" > "$RES/logs/runner-$ME.log" 2>/dev/null
    while read -r run; do
      src=$A/checkpoints/$run
      if [ -n "$run" ] && [ -f "$src/final.pt" ] && [ ! -f "$RES/ckpt/$run/final.pt" ] && [ "$(stat -c %s "$src/final.pt")" -lt 99000000 ]; then
        mkdir -p "$RES/ckpt/$run" && cp "$src/final.pt" "$src/config.yaml" "$RES/ckpt/$run/"
      fi
    done < "$A/remote/keep.txt"
    cd "$RES" && git add -A && git commit -q -m "$1"
    for attempt in 1 2 3; do
      if git pull -q --rebase origin "$RUNNER_RESULTS_BRANCH"; then
        git push -q origin "$RUNNER_RESULTS_BRANCH" && break
      else
        git rebase --abort 2>/dev/null
      fi
      sleep $(( attempt * 5 ))
    done
  ) 9> "$WORK/publish.lock"
}

heartbeat() {
  while true; do
    sleep 240
    {
      date -u
      echo "job: $(cat "$WORK/current" 2>/dev/null)"
      nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
      df -h "$WORK" | tail -1
      tail -n 15 "$RES/logs/$(cat "$WORK/current" 2>/dev/null).log" 2>/dev/null
    } > "$RES/status-$ME.txt" 2>&1
    publish "status" > /dev/null 2>&1
  done
}

stop_self() {
  say "idle for $IDLE_LIMIT minutes, stopping the instance"
  publish "idle stop"
  curl -s -X PUT "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" -H "Authorization: Bearer $CONTAINER_API_KEY" \
    -H "Content-Type: application/json" -d '{"state": "stopped"}'
}

say "runner starting on $(hostname), branch $RUNNER_BRANCH"
command -v rsync >/dev/null || (apt-get update -q && apt-get install -y -q rsync git curl)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
if [ ! -d "$RES/.git" ]; then
  if ! git clone -q --single-branch -b "$RUNNER_RESULTS_BRANCH" "$RESULTS_URL" "$RES" 2>/dev/null; then
    mkdir -p "$RES" && cd "$RES" && git init -q -b "$RUNNER_RESULTS_BRANCH" && git remote add origin "$RESULTS_URL"
    git commit -q --allow-empty -m "Results of the remote runs" && git push -q -u origin "$RUNNER_RESULTS_BRANCH" || say "!!! cannot push to $RUNNER_RESULTS_BRANCH"
  fi
fi
mkdir -p "$A/checkpoints" "$A/results"
[ -d "$RES/results" ] && rsync -a --ignore-existing "$RES/results/" "$A/results/"
[ -d "$RES/ckpt" ] && rsync -a --ignore-existing "$RES/ckpt/" "$A/checkpoints/"
heartbeat &
HEARTBEAT=$!
SELF=$(md5sum "$A/remote/runner.sh" | cut -c1-8)

synced=""
idle_since=$(date +%s)
while true; do
  git -C "$REPO_DIR" fetch -q origin "$RUNNER_BRANCH" 2>/dev/null && git -C "$REPO_DIR" checkout -q -f --detach FETCH_HEAD
  if [ "$(md5sum "$A/remote/runner.sh" | cut -c1-8)" != "$SELF" ]; then
    say "runner.sh changed, restarting"
    kill "$HEARTBEAT" 2>/dev/null
    exec bash "$A/remote/runner.sh"
  fi
  head=$(fingerprint)
  if [ "$head" != "$synced" ]; then
    say "code version $head"
    (cd "$A" && { [ -f uv.lock ] || uv lock -q; } && uv sync --frozen 2>&1 | tail -n 2) && synced=$head
    pgrep -f remote/mailbox.py > /dev/null || (cd "$A" && nohup uv run python remote/mailbox.py "$REPO_DIR" >> "$WORK/mailbox.log" 2>&1 &)
  fi
  (cd "$RES" && git pull -q --rebase origin "$RUNNER_RESULTS_BRANCH") 2>/dev/null
  [ -d "$RES/ckpt" ] && rsync -a --ignore-existing "$RES/ckpt/" "$A/checkpoints/"
  [ -d "$RES/results" ] && rsync -a --ignore-existing "$RES/results/" "$A/results/"
  ran=0
  while IFS='|' read -r name command <&3; do
    name=$(echo "$name" | tr -d '[:space:]')
    case "$name" in ""|\#*) continue ;; esac
    [ -f "$RES/done/$name" ] && continue
    [ "$(cat "$RES/failed/$name" 2>/dev/null)" = "$head" ] && continue
    case "$command" in
      *"needs="*)
        needed=$(echo "$command" | sed -E 's/^ *needs=([^ |]+) *\|.*/\1/')
        command=${command#*|}
        [ -e "$A/$needed" ] || continue ;;
    esac
    say "start $name"
    echo "$name" > "$WORK/current"
    mkdir -p "$RES/logs" "$RES/done" "$RES/failed"
    (cd "$A" && bash -c "$command") > "$RES/logs/$name.log" 2>&1 < /dev/null
    code=$?
    if [ $code = 0 ]; then date -u > "$RES/done/$name"; rm -f "$RES/failed/$name"; else echo "$head" > "$RES/failed/$name"; fi
    say "finished $name exit $code"
    echo "" > "$WORK/current"
    publish "$name: exit $code"
    ran=1
    idle_since=$(date +%s)
    break
  done 3< "$A/remote/$QUEUE"
  if [ $ran = 0 ]; then
    if [ $(( $(date +%s) - idle_since )) -gt $(( IDLE_LIMIT * 60 )) ]; then
      stop_self
      sleep 600
    fi
    sleep 30
  fi
done
