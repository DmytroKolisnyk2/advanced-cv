#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
REMOTE=/workspace/a2

read -r IP PORT < <(python3 -c "import json; d = json.load(open('$HERE/.pod.json'))['ssh']; print(d['ip'], d['port'])")
SSH_OPTS=(-p "$PORT" -i "$HOME/.ssh/runpod_a_nlp" -o StrictHostKeyChecking=accept-new
          -o UserKnownHostsFile="$HERE/.known_hosts" -o ServerAliveInterval=30 -o ConnectTimeout=20)
ENV="export PATH=\$HOME/.local/bin:\$PATH HF_HOME=/root/hf UV_PROJECT_ENVIRONMENT=/root/venv UV_CACHE_DIR=/root/uvcache PYTHONUNBUFFERED=1; set -a; [ -f .env ] && . ./.env; set +a"

case "$1" in
  push)
    rsync -az --no-owner --no-group --info=stats1 -e "ssh ${SSH_OPTS[*]}" \
      --exclude .venv --exclude data --exclude cache --exclude cache_debug --exclude runs --exclude __pycache__ \
      --exclude 'remote/.pod.json' --exclude 'remote/.known_hosts' --exclude '.git' --exclude .env \
      "$ROOT/" "root@$IP:$REMOTE/"
    grep -E '^(KAGGLE_[A-Z_]+|HF_TOKEN)=.+' "$ROOT/.env" | ssh "${SSH_OPTS[@]}" "root@$IP" "cat > $REMOTE/.env"
    ;;
  pull)
    rsync -az --no-owner --no-group --info=stats1 -e "ssh ${SSH_OPTS[*]}" "root@$IP:$REMOTE/results/" "$ROOT/results/"
    rsync -az -e "ssh ${SSH_OPTS[*]}" "root@$IP:$REMOTE/runs/" "$ROOT/runs/" || true
    ;;
  pullcache)
    shift
    rsync -az -e "ssh ${SSH_OPTS[*]}" "root@$IP:$REMOTE/cache/$1" "$ROOT/cache/"
    ;;
  run)
    shift
    ssh "${SSH_OPTS[@]}" "root@$IP" "cd $REMOTE && $ENV && $*"
    ;;
  bg)
    name=$2
    shift 2
    ssh "${SSH_OPTS[@]}" "root@$IP" "cd $REMOTE && $ENV && mkdir -p runs && setsid nohup bash -c '$*' > runs/$name.log 2>&1 < /dev/null & echo started $name"
    ;;
  log)
    ssh "${SSH_OPTS[@]}" "root@$IP" "tail -n ${3:-20} $REMOTE/runs/$2.log"
    ;;
  *)
    echo "unknown command $1"
    exit 1
    ;;
esac
