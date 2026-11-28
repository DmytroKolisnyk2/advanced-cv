#!/bin/bash
mkdir -p /root/.ssh /workspace
echo "$RUNNER_KEY" | base64 -d > /root/.ssh/id_ed25519
chmod 600 /root/.ssh/id_ed25519
printf 'Host github.com\n  Hostname ssh.github.com\n  Port 443\n  User git\n  StrictHostKeyChecking accept-new\n' > /root/.ssh/config
export -p | grep -E '^declare -x (RUNNER_|GIT_|CONTAINER_)' > /workspace/runner.env
command -v rsync >/dev/null || (apt-get update -q && apt-get install -y -q git curl ca-certificates rsync)
cd /workspace
if [ ! -d advanced-cv/.git ] && ! git clone -q -b "$RUNNER_BRANCH" "https://github.com/$RUNNER_REPO.git" advanced-cv; then
  mkdir -p advanced-cv && cd advanced-cv && git init -q && git remote add origin "https://github.com/$RUNNER_REPO.git"
  for i in $(seq 0 $((BOOT_PARTS - 1))); do part="BOOT_$i"; printf '%s' "${!part}"; done | base64 -d | tar xz
  cd /workspace
fi
pkill -f remote/runner.sh || true
nohup bash advanced-cv/assignment-3/remote/runner.sh >> /workspace/runner.log 2>&1 &
