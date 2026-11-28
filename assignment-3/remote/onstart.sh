#!/bin/bash
mkdir -p /root/.ssh /workspace
echo "$RUNNER_KEY" | base64 -d > /root/.ssh/id_ed25519
chmod 600 /root/.ssh/id_ed25519
printf 'Host github.com\n  Hostname ssh.github.com\n  Port 443\n  User git\n  StrictHostKeyChecking accept-new\n' > /root/.ssh/config
env | grep -E '^(RUNNER_|GIT_|CONTAINER_)' | sed 's/^/export /' > /workspace/runner.env
command -v git >/dev/null || (apt-get update -q && apt-get install -y -q git curl ca-certificates rsync)
cd /workspace
[ -d advanced-cv/.git ] || git clone -q -b "$RUNNER_BRANCH" "https://github.com/$RUNNER_REPO.git" advanced-cv
pkill -f remote/runner.sh || true
nohup bash advanced-cv/assignment-3/remote/runner.sh >> /workspace/runner.log 2>&1 &
