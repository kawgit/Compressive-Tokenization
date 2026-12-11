#!/bin/bash
# Copy a vast.ai run's files here (artifacts/NAME/): its logs, plots, records and QA pictures; with --all also its
# networks (latest.pt, rounds/, bank/: the run's downstream artifacts, before the machine is given back):
#   vast/fetch.sh HOST PORT NAME [--all]
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: vast/fetch.sh HOST PORT NAME [--all]"; exit 1; }
HOST=$1 PORT=$2 NAME=$3
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "$HOST")
cd "$(dirname "$0")/.." || exit 1
mkdir -p "artifacts/$NAME"
if [ "${4:-}" = "--all" ]; then
  EXCL=""
else
  EXCL="--exclude=latest.pt --exclude=rounds --exclude=bank"
fi
"${SSH[@]}" "cd /workspace/Decoupled-VAE/artifacts/$NAME && tar $EXCL -czf - ." | tar -xzf - -C "artifacts/$NAME"
echo "artifacts/$NAME: $(ls "artifacts/$NAME" | tr '\n' ' ')"
tail -3 "artifacts/$NAME/run.log" 2>/dev/null | cut -c1-200 || true
