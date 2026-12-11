#!/bin/bash
# Run a short experiment on the quick-test GPU and stream its run.log until it exits (or MINUTES pass).
#   scc/quick.sh NAME MINUTES 'python args...'   e.g. scc/quick.sh q-ess-adapt 8 'eval_codec.py --codecs ess --n 4'
# Syncs the repo first; the job goes to the "guide" pool (the L40S holders) as NAME, under $PY.
set -e
NAME=$1 MINUTES=$2 ARGS=$3
[ -n "$ARGS" ] || { echo "usage: scc/quick.sh NAME MINUTES 'script.py args'"; exit 2; }
cd "$(dirname "$0")/.."
scc/sync.sh
ssh scc1.bu.edu "echo '\$PY $ARGS' > /projectnb/cs599bg/kawgit56/queue/pools/guide/$NAME"
end=$(( $(date +%s) + 60 * MINUTES ))
seen=0
while [ "$(date +%s)" -lt $end ]; do
  out=$(ssh -o ConnectTimeout=20 scc1.bu.edu "cd /projectnb/cs599bg/kawgit56/Decoupled-VAE/artifacts/$NAME 2>/dev/null || { echo WAITING; exit 0; }
    tail -n +$((seen + 1)) run.log 2>/dev/null; grep -hE 'Error|Traceback' stderr.log 2>/dev/null | tail -3 | sed 's/^/ERR /';
    [ -f exit ] && echo EXIT \$(cat exit); true") || true
  if [ "$out" != WAITING ]; then
    body=$(echo "$out" | grep -vE '^(EXIT|ERR) ' || true)
    [ -n "$body" ] && echo "$body" | cut -c1-400 && seen=$((seen + $(echo "$body" | wc -l)))
    echo "$out" | grep -E '^ERR ' || true
    echo "$out" | grep -qE '^EXIT ' && { echo "$out" | grep -E '^EXIT '; exit 0; }
  fi
  sleep 10
done
echo "quick.sh: $MINUTES minutes passed; $NAME still running (artifacts/$NAME)"
