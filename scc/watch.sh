#!/bin/bash
# Watch experiments on SCC (by name, as scc/gpus.sh shows them) until every one's run.log has a line matching
# PATTERN, and stop at the first sign of trouble instead of waiting out the budget. Trouble is:
# - still waiting for a holder START minutes after it was queued;
# - no run.log LOG minutes after its holder started it, or a run.log that says it runs on the CPU;
# - a run.log that has not grown for STALE minutes;
# - a running job whose run.full.log has no progress line (the gpu lines don't count) for PROGRESS seconds: every
#   job must say what it is doing, how it goes and its ETA at least once a minute (the user, 12-02);
# - a traceback in its stderr, or an exit file (it ended) before PATTERN;
# - BUDGET minutes gone.
# Prints one status line per experiment each check, and the reason it stopped; exits 0 once all match, else 1.
#   scc/watch.sh [-u PATTERN] [-s START] [-l LOG] [-q STALE] [-b BUDGET] [-i SECONDS] NAME...
PATTERN="round 0 done" START=30 LOG=8 STALE=20 BUDGET=240 INTERVAL=60 PROGRESS=90
while getopts "u:s:l:q:b:i:p:" o; do
  case $o in
    u) PATTERN=$OPTARG ;; s) START=$OPTARG ;; l) LOG=$OPTARG ;; q) STALE=$OPTARG ;; b) BUDGET=$OPTARG ;;
    i) INTERVAL=$OPTARG ;; p) PROGRESS=$OPTARG ;; *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] || { echo "usage: scc/watch.sh [-u PATTERN] [-s START] [-l LOG] [-q STALE] [-b BUDGET] [-p PROGRESS] NAME..."; exit 2; }
began=$(date +%s)
while true; do
  # per experiment: name|state|minutes in that state|run.log's age in minutes (or -)|device|exit|traceback|matched|
  # seconds since run.full.log's last progress line (or -)
  status=$(ssh scc1.bu.edu bash -s -- "$(printf '%q ' "$PATTERN" "$@")" <<'EOF'
pattern=$1; shift
cd /projectnb/cs599bg/kawgit56 || exit 1
now=$(date +%s)
age() { echo $(( (now - $(stat -c %Y "$1")) / 60 )); }
for name; do
  a=Decoupled-VAE/artifacts/$name
  queued=$(ls queue/pending/"$name" queue/pools/*/"$name" 2>/dev/null | head -1)
  if [ -n "$queued" ]; then echo "$name|waiting|$(age "$queued")|-|-|-|-|-"; continue; fi
  [ -f "$a/command.sh" ] || { echo "$name|missing|0|-|-|-|-|-"; continue; }
  log=- device=- code=- tb=- matched=-
  [ -f "$a/run.log" ] && log=$(age "$a/run.log") && device=$(grep -o "'device': device(type='[a-z]*'" "$a/run.log" | head -1 | grep -o "'[a-z]*'$" | tr -d "'")
  [ -f "$a/exit" ] && code=$(cat "$a/exit")
  grep -q Traceback "$a/stderr.log" 2>/dev/null && tb=yes
  grep -q -- "$pattern" "$a/run.log" 2>/dev/null && matched=yes
  quiet=-
  if [ -f "$a/run.full.log" ]; then
    last=$(grep -v "^.\{8\}   gpu: " "$a/run.full.log" | tail -1 | cut -c1-8)
    if [ -n "$last" ]; then
      quiet=$(( now - $(date -d "today $last" +%s) ))
      [ "$quiet" -lt 0 ] && quiet=$(( quiet + 86400 ))
    fi
  fi
  echo "$name|started|$(age "$a/command.sh")|$log|${device:--}|$code|$tb|$matched|$quiet"
done
EOF
)
  echo "$(date +%H:%M:%S)"
  problems="" done=0
  while IFS="|" read -r name state mins log device code tb matched quiet; do
    [ -n "$name" ] || continue
    echo "  $name: $state ${mins}m, run.log ${log}m old, last progress ${quiet:--}s ago, device $device, exit $code, traceback $tb, matched $matched"
    [ "$matched" = yes ] && { done=$((done + 1)); continue; }
    if [ "$state" = missing ]; then problems+="$name is neither queued nor started; "
    elif [ "$state" = waiting ]; then
      [ "$mins" -ge "$START" ] && problems+="$name has waited ${mins}m for a holder; "
    else
      [ "$log" = - ] && [ "$mins" -ge "$LOG" ] && problems+="$name has no run.log ${mins}m after it started; "
      [ "$device" = cpu ] && problems+="$name runs on the CPU; "
      [ "$log" != - ] && [ "$log" -ge "$STALE" ] && problems+="$name's run.log has not grown for ${log}m; "
      [ "$tb" = yes ] && problems+="$name has a traceback in stderr.log; "
      [ "$code" = - ] && [ -n "$quiet" ] && [ "$quiet" != - ] && [ "$quiet" -ge "$PROGRESS" ] && \
        problems+="$name has logged no progress for ${quiet}s; "
      [ "$code" != - ] && problems+="$name ended (exit $code) before matching '$PATTERN'; "
    fi
  done <<< "$status"
  [ -z "$status" ] && problems="could not reach SCC; "
  [ -n "$problems" ] && { echo "STOP: $problems"; exit 1; }
  [ "$done" -eq $# ] && { echo "DONE: every run.log matched '$PATTERN'"; exit 0; }
  (( $(date +%s) - began >= BUDGET * 60 )) && { echo "STOP: the ${BUDGET}-minute budget is gone"; exit 1; }
  sleep "$INTERVAL"
done
