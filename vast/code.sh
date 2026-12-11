#!/bin/bash
# Open the repo on a vast.ai machine in VS Code (Remote-SSH), its terminals without vast's auto-tmux:
#   vast/code.sh [HOST PORT]     (no arguments: the running instance, from `vastai show instances`)
# Points a "Host vast" entry in ~/.ssh/config (a marked block this script rewrites each time) at the machine, so
# `ssh vast` and VS Code's Remote Explorer entry "vast" reach it too; turns off vast's tmux on login there.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
if [ $# -ge 2 ]; then
  HOST=${1#*@} PORT=$2
else
  read -r HOST PORT < <(vastai show instances --raw | python3 -c '
import json, sys
run = [d for d in json.load(sys.stdin) if d.get("actual_status") == "running"]
if not run:
    sys.exit("no running vast instance")
d = run[0]
print(d["public_ipaddr"], d["ports"]["22/tcp"][0]["HostPort"])')
fi
CFG=~/.ssh/config
BEGIN="# >>> vast/code.sh (rewritten by it)" END="# <<< vast/code.sh"
touch "$CFG"
awk -v b="$BEGIN" -v e="$END" '$0 == b {skip = 1} !skip {print} $0 == e {skip = 0}' "$CFG" > "$CFG.tmp"
printf '%s\nHost vast\n  HostName %s\n  Port %s\n  User root\n  StrictHostKeyChecking accept-new\n%s\n\n' \
  "$BEGIN" "$HOST" "$PORT" "$END" | cat - "$CFG.tmp" > "$CFG"
rm "$CFG.tmp"
ssh vast 'touch ~/.no_auto_tmux' 2>&1 | grep -v "Welcome\|Have fun" || true
echo "vast -> root@$HOST:$PORT; opening /workspace/Decoupled-VAE"
code --remote ssh-remote+vast /workspace/Decoupled-VAE
