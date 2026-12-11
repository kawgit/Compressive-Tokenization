#!/bin/bash
# Start a train_joint_rounds.py run on a vast.ai machine set up by vast/setup.sh, detached (it survives the SSH
# session), its files in artifacts/NAME/ there (stdout.log from its first second, like SCC's holders):
#   vast/run.sh HOST PORT NAME [ARGS...]
# ARGS are train_joint_rounds.py's; with none, the 1079l recipe (seed 1, depth by depth; the user's 12-08
# changes: 32 Euler steps everywhere, decoder and encoder, a baseline before shortcuts; the defaults' cell store,
# 400-step decoder epochs, patience 5 decoder / 3 encoder epochs) to depth 10 with --fleet on every GPU of the machine. Then: vast/fetch.sh HOST PORT NAME to copy its log and plots here, and
#   ssh -p PORT HOST tail -f /workspace/Decoupled-VAE/artifacts/NAME/run.log    to watch it.
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: vast/run.sh HOST PORT NAME [ARGS...]"; exit 1; }
HOST=$1 PORT=$2 NAME=$3
shift 3
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "$HOST")
DIR=/workspace/Decoupled-VAE
if [ $# -eq 0 ]; then
  G=$("${SSH[@]}" "python -c 'import torch; print(torch.cuda.device_count())'")
  set -- --decoder cellflow --direct --enc-ema 0.999 --enc-t-sample logitnormal --enc-pairs --enc-steps 32 \
    --dec-ema 0.999 --dec-t-sample logitnormal --steps 32 --epoch-steps 100 --cell-enc rope --seed 1 \
    --sigma=-2.037,-0.0182 --tree= --signal-share 0 --stop-after 9 --fleet "$G"
fi
ARGS=$(printf ' %q' "$@")
# (the run detached in its own session, all its files redirected: SSH returns at once)
"${SSH[@]}" "cd $DIR && mkdir -p artifacts/$NAME && echo 'python train_joint_rounds.py$ARGS' > artifacts/$NAME/command.sh || exit 1
  DVAE_JOB=$NAME setsid nohup python train_joint_rounds.py$ARGS > artifacts/$NAME/stdout.log 2>&1 < /dev/null &
  sleep 1; echo started $NAME: \$(pgrep -f 'train_joint_rounds.py' | head -1)"
