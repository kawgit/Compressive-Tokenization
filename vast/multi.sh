#!/bin/bash
# Start several train_joint_rounds.py jobs on a rented vast.ai machine, one a GPU, each detached with its files in
# artifacts/NAME/ there (stdout.log from its first second). From the repo:
#   vast/multi.sh HOST PORT JOBFILE
# JOBFILE: one job a line, "GPU NAME ARGS...". The common arguments go in each line. THREADS (default 16): CPU
# threads a job (several jobs each on all cores: load 425 on 256 cores, 2.7 s steps with idle GPUs, 12-09 1087e).
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: vast/multi.sh HOST PORT JOBFILE"; exit 1; }
HOST=$1 PORT=$2 JOBS=$3 T=${THREADS:-16}
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "$HOST")
DIR=/workspace/Decoupled-VAE
while read -r G NAME ARGS; do
  [ -z "${G:-}" ] && continue
  "${SSH[@]}" "cd $DIR && mkdir -p artifacts/$NAME && echo 'CUDA_VISIBLE_DEVICES=$G python train_joint_rounds.py $ARGS' > artifacts/$NAME/command.sh
    OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T CUDA_VISIBLE_DEVICES=$G DVAE_JOB=$NAME setsid nohup python train_joint_rounds.py $ARGS > artifacts/$NAME/stdout.log 2>&1 < /dev/null &
    sleep 1; echo started $NAME on GPU $G" < /dev/null
done < "$JOBS"
