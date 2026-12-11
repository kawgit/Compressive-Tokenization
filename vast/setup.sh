#!/bin/bash
# Set up a rented vast.ai machine for train_joint_rounds.py (one GPU, or --fleet on several). From the repo:
#   vast/setup.sh HOST PORT     (HOST: root@ADDRESS, PORT: the instance's SSH port, both from vast's "Connect")
# Copies the repo's files (tracked or new, not ignored; uncommitted edits included) to /workspace/Decoupled-VAE,
# CIFAR-10 (data/cifar-10-batches-py) and the gentree baseline the runs compare to (1055f's records.json and tree/,
# fetched from SCC into artifacts/ here once), installs matplotlib and nvidia-ml-py, and checks every GPU runs a
# bf16 matmul (a Blackwell card, RTX 50xx, needs a PyTorch built for CUDA 12.8 or later: pick such an image).
# The 1041b baseline (8.3 GB) is not copied: runs there take --tree= (no 1041b comparison).
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: vast/setup.sh HOST PORT"; exit 1; }
HOST=$1 PORT=$2
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "$HOST")
DIR=/workspace/Decoupled-VAE
G=artifacts/1055f-gentree-n2048
cd "$(dirname "$0")/.." || exit 1

echo "code -> $HOST:$DIR"
git ls-files -z --cached --others --exclude-standard | COPYFILE_DISABLE=1 tar --no-xattrs --null -czf - -T - |
  "${SSH[@]}" "mkdir -p $DIR && tar --no-same-owner -xzf - -C $DIR"

echo "CIFAR-10 -> $HOST"
COPYFILE_DISABLE=1 tar --no-xattrs -czf - data/cifar-10-batches-py | "${SSH[@]}" "tar --no-same-owner -xzf - -C $DIR"

if [ ! -f "$G/records.json" ] || [ ! -d "$G/tree" ]; then
  echo "gentree baseline: fetching $G (records.json, tree/; about 300 MB) from SCC"
  mkdir -p "$G"
  ssh scc1.bu.edu "cd /projectnb/cs599bg/kawgit56/Decoupled-VAE/$G && tar -czf - records.json tree" | tar -xzf - -C "$G"
fi
echo "gentree baseline -> $HOST"
COPYFILE_DISABLE=1 tar --no-xattrs -czf - "$G/records.json" "$G/tree" | "${SSH[@]}" "tar --no-same-owner -xzf - -C $DIR"

echo "packages (gcc for torch.compile), GPU check on $HOST"
"${SSH[@]}" "touch ~/.no_auto_tmux; (which gcc >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc) >/dev/null 2>&1); cd $DIR && pip install -q --timeout 60 --retries 8 matplotlib nvidia-ml-py && python - <<'EOF'
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda)
for i in range(torch.cuda.device_count()):
    a = torch.randn(1024, 1024, device=f'cuda:{i}', dtype=torch.bfloat16)
    (a @ a).sum().item()
    free, total = torch.cuda.mem_get_info(i)
    print(f'GPU {i}: {torch.cuda.get_device_name(i)}, {total / 2**30:.0f} GB, bf16 matmul ok')
EOF"
echo "ready: vast/run.sh $HOST $PORT NAME [ARGS...]"
