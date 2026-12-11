"""A generator-driven tree, built depth by depth (the user's spec, 12-10).

Depth d's cells are the cells after d splits; the root is depth 0. Each depth d has two networks:
  decoder p(x | depth-d cell): a correction network (dvae/cellflow.py's Corrector) on the frozen base flow (--base,
    1085a); draws by --steps Euler steps from noise, projected into the cell;
  encoder: a one-step decoder, x = z + f(z | cell) (a GridTrunk reading the cell plus a CentroidFlow head, V = 1,
    1087q's student's architecture), distilled from the depth's decoder. A cell's split is k-means on --S of its
    draws, projected into the cell (the user, 12-10: with draws this cheap, k-means on them is the encoder).

For each depth d = 0, 1, ..., --depths - 1:
  1. decoder: flow matching on the training images in their depth-d cells, from depth d - 1's decoder (fresh
     optimizer and warmup), early-stopped on the val images' FM loss; the best weight average is kept. Depth 0 takes
     no training: the Corrector starts at zero, so the depth-0 decoder is the base alone.
  2. encoder: distilled from the depth's decoder: pairs (noise z, the decoder's --steps Euler output from z,
     unprojected) in the cells of uniformly drawn training images, each batch used --enc-reuse times; from depth
     d - 1's encoder (depth 0: --enc-init, 1087q's student); early-stopped on fixed val pairs' error.
  3. encode: every depth-d cell holding a training, val or test image is split: k-means (--km-runs runs, the best
     kept; --lloyd steps; the log objective, eps --km-eps) on --S projected encoder draws, the noise and the k-means
     starts seeded by the cell, so a cell always gets the same split. Each image goes to its nearest centroid, its
     new cell bounded by the bisectors (Voronoi walls) on its path.

Scores (GLOSSARY.md), all on one val set, the first --val-n (1000) val images, so they compare directly:
  - decoder: PSNR [km(dec)/cen | val1000] @3(d+1): k-means as in step 3 on --S decoder draws (32-step, slow), at
    the phase's start (the warm start) and end;
  - encoder: PSNR [enc/cen | val1000] @3(d+1): the same with encoder draws (from the same noise as the decoder's),
    at the phase's start, every --enc-psnr-every epochs and at the end; at the end it is the tree's score;
  - the tree on the training images (overfitting) and on test100 (against gentree 1055f).

Every step uses all --gpus GPUs: data-parallel training (each GPU its own batches and teacher pairs), the splits
and scores sharded by cell.

Kept (artifacts/<job>/): run.log (+ run.full.log), run.png (redrawn each epoch), records.json, qa/dNNN.png (each
depth: val images, decoder and encoder draws in their cell, the reconstruction), dec/dNNN.pt and enc/dNNN.pt (each
depth's networks: decoding needs them), tree/cells_dNNN.pt (the depth's cells: parent, child, seed; each image's
cell) and tree/cent_dNNN.f16 (the depth's splits' centroids [cells, V, D], float16, raw). A run started again with
the same --out picks up where these files end.

Run from the repo: python train_depths.py --gpus 7
"""

import argparse
import contextlib
import copy
import datetime
import faulthandler
import json
import math
import os
import signal
import subprocess
import threading
import time
from typing import Any, TypeVar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch import Tensor  # noqa: E402
from torch.multiprocessing.spawn import spawn  # noqa: E402

from build_gentree import MASK, ages, bisectors, child_seed  # noqa: E402
from dvae.artifacts import artifact  # noqa: E402
from dvae.cellenc import CentroidFlow, GridTrunk, flow_sample  # noqa: E402
from dvae.cellflow import Corrector, parameters_m  # noqa: E402
from dvae.data import load_images  # noqa: E402
from dvae.deltatree import pixels  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.unet import UNet  # noqa: E402
from train_joint import project_sets  # noqa: E402

# Okabe-Ito (the user is red-green color blind): blue, orange, black, sky blue, purple, gray, yellow
OKABE = ["#0072B2", "#E69F00", "#000000", "#56B4E9", "#CC79A7", "#999999", "#F0E442"]
SALT = 0x5DEECE66D  # (a split's noise and k-means starts: the cell's seed xor this)


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", type=int, default=1, help="data-parallel GPUs (1: no process group; 0: the CPU)")
    p.add_argument("--depths", type=int, default=10, help="splits to make (the tree's last cells: depth --depths)")
    p.add_argument("--V", type=int, default=8, help="a split's centroids")
    p.add_argument("--base", default="artifacts/1085a-base-fm-train45k/state.pt", help="the frozen base flow")
    p.add_argument("--ch", type=int, default=96, help="the base U-Net's width")
    p.add_argument("--width", type=int, default=128, help="the Corrector's width")
    p.add_argument("--blocks", type=int, default=2, help="the Corrector's attention blocks")
    p.add_argument("--enc-init", default="artifacts/1087q-r5-distill-gridtrunk-b/student.pt",
                   help="the depth-0 encoder's start (a student.pt); '' for random weights (--enc-* sizes)")
    p.add_argument("--enc-chans", default="128,256,256", help="(random weights) trunk and head channels at 32, 16, 8")
    p.add_argument("--enc-blocks", type=int, default=5, help="(random weights) head attention blocks")
    p.add_argument("--trunk-blocks", type=int, default=2, help="(random weights) trunk blocks at 8 x 8")
    p.add_argument("--steps", type=int, default=32, help="the decoder's Euler steps (teacher and decoder draws)")
    p.add_argument("--S", type=int, default=2048, help="draws a split")
    p.add_argument("--km-runs", type=int, default=16, help="k-means runs a split (the best objective kept)")
    p.add_argument("--lloyd", type=int, default=30, help="Lloyd steps a k-means run")
    p.add_argument("--km-eps", type=float, default=3e-2, help="the log objective's eps (per-pixel mse units; 0: "
                   "plain k-means)")
    p.add_argument("--proj-iters", type=int, default=2000)
    p.add_argument("--dec-batch", type=int, default=128, help="decoder images a GPU a step")
    p.add_argument("--dec-lr", type=float, default=5.3e-4)
    p.add_argument("--enc-batch", type=int, default=256, help="encoder pairs a GPU a batch")
    p.add_argument("--enc-reuse", type=int, default=8, help="training steps per new teacher batch")
    p.add_argument("--teacher-steps", type=int, default=8,
                   help="Euler steps of the training pairs' teacher draws (the encoder's val pairs and every PSNR "
                        "keep --steps; round 5: k-means on 8-step draws = 32-step's, 16.859 vs 16.864)")
    p.add_argument("--enc-lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999, help="weight averages' decay a step")
    p.add_argument("--warmup", type=int, default=200, help="each phase's learning-rate warmup steps")
    p.add_argument("--epoch-steps", type=int, default=100)
    p.add_argument("--compile", type=int, default=1,
                   help="torch.compile the frozen base UNet (2.35x a draw step at batch 256 on a 5090, 12-10; needs a "
                        "C compiler on the box)")
    p.add_argument("--compile-enc", type=int, default=1, help="with --compile: the encoder's forward too")
    p.add_argument("--compile-dec", type=int, default=1, help="with --compile: the Corrector's forward too")
    p.add_argument("--ddp-overlap", type=int, default=1,
                   help="with --compile: the training nets compiled with static shapes and DDPOptimizer on, so the "
                        "gradient all-reduce overlaps the backward (the encoder's 28.5M fp32: 105 ms a step on the "
                        "vast box's sockets, ~55%% of its step time; off: one graph, the all-reduce after it)")
    p.add_argument("--plot-every", type=float, default=60, help="seconds between run.png redraws within a phase")
    p.add_argument("--patience", type=int, default=10, help="epochs without a lower val loss before a phase stops")
    p.add_argument("--max-epochs", type=int, default=300)
    p.add_argument("--enc-ps-patience", type=int, default=0,
                   help="the encoder also stops once its PSNR hasn't risen by --enc-ps-tol dB for this many epochs "
                        "(1088d depth 7: flat at -0.06 dB vs its decoder from epoch 25 to 63, its val error still "
                        "falling)")
    p.add_argument("--enc-ps-tol", type=float, default=0.01)
    p.add_argument("--enc-gap", type=float, default=-1,
                   help="if >= 0: --enc-min-drop stops the encoder only once its latest PSNR is within this many dB of "
                        "its decoder's (off: 1088d depth 7's redo with 0.02 never closed its -0.06 dB and ran 66 "
                        "epochs)")
    p.add_argument("--enc-min-drop", type=float, default=0.10,
                   help="the encoder also stops once its best val error fell by less than this fraction over the "
                        "last --patience epochs (0: off; 1088d depth 1: PSNR at its decoder's by epoch ~30 while the "
                        "val error still fell 3-6%% per 10 epochs)")
    p.add_argument("--val-n", type=int, default=1000, help="the val set: the first N val images")
    p.add_argument("--psnr-n", type=int, default=256,
                   help="every PSNR (decoder, encoder, tree) on the first N val images, the same each depth (the "
                        "decoder's PSNR at depth 5: 15 min for val1000's 984 cells; evals kept under 20%% of the run)")
    p.add_argument("--val-pairs", type=int, default=512, help="encoder val pairs (the first N val images' cells)")
    p.add_argument("--test-n", type=int, default=100)
    p.add_argument("--train-n", type=int, default=0, help="(smoke tests) the first N training images only")
    p.add_argument("--enc-psnr-every", type=int, default=5, help="encoder PSNR every N epochs")
    p.add_argument("--draw-chunk", type=int, default=1024, help="encoder draws a pass")
    p.add_argument("--dec-chunk", type=int, default=512, help="decoder draws a pass")
    p.add_argument("--tree-gpu-gb", type=float, default=6.0, help="the tree's centroids kept on each GPU up to this")
    p.add_argument("--compare", default="artifacts/1055f-gentree-n2048", help="gentree's run (its tree/ codes)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default=None)
    p.add_argument("--deep-test", type=int, default=0,
                   help="N > 0: no training; the test images alone go on to depth N with the latest encoder, frozen "
                        "(their cells only; out/deep/: records.json, run.png, cells_dNNN.pt as tree/'s with cid "
                        "test only, cent_dNNN.pt = dict(ids: the depth's cells split, cent [len(ids), V, D] float16); "
                        "out's tree/ and enc/ can be another run's, linked)")
    p.add_argument("--deep-qa", default="",
                   help="with --deep-test: depths (e.g. 0,10,...,100) for deep/qa_samples.png, the decoder's samples "
                        "in the test images' cells at each (depth d's own decoder, the latest past the trained ones)")
    p.add_argument("--deep-qa-n", type=int, default=6, help="--deep-qa's test images")
    p.add_argument("--deep-qa-k", type=int, default=2, help="--deep-qa's samples an image and depth")
    p.add_argument("--stop-after-enc", type=int, default=-1,
                   help="end the run once depth N's encoder is trained (encoder trials in a copy of a run's folder)")
    return p.parse_args()


class Student(nn.Module):
    """The encoder: one pass from noise z [B, 3, 32, 32] to a draw in the cell, z + f(t = 1, z | cell)."""

    def __init__(self, trunk: GridTrunk, head: CentroidFlow):
        super().__init__()
        self.trunk, self.head = trunk, head

    def forward(self, z: Tensor, nhat: Tensor, off: Tensor, age: Tensor, own: Tensor,
                gr: tuple[Tensor, Tensor, Tensor] | None = None) -> Tensor:
        """gr: the cells' trunk grids, if already made (else from nhat, off, own)."""
        B = len(z)
        if gr is None:
            gr = self.trunk(nhat, off, own)
        ones = torch.ones(B, device=z.device)
        f = self.head(ones, z[:, None], own.view(B, 3, 32, 32), 0 * ones, nhat, off, age, None, None,
                      cell_grid=gr)[:, 0].float()
        return z.float() + f


def kmeans_one(X: Tensor, U: Tensor, lloyd: int, eps: float) -> tuple[Tensor, Tensor]:
    """k-means on one point set X [S, D] (float32): R runs (k-means++ starts driven by U [R, V]), lloyd steps each;
    eps > 0: the log objective mean log(d^2 + eps D) by IRLS (each update the cluster's mean weighted 1 / (d^2 + eps
    D) at the current centroids). The best run's centroids [V, D] and its objective."""
    S, D = X.shape
    R, V = U.shape
    e = eps * D
    x2 = X.square().sum(-1)

    def d2_to(C: Tensor) -> Tensor:  # [R, S, m] from C [R, m, D]
        return (x2[None, :, None] - 2 * torch.einsum("sd,rmd->rsm", X, C) + C.square().sum(-1)[:, None, :]).clamp_min(0)

    C = X[(U[:, 0] * S).long().clamp(max=S - 1)][:, None]  # [R, 1, D]
    d2 = d2_to(C)[..., 0]
    for v in range(1, V):
        cdf = d2.cumsum(-1)
        j = torch.searchsorted(cdf, (U[:, v] * cdf[:, -1])[:, None].contiguous()).squeeze(-1).clamp(max=S - 1)
        C = torch.cat([C, X[j][:, None]], 1)
        d2 = torch.minimum(d2, d2_to(X[j][:, None])[..., 0])
    for _ in range(lloyd):
        d2a = d2_to(C)
        w = torch.nn.functional.one_hot(d2a.argmin(-1), V).float()  # [R, S, V]
        if eps > 0:
            w = w / (d2a.min(-1).values + e)[..., None]
        cnt = w.sum(1)
        C = torch.where(cnt[..., None] > 0, torch.einsum("rsv,sd->rvd", w, X) / cnt.clamp_min(1e-30)[..., None], C)
    dm = d2_to(C).min(-1).values
    obj = (torch.log(dm + e) if eps > 0 else dm).mean(-1)
    b = int(obj.argmin())
    return C[b], obj[b]


M_ = TypeVar("M_", bound=nn.Module)


def psnr(mse: Tensor) -> Tensor:
    """Each image's PSNR (dB) from its mse in [0, 1] pixel units."""
    return -10 * torch.log10(mse.clamp_min(1e-10))


def run(rank: int, args: argparse.Namespace, out: str) -> None:
    G = max(args.gpus, 1)
    cuda = args.gpus > 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # (kill -USR1 PID: every thread's stack to stderr)
    if G > 1:
        import resource  # (NCCL's sockets beside our files: past the default soft limit of 1024 open files, 1082z)
        lim_ = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (lim_[1], lim_[1]))
        for k_, v_ in dict(NCCL_P2P_DISABLE="1", NCCL_SHM_DISABLE="1", NCCL_SOCKET_IFNAME="lo",
                           NCCL_SOCKET_NTHREADS="8", NCCL_NSOCKS_PERTHREAD="4", NCCL_MIN_NCHANNELS="8",
                           NCCL_ALGO="Ring").items():  # (the vast box's NCCL: sockets only, as train_joint_rounds.py's
            os.environ.setdefault(k_, v_)  # --ddp-sockets)
        dist.init_process_group("nccl" if cuda else "gloo",
                                init_method="file://" + os.path.abspath(os.path.join(out, ".ddp_init")),
                                rank=rank, world_size=G, timeout=datetime.timedelta(minutes=90))  # (no device_id:
        # binding the group to the GPU stalled the first all-reduce on the vast 5090 box, 12-10 1088c)
    lead = rank == 0
    log = RunLog(os.path.join(out, "run.log"), device) if lead else None

    def say(msg: str) -> None:
        if log is not None:
            log(msg)

    def detail(msg: str) -> None:
        if log is not None:
            log.detail(msg)

    def allsum(x: Tensor) -> Tensor:
        if G > 1:
            dist.all_reduce(x)
        return x

    def bcast(x: Tensor) -> Tensor:
        if G > 1:
            dist.broadcast(x, 0)
        return x

    def barrier() -> None:
        if G > 1:  # (an all-reduce: NCCL's own barrier hung on the vast box's sockets, 12-10 1088a/b)
            z_ = torch.zeros(1, device=device)
            dist.all_reduce(z_)
            z_.item()  # (wait for it: NCCL's all-reduce only queues the kernel, and the host ran on, 12-10 1088d)

    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    V, W = args.V, args.V - 1
    say(f"=== train_depths.py {time.strftime('%Y-%m-%d')}, {G} GPU(s): {vars(args)}")

    # ---- data, in the networks' [-1, 1]
    tr = pixels(load_images("cifar10", "train", args.data_root))
    if args.train_n:
        tr = tr[:args.train_n]
    Y = {"train": tr.to(device) * 2 - 1,
         "val": pixels(load_images("cifar10", "val", args.data_root))[:args.val_n].to(device) * 2 - 1,
         "test": pixels(load_images("cifar10", "test", args.data_root))[:args.test_n].to(device) * 2 - 1}
    N, D = Y["train"].shape
    root_own = Y["train"].mean(0)  # the root cell's own centroid: the training images' mean
    root_seed = args.seed & MASK
    SETS = ("train", "val", "test")
    P = min(args.psnr_n, len(Y["val"])) if args.psnr_n > 0 else len(Y["val"])
    pname = f"val{P}"  # (the PSNRs' val images: the first P of vname's)
    vname, tname, trname = f"val{len(Y['val'])}", f"test{len(Y['test'])}", f"train{N // 1000}k" if N >= 1000 else f"train{N}"

    # ---- networks
    base = UNet(args.ch).to(device)
    base.load_state_dict(torch.load(args.base, map_location=device, weights_only=False)["ema"])
    base.eval().requires_grad_(False)
    if args.compile and cuda:
        import torch._dynamo as dynamo_
        dynamo_.config.cache_size_limit = 64  # (the base: one static graph per batch size, 128, 256, 512, ...)
        dynamo_.config.optimize_ddp = bool(args.ddp_overlap)  # (DDPOptimizer's graph splitting failed on the
        # encoder's dynamic shapes, "'int' object has no attribute 'meta'", 12-10 1088d: with it on, the training
        # nets are compiled with static shapes)
        base_f = torch.compile(base, dynamic=False)
    else:
        base_f = base
    torch.manual_seed(args.seed)  # (the same initial weights on every rank)
    dec = Corrector(D, args.width, (64, 96, args.width), blocks=args.blocks).to(device).eval().requires_grad_(False)
    if args.enc_init:
        sd = torch.load(args.enc_init, map_location="cpu", weights_only=False)
        enc = Student(GridTrunk(**sd["trunk_config"]), CentroidFlow(**sd["head_config"])).to(device)
        enc.trunk.load_state_dict(sd["trunk"])
        enc.head.load_state_dict(sd["head"])
    else:
        ch = tuple(int(x) for x in args.enc_chans.split(","))
        enc = Student(GridTrunk(D, ch, 4, args.trunk_blocks),
                      CentroidFlow(D, 1, ch[-1], ch, blocks=args.enc_blocks, direct=True, cell_enc="rope",
                                   grid=True)).to(device)
    enc.eval().requires_grad_(False)

    def compiled(m: M_, on: bool, train: bool = False) -> M_:
        """--compile: m's forward through torch.compile (shapes made dynamic after the first change: the wall count
        grows each depth; a training net under --ddp-overlap: static, one graph a depth). The encoder: 1.53x a
        training step, 2.52x its draws on a 5090 (12-10)."""
        if args.compile and on and cuda:
            m.forward = torch.compile(m.forward, dynamic=False if train and args.ddp_overlap else None)
        return m

    def plain_copy(m: M_) -> M_:
        """A deep copy of m without its compiled forward (the copy would call the original's)."""
        fwd = m.__dict__.pop("forward", None)
        c_ = copy.deepcopy(m)
        if fwd is not None:
            m.forward = fwd
        return c_

    enc = compiled(enc, bool(args.compile_enc))
    dec = compiled(dec, bool(args.compile_dec))
    say(f"data: {N} training images, {vname}, {tname}; base {parameters_m(base):.1f}M ({args.base}, frozen); "
        f"decoder: Corrector {parameters_m(dec):.2f}M on the base, {args.steps} Euler steps; encoder: one pass, "
        f"trunk {parameters_m(enc.trunk):.1f}M + head {parameters_m(enc.head):.1f}M"
        f"{' from ' + args.enc_init if args.enc_init else ' from random weights'}; splits: k-means on {args.S} "
        f"projected draws, best of {args.km_runs} runs, {args.lloyd} Lloyd steps, "
        + (f"log objective (eps {args.km_eps:g})" if args.km_eps > 0 else "plain objective"))

    # ---- the tree: cells[d] = parent (depth d - 1 cell), child, seed of each depth-d cell, and each image's cell
    # (cid[set]); cent[d] the depth-d cells' splits [c_d, V, D] (float16, mapped from tree/cent_dNNN.f16)
    tdir = os.path.join(out, "tree")
    for sub in ("tree", "dec", "enc", "qa"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    cells: list[dict] = []
    cent: list[Tensor] = []
    cent_dev: dict[int, Tensor] = {}

    def cells_file(d: int) -> str:
        return os.path.join(tdir, f"cells_d{d:03d}.pt")

    def cent_file(d: int) -> str:
        return os.path.join(tdir, f"cent_d{d:03d}.f16")

    def load_cent(d: int) -> None:
        n = len(cells[d]["seed"])
        cent.append(torch.from_file(cent_file(d), shared=False, size=n * V * D, dtype=torch.float16).view(n, V, D))
        if sum(t_.numel() * 2 for t_ in cent_dev.values()) + n * V * D * 2 <= args.tree_gpu_gb * 2**30:
            cent_dev[d] = cent[d].to(device)

    if lead and not os.path.exists(cells_file(0)):
        torch.save(dict(parent=torch.full((1,), -1), child=torch.full((1,), -1),
                        seed=torch.tensor([root_seed]), cid={s: torch.zeros(len(Y[s]), dtype=torch.long)
                                                            for s in SETS}), cells_file(0))
    barrier()  # (every rank, always: a rank that skipped it would meet rank 0's barrier with another collective)
    say(f"process group of {G} ready" if G > 1 else "one process")
    while os.path.exists(cells_file(len(cells))):
        cells.append(torch.load(cells_file(len(cells)), weights_only=False))
        if os.path.exists(cent_file(len(cells) - 1)) and os.path.exists(cells_file(len(cells))):
            load_cent(len(cells) - 1)

    cent_map: dict[int, Tensor] = {}  # (--deep-test: depth j's cell -> its row in cent[j], which holds a few cells')

    def cent_rows(j: int, idx: Tensor) -> Tensor:
        if j in cent_map:
            idx = cent_map[j][idx.cpu()]
        if j in cent_dev:
            return cent_dev[j][idx.to(device)]
        return cent[j][idx.cpu()].to(device, non_blocking=True)

    def tree_psnr_sub(j: int) -> float:
        """PSNR [enc/cen | pname] @3(j+1) from the stored depth-j centroids (records from before --psnr-n)."""
        cid = cells[j]["cid"]["val"][:P]
        C = cent_rows(j, cid).float()
        y = Y["val"][:P]
        v = nearest(y, C)
        return float(psnr((C[torch.arange(len(y), device=device), v] - y).square().mean(1) / 4).mean())

    def cell_walls(d: int, ids: Tensor) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
        """Depth-d cells ids' facets (nhat [n, d W, D] float16, off [n, d W], age [n, d W]; the oldest split's
        first) and own centroids [n, D]. The root has one wall that is never met (a zero normal, offset 1)."""
        n = len(ids)
        if d == 0:
            return ((torch.zeros(n, 1, D, dtype=torch.float16, device=device), torch.ones(n, 1, device=device),
                     torch.zeros(n, 1, device=device)), root_own[None].expand(n, D))
        nhs, bs = [], []
        cur = ids.cpu()
        own = root_own[None].expand(n, D)
        for j in range(d, 0, -1):
            par, v = cells[j]["parent"][cur], cells[j]["child"][cur].to(device)
            C = cent_rows(j - 1, par).float()
            nh, b = bisectors(C, v)
            nhs.append(nh)
            bs.append(b.float())
            if j == d:
                own = C[torch.arange(n, device=device), v]
            cur = par
        return (torch.cat(nhs[::-1], 1), torch.cat(bs[::-1], 1), ages(d, W, n, device)), own

    # ---- time by component (rank 0's numbers in the log): a GPU sync at each boundary charges queued work to the
    # step that queued it
    clk: dict[str, float] = {}

    @contextlib.contextmanager
    def clock(key: str):
        if cuda:
            torch.cuda.synchronize(device)
        t_ = time.time()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize(device)
            clk[key] = clk.get(key, 0.0) + time.time() - t_

    def since(snap: dict[str, float], keys: tuple[str, ...]) -> dict[str, float]:
        return {k_: clk.get(k_, 0.0) - snap.get(k_, 0.0) for k_ in keys}

    def fmt(parts: dict[str, float], total: float | None = None, unit: str = "s") -> str:
        """'a 12, b 3, other 1' (seconds, or minutes with unit "min")."""
        sc = 60.0 if unit == "min" else 1.0
        items = [(k_, v_) for k_, v_ in parts.items() if v_ / sc >= 0.05]
        if total is not None:
            items.append(("other", max(total - sum(parts.values()), 0.0)))
        return ", ".join(f"{k_} {v_ / sc:.1f}" if unit == "min" else f"{k_} {v_:.0f}" for k_, v_ in items) or "none"

    INNER = ("cell walls", "draws", "projection", "k-means", "scoring", "waiting")
    TOP = ("walls", "teacher", "steps", "val", "PSNR", "plot")

    # ---- the networks' passes
    def dec_pred(corr: Corrector, t: Tensor, x: Tensor, walls) -> Tensor:
        with amp():
            with torch.no_grad():
                fb = base_f(t, x).float()
            return fb + corr(t, x, fb, *walls)

    @torch.no_grad()
    def dec_draw(corr: Corrector, walls, z: Tensor, steps: int | None = None) -> Tensor:
        """The decoder's Euler output (--steps of them, or steps) from noise z [m, 3, 32, 32] (unprojected)."""
        return flow_sample(lambda t, x: dec_pred(corr, torch.full((len(z),), t, device=device), x, walls).float(),
                           z, steps or args.steps)

    def expand(walls, own: Tensor, m: int):
        return tuple(w_.expand(m, *w_.shape[1:]) for w_ in walls), own.expand(m, D)

    @torch.no_grad()
    def cell_draws(kind: str, net: nn.Module, d: int, c: int, z: Tensor) -> Tensor:
        """Draws [m, D] in the depth-d cell c from noise z [m, 3, 32, 32], projected into it: kind "enc" (the
        encoder net, its trunk run once for the cell) or "dec" (the decoder net)."""
        with clock("cell walls"):
            walls, own = cell_walls(d, torch.tensor([c]))
        xs = []
        with clock("draws"):
            if kind == "enc":
                assert isinstance(net, Student)
                with amp():
                    g1 = net.trunk(walls[0], walls[1], own)
                for i in range(0, len(z), args.draw_chunk):
                    zz = z[i:i + args.draw_chunk]
                    w_, o_ = expand(walls, own, len(zz))
                    gr = tuple(g_.expand(len(zz), *g_.shape[1:]) for g_ in g1)
                    with amp():
                        xs.append(net(zz, *w_, o_, gr=(gr[0], gr[1], gr[2])).float())
            else:
                assert isinstance(net, Corrector)
                for i in range(0, len(z), args.dec_chunk):
                    zz = z[i:i + args.dec_chunk]
                    xs.append(dec_draw(net, expand(walls, own, len(zz))[0], zz))
            x = torch.cat(xs).flatten(1)
        with clock("projection"):
            return project_sets(x[None], walls[0], walls[1], args.proj_iters)[0]

    @torch.no_grad()
    def split(kind: str, net: nn.Module, d: int, c: int) -> Tensor:
        """The depth-d cell c's split [V, D] (float32): k-means on --S of kind's draws; noise and k-means starts
        seeded by the cell."""
        g = torch.Generator(device=device).manual_seed((int(cells[d]["seed"][c]) ^ SALT) & MASK)
        z = torch.randn(args.S, 3, 32, 32, device=device, generator=g)
        U = torch.rand(args.km_runs, V, device=device, generator=g)
        X = cell_draws(kind, net, d, c, z)
        with clock("k-means"):
            return kmeans_one(X, U, args.lloyd, args.km_eps)[0]

    def nearest(y: Tensor, C: Tensor) -> Tensor:
        """Each image y [n, D]'s nearest of its cell's centroids C [n, V, D]."""
        return (C.square().sum(-1) - 2 * torch.einsum("nd,nvd->nv", y, C)).argmin(-1)

    t_eta = [0.0]

    @torch.no_grad()
    def score(kind: str, net: nn.Module, d: int, what: str) -> float:
        """PSNR [kind/cen | pname] @3(d+1): the first P val images' depth-d cells split (sharded over the GPUs)."""
        cid = cells[d]["cid"]["val"][:P]
        ids = torch.unique(cid)
        mine = ids[rank::G].tolist()
        tot = torch.zeros(2, device=device, dtype=torch.float64)
        t0, snap = time.time(), dict(clk)
        for i, c in enumerate(mine):
            C = split(kind, net, d, c)
            with clock("scoring"):
                sel = (cid == c).nonzero().flatten().to(device)
                y = Y["val"][sel]
                v = nearest(y, C[None].expand(len(y), V, D))
                tot[0] += psnr((C[v] - y).square().mean(1) / 4).sum().double()
                tot[1] += len(sel)
            if time.time() - t_eta[0] > 30:
                t_eta[0] = time.time()
                el = time.time() - t0
                detail(f"    {what}: {i + 1} of {len(mine)} cells on this GPU, {el:.0f}s, ETA "
                       f"{el / (i + 1) * (len(mine) - i - 1) / 60:.1f} min")
        with clock("waiting"):  # (for the other GPUs: their share of the cells took longer)
            allsum(tot)
        el = time.time() - t0
        say(f"    {what}: {len(ids)} cells ({len(mine)} on GPU 0) in {el:.0f}s: "
               f"{fmt(since(snap, INNER), el)}")
        return float(tot[0] / tot[1])

    # ---- fixed val noise: the decoder's FM loss (times at the logit-normal's quantiles), the encoder's pairs
    vg = torch.Generator(device=device).manual_seed(12345)
    v_eps = torch.randn(len(Y["val"]), 3, 32, 32, device=device, generator=vg)
    q_ = (torch.arange(len(Y["val"]), device=device) + 0.5) / len(Y["val"])
    v_t = torch.sigmoid(torch.special.ndtri(q_))[torch.randperm(len(Y["val"]), device=device, generator=vg)]
    n_pairs = min(args.val_pairs, len(Y["val"]))
    v_z = torch.randn(n_pairs, 3, 32, 32, device=device, generator=vg)

    @torch.no_grad()
    def dec_val(corr: Corrector, d: int) -> float:
        tot = 0.0
        cid = cells[d]["cid"]["val"]
        for i in range(0, len(Y["val"]), 250):
            y0 = Y["val"][i:i + 250].view(-1, 3, 32, 32)
            t, e = v_t[i:i + 250], v_eps[i:i + 250]
            xt = (1 - t)[:, None, None, None] * y0 + t[:, None, None, None] * e
            p_ = dec_pred(corr, t, xt, cell_walls(d, cid[i:i + 250])[0]).float()
            tot += float((p_ - (y0 - e)).square().mean((1, 2, 3)).sum())
        return tot / len(Y["val"])

    # ---- records, plots
    rec_path = os.path.join(out, "records.json")
    rec: dict[str, Any] = dict(args=vars(args), depths=[], gentree={}, gpu=[], marks=[])
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            old_ = json.load(f)
            rec["gpu"], rec["marks"] = old_.get("gpu", []), old_.get("marks", [])
            rec["depths"] = [r_ for r_ in old_["depths"] if r_["d"] < len(cells)]  # (the unfinished depth
            # too: its finished phases are skipped on resume and keep their records; a rerun phase resets its own)
    for rr_ in rec["depths"]:  # (records from before --psnr-n, or with another: the tree's val PSNR on pname again)
        rt_: dict[str, Any] | None = rr_.get("tree")
        if rt_ is not None and rt_.get("val_set") != pname and rr_["d"] < len(cent):
            rt_.setdefault("val_full", rt_["val"])
            rt_["val"], rt_["val_set"] = tree_psnr_sub(rr_["d"]), pname
            say(f"depth {rr_['d']}: PSNR@{3 * (rr_['d'] + 1)} [enc/cen | {pname}] {rt_['val']:.3f} dB from its stored "
                f"centroids (val1000 {rt_['val_full']:.3f})")

    def gpu_sampler() -> None:
        """Every GPU's utilization (nvidia-smi) each 2 s; every 20 s rec["gpu"] gets [time, mean over GPUs, the lowest
        GPU's mean], and every 60 s the full log a line."""
        ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(G))))
        acc: list[list[int]] = []
        t_rec, t_log = time.time(), time.time()
        while True:
            time.sleep(2)
            try:
                o_ = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                                     "-i", ids], capture_output=True, text=True, timeout=20).stdout
                acc.append([int(u_) for u_ in o_.split()])
            except Exception:
                continue
            if time.time() - t_rec >= 20 and acc:
                per_ = [sum(c_) / len(c_) for c_ in zip(*acc)]
                rec["gpu"].append([time.time(), sum(per_) / len(per_), min(per_)])
                acc, t_rec = [], time.time()
                if time.time() - t_log >= 60:
                    t_log = time.time()
                    detail(f"  gpus: {rec['gpu'][-1][1]:.0f}% mean utilization over the last 20s (lowest GPU "
                           f"{rec['gpu'][-1][2]:.0f}%)")

    if lead and cuda:
        threading.Thread(target=gpu_sampler, daemon=True).start()

    def gentree_baseline() -> dict[int, float]:
        """PSNR [gentree/cen | test] by depth from --compare's tree/ (each test image's code picks its centroid)."""
        gdir = os.path.join(args.compare, "tree")
        if not os.path.exists(os.path.join(gdir, "codes.pt")):
            return {}
        codes = torch.load(os.path.join(gdir, "codes.pt"), map_location="cpu", weights_only=False)["codes"].long()
        if len(codes) < len(Y["test"]):
            return {}
        node = torch.zeros(len(Y["test"]), dtype=torch.long, device=device)
        res: dict[int, float] = {}
        for m in range(1, min(codes.shape[1], args.depths) + 1):
            fn = os.path.join(gdir, f"d{m:03d}.pt")
            if not os.path.exists(fn):
                break
            t_ = torch.load(fn, map_location=device, weights_only=False)
            c = codes[:len(Y["test"]), m - 1].to(device)
            res[m] = float(psnr((t_["centroids"].float()[node, c] - Y["test"]).square().mean(1) / 4).mean())
            node = torch.searchsorted((t_["parent"] * V + t_["child"]).to(device), node * V + c)
        return res

    if lead:
        gb = gentree_baseline()
        rec["gentree"] = {str(m): p_ for m, p_ in gb.items()}
        if gb:
            say(f"gentree 1055f: PSNR [gentree/cen | {tname}] " + ", ".join(
                f"@{3 * m} {p_:.3f}" for m, p_ in gb.items() if m <= args.depths))

    def save_rec() -> None:
        if lead:
            with open(rec_path + ".tmp", "w") as f:
                json.dump(rec, f, indent=1)
            os.replace(rec_path + ".tmp", rec_path)

    t_plot = [0.0]

    def plot(force: bool = True) -> None:
        """run.png; force=False: only if --plot-every seconds have passed since the last (rank 0's drawing holds up
        every GPU: 10% of a decoder epoch at depth 5)."""
        if not lead or (not force and time.time() - t_plot[0] < args.plot_every):
            return
        t_plot[0] = time.time()
        ds = rec["depths"]
        fig = plt.figure(figsize=(19, 13.5))
        gs_ = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.6])
        import numpy as np
        axs = np.array([[fig.add_subplot(gs_[i, j]) for j in range(3)] for i in range(2)], dtype=object)
        ag = fig.add_subplot(gs_[2, :])
        if rec["gpu"]:
            t00 = rec["gpu"][0][0]
            th = [(g_[0] - t00) / 3600 for g_ in rec["gpu"]]
            ag.plot(th, [g_[1] for g_ in rec["gpu"]], color=OKABE[4], lw=1, label="mean over GPUs (20 s)")
            ag.plot(th, [g_[2] for g_ in rec["gpu"]], color=OKABE[5], lw=0.8, label="lowest GPU (20 s)")
            for tm_, d_ in rec["marks"]:
                if tm_ >= t00:
                    ag.axvline((tm_ - t00) / 3600, color="black", lw=0.6, ls=":")
                    ag.text((tm_ - t00) / 3600, 101, f"d{d_}", fontsize=7, ha="left", va="bottom")
        ag.set(xlabel="hours since the first sample", ylabel="GPU utilization (%)", ylim=(0, 108),
               title="GPU utilization, all GPUs (dotted: depth starts)")
        ag.grid(alpha=0.3)
        if rec["gpu"]:
            ag.legend(fontsize=7, loc="lower left")
        cmap = plt.get_cmap("viridis")
        col = lambda i: cmap(i / max(args.depths - 1, 1))  # noqa: E731
        mk = "osD^v<>p*h"
        for r_ in ds:
            i = r_["d"]
            es = r_.get("dec", {}).get("epochs", [])
            if es:
                axs[0, 0].plot([e["ep"] for e in es], [e["val"] for e in es], marker=mk[i % 10], ms=3, lw=1,
                               color=col(i), label=f"depth {i}")
            es = r_.get("enc", {}).get("epochs", [])
            if es:
                axs[0, 1].plot([e["ep"] for e in es], [e["val"] for e in es], marker=mk[i % 10], ms=3, lw=1,
                               color=col(i), label=f"depth {i}")
                dp = r_.get("dec", {}).get("psnr_end")
                pe = [e for e in es if "psnr" in e]  # (the same set as the decoder's: val1000 before 1088d depth 5)
                if dp is not None and pe:
                    axs[0, 2].plot([e["ep"] for e in pe], [e["psnr"] - dp for e in pe], marker=mk[i % 10], ms=4,
                                   lw=1, color=col(i), label=f"depth {i}")
        axs[0, 0].set(xlabel="epoch (100 steps)", ylabel="flow-matching loss",
                      title=f"decoder: val FM loss [{vname}] (weight average)")
        axs[0, 1].set(xlabel="epoch (100 steps)", ylabel="mean squared error to the decoder's draw", yscale="log",
                      title=f"encoder: val error on {n_pairs} fixed pairs")
        axs[0, 2].axhline(0, color=OKABE[5], lw=1)
        axs[0, 2].set(xlabel="epoch (100 steps)", ylabel="dB",
                      title=f"encoder PSNR minus its decoder's (end) [{pname}; val1000 to 1088d depth 5]")
        a = axs[1, 0]
        series = [("dec", "psnr_end", f"[km(dec)/cen | {pname}; val1000 to 1088d depth 5]", OKABE[1], "s", "--"),
                  ("tree", "val", f"[enc/cen | {pname}]", OKABE[0], "o", "-"),
                  ("tree", "train", f"[enc/cen | {trname}]", OKABE[5], "^", ":"),
                  ("tree", "test", f"[enc/cen | {tname}]", OKABE[2], "D", "-")]
        for part, key, lab, c_, m_, ls_ in series:
            pts = [(3 * (r_["d"] + 1), r_[part][key]) for r_ in ds if r_.get(part, {}).get(key) is not None]
            if pts:
                a.plot(*zip(*pts), marker=m_, ls=ls_, color=c_, label=lab)
        gt = {int(k_): v_ for k_, v_ in rec["gentree"].items()}
        pts = [(3 * m, gt[m]) for m in sorted(gt) if m <= max([r_["d"] + 1 for r_ in ds] + [1])]
        if pts:
            a.plot(*zip(*pts), marker="x", ls="-.", color=OKABE[4], label=f"[gentree/cen | {tname}]")
        a.set(xlabel="bits", ylabel="PSNR (dB)", title="PSNR by bits")
        a = axs[1, 1]
        for lab, fn_, c_, m_ in ((f"encoder minus decoder [{pname}; val1000 to 1088d depth 5]",
                                  lambda r_: r_["tree"]["val" if r_["dec"].get("psnr_set") == pname else "val_full"]
                                  - r_["dec"]["psnr_end"], OKABE[0], "o"),
                                 (f"train minus val (overfitting) [{trname} - {pname}]",
                                  lambda r_: r_["tree"]["train"] - r_["tree"]["val"], OKABE[5], "^"),
                                 (f"tree minus gentree [{tname}]",
                                  lambda r_: r_["tree"]["test"] - gt[r_["d"] + 1], OKABE[2], "D")):
            pts = []
            for r_ in ds:
                try:
                    pts.append((3 * (r_["d"] + 1), fn_(r_)))
                except (KeyError, TypeError):
                    pass
            if pts:
                a.plot(*zip(*pts), marker=m_, color=c_, label=lab)
        a.axhline(0, color=OKABE[5], lw=1)
        a.set(xlabel="bits", ylabel="dB", title="differences by bits")
        a = axs[1, 2]
        parts = [("dec_train", "decoder training", OKABE[1]), ("dec_psnr", "decoder PSNR", OKABE[5]),
                 ("enc_teacher", "encoder: teacher draws", OKABE[3]), ("enc_train", "encoder: training", OKABE[0]),
                 ("enc_psnr", "encoder PSNR", OKABE[4]), ("encode", "encode", OKABE[2])]
        x_ = [r_["d"] for r_ in ds]
        bot = [0.0] * len(ds)
        for key, lab, c_ in parts:
            h_ = [r_.get("time", {}).get(key, 0.0) / 60 for r_ in ds]
            a.bar(x_, h_, bottom=bot, color=c_, label=lab, width=0.7)
            bot = [b_ + h__ for b_, h__ in zip(bot, h_)]
        a.set(xlabel="depth", ylabel="minutes", title=f"time per depth ({G} GPUs)")
        for a in axs.flat:
            a.grid(alpha=0.3)
            if a.get_legend_handles_labels()[0]:
                a.legend(fontsize=7)
            a.xaxis.set_major_locator(MaxNLocator(integer=True))  # (epochs, bits, depths: whole numbers)
        axs[0, 0].ticklabel_format(axis="y", useOffset=False)
        fig.suptitle(f"train_depths.py {os.path.basename(out)}: depth by depth, decoder Corrector on the base, "
                     f"encoder one step + k-means on {args.S} draws", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "run.tmp.png"), dpi=80)
        plt.close(fig)
        os.replace(os.path.join(out, "run.tmp.png"), os.path.join(out, "run.png"))

    # ---- one phase: epochs of train_epoch() until val_fn() hasn't fallen for --patience epochs
    def ema_to(avg: nn.Module, net: nn.Module) -> None:
        with torch.no_grad():
            for pa, pn in zip(avg.parameters(), net.parameters()):
                pa.lerp_(pn, 1 - args.ema)

    stop_path = os.path.join(out, "STOP")

    def phase(name: str, net: nn.Module, avg: nn.Module, train_epoch, val_fn, extra_fn, r_: dict, v0: float,
              ref: float | None = None, min_drop: float = 0.0) -> None:
        """Epochs until the val loss hasn't fallen for --patience epochs, or (min_drop > 0) its best fell by less
        than min_drop (a fraction) over the last --patience epochs, or the file <out>/STOP appears (removed then);
        avg left at its best (rank 0's val loss decides, every rank follows). ref: the decoder's PSNR, for the
        encoder's."""
        v0 = float(bcast(torch.tensor([v0], device=device, dtype=torch.float64))[0])
        best, best_ep, best_sd = v0, 0, copy.deepcopy(avg.state_dict())
        bests = [v0]  # (the best val loss after each epoch, epoch 0 = the start)
        last_ps: float | None = None
        best_ps, best_ps_ep = -1e9, 0
        ph0, tph = dict(clk), time.time()
        for ep in range(1, args.max_epochs + 1):
            te, snap = time.time(), dict(clk)
            net.train()
            tr_loss, t_split = train_epoch(ep)
            net.eval()
            with clock("val"):
                vl_ = val_fn() if lead else 0.0
            vs_ = bcast(torch.tensor([vl_, float(lead and os.path.exists(stop_path))],
                                     device=device, dtype=torch.float64))
            v_, stop = float(vs_[0]), bool(vs_[1] > 0)
            new = v_ < best
            if new:
                best, best_ep, best_sd = v_, ep, copy.deepcopy(avg.state_dict())
            bests.append(best)
            with clock("PSNR"):
                extra = extra_fn(ep)
            if "psnr" in extra:
                last_ps = extra["psnr"]
                if last_ps > best_ps + args.enc_ps_tol:
                    best_ps, best_ps_ep = last_ps, ep
            el = time.time() - te
            r_["epochs"].append(dict(ep=ep, val=v_, train=tr_loss, s=el, **t_split, **extra))
            last = best_ep + args.patience
            ps = (f", PSNR {extra['psnr']:.3f} dB" + (f" ({extra['psnr'] - ref:+.3f} vs the decoder's)"
                                                       if ref is not None else "")) if "psnr" in extra else ""
            with clock("plot"):
                save_rec()
                plot(force=False)
            el2 = time.time() - te
            say(f"  {name} epoch {ep}: val {v_:.5f}{' (best)' if new else '       '}, train {tr_loss:.5f}{ps}; "
                f"{el2:.0f}s ({fmt(since(snap, TOP), el2)}); stops after epoch {last} at the latest "
                f"(~{(last - ep) * el2 / 60:.0f} min)")
            if ep - best_ep >= args.patience:
                break
            close = ref is None or args.enc_gap < 0 or (last_ps is not None and last_ps >= ref - args.enc_gap)
            if (min_drop > 0 and close and ep >= args.patience
                    and best > (1 - min_drop) * bests[ep - args.patience]):
                say(f"  {name}: the best val loss fell {1 - best / bests[ep - args.patience]:.1%} over the last "
                    f"{args.patience} epochs (under {min_drop:.0%})"
                    + (f", its PSNR within {args.enc_gap:g} dB of the decoder's" if args.enc_gap >= 0 else "")
                    + ": stopping")
                break
            if ref is not None and args.enc_ps_patience > 0 and ep - best_ps_ep >= args.enc_ps_patience:
                say(f"  {name}: its PSNR hasn't risen {args.enc_ps_tol:g} dB above {best_ps:.3f} (epoch "
                    f"{best_ps_ep}) for {args.enc_ps_patience} epochs: stopping")
                break
            if stop:
                say(f"  {name}: {stop_path} found: stopping")
                barrier()
                if lead:
                    os.remove(stop_path)
                break
        avg.load_state_dict(best_sd)
        r_.update(best=best, best_ep=best_ep, start=v0)
        tot_ = time.time() - tph
        r_["clock"] = since(ph0, TOP + INNER)
        plot()
        say(f"  {name}: {tot_ / 60:.1f} min in epochs: {fmt(since(ph0, TOP), tot_, 'min')} min (PSNR: "
            f"{fmt(since(ph0, INNER), None, 'min')})")
        if G > 1:  # (every rank must hold the same weights: DDP's gradient sync through the compiled graph, 12-10)
            ck = torch.stack([p_.detach().double().abs().sum() for p_ in avg.parameters()]).sum().view(1)
            hi, lo = ck.clone(), ck.clone()
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            gap = float(hi - lo) / max(float(hi), 1e-30)
            say(f"  {name}: weights {'the same on every rank' if gap < 1e-9 else f'DIFFER across ranks ({gap:.2e})'}")

    @torch.no_grad()
    def qa(d: int) -> None:
        """qa/dNNN.png: the first 8 val images, each row the image, its reconstruction at depth d + 1 (its centroid),
        6 decoder and 6 encoder draws in its depth-d cell (the same noise, projected)."""
        n, k = min(8, len(Y["val"])), 6
        cid = cells[d]["cid"]["val"]
        z = torch.randn(k, 3, 32, 32, device=device, generator=torch.Generator(device=device).manual_seed(777))
        rows = []
        for i in range(n):
            c = int(cid[i])
            C = cent[d][c].to(device).float()
            y = Y["val"][i]
            rec_ = C[int(nearest(y[None], C[None])[0])]
            rows.append([y, rec_] + list(cell_draws("dec", dec, d, c, z)) + list(cell_draws("enc", enc, d, c, z)))
        fig, axs = plt.subplots(n, 2 + 2 * k, figsize=(2 + 2 * k, n * 1.1 + 0.6), squeeze=False)
        for r_, row in enumerate(rows):
            for j_, im in enumerate(row):
                axs[r_, j_].imshow(((im.float().clamp(-1, 1) + 1) / 2).view(3, 32, 32).permute(1, 2, 0).cpu().numpy())
                axs[r_, j_].axis("off")
        for j_, t_ in ((0, "val image"), (1, f"centroid @{3 * (d + 1)}"), (2, "decoder draws"),
                       (2 + k, "encoder draws (same noise)")):
            axs[0, j_].set_title(t_, fontsize=8, loc="left")
        fig.suptitle(f"depth {d}: the val images' depth-{d} cells", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "qa", f"d{d:03d}.png"), dpi=80)
        plt.close(fig)

    # ---- --deep-test N: the test images' cells split on to depth N by the latest encoder, frozen
    if args.deep_test > 0:
        ddir = os.path.join(out, "deep")
        os.makedirs(ddir, exist_ok=True)
        dl = len(cells) - 1  # (the first depth without centroids)
        e_ = max(j for j in range(dl + 1) if os.path.exists(os.path.join(out, "enc", f"d{j:03d}.pt")))
        sd = torch.load(os.path.join(out, "enc", f"d{e_:03d}.pt"), map_location=device, weights_only=False)
        enc.trunk.load_state_dict(sd["trunk"])
        enc.head.load_state_dict(sd["head"])
        while len(cent) < dl:  # (every finished depth's centroids)
            load_cent(len(cent))
        gt_ = {int(k_): v_ for k_, v_ in rec["gentree"].items()}
        drec: dict[str, Any] = dict(args=vars(args), enc=e_, start=dl, depths=[])
        say(f"deep test: {tname} from depth {dl} ({len(torch.unique(cells[dl]['cid']['test']))} cells) to depth "
            f"{args.deep_test}, depth {e_}'s encoder for every split")
        yt = Y["test"]
        for d in range(dl, args.deep_test):
            fc_, fn_ = os.path.join(ddir, f"cent_d{d:03d}.pt"), os.path.join(ddir, f"cells_d{d + 1:03d}.pt")
            if os.path.exists(fc_) and os.path.exists(fn_):  # (made before: loaded)
                t_ = torch.load(fc_, weights_only=False)
                m_ = torch.full((len(cells[d]["seed"]),), -1, dtype=torch.long)
                m_[t_["ids"]] = torch.arange(len(t_["ids"]))
                cent_map[d] = m_
                cent.append(t_["cent"])
                cent_dev[d] = t_["cent"].to(device)
                cells.append(torch.load(fn_, weights_only=False))
                continue
            td = time.time()
            snap = dict(clk)
            cid = cells[d]["cid"]["test"]
            U = torch.unique(cid)
            mine = U[rank::G]
            Cm = torch.stack([split("enc", enc, d, int(c)).half().cpu() for c in mine.tolist()]) if len(mine) \
                else torch.empty(0, V, D, dtype=torch.float16)
            torch.save((mine, Cm), os.path.join(ddir, f".shard_d{d:03d}_r{rank}.pt"))
            with clock("waiting"):
                barrier()
            parts = [torch.load(os.path.join(ddir, f".shard_d{d:03d}_r{r__}.pt"), weights_only=False)
                     for r__ in range(G)]
            barrier()
            if lead:
                for r__ in range(G):
                    os.remove(os.path.join(ddir, f".shard_d{d:03d}_r{r__}.pt"))
            ids = torch.cat([a_ for a_, _ in parts])
            m_ = torch.full((len(cells[d]["seed"]),), -1, dtype=torch.long)
            m_[ids] = torch.arange(len(ids))
            cent_map[d] = m_
            cent.append(torch.cat([b_ for _, b_ in parts]))
            cent_dev[d] = cent[d].to(device)
            Cn = cent_rows(d, cid).float()
            v = nearest(yt, Cn)
            ps = psnr((Cn[torch.arange(len(yt), device=device), v] - yt).square().mean(1) / 4)
            uk, inv = torch.unique(cid.to(device) * V + v, return_inverse=True)
            uk, inv = uk.cpu(), inv.cpu()
            parent, child = uk // V, uk % V
            seeds = cells[d]["seed"][parent].tolist()
            cells.append(dict(parent=parent, child=child, cid={"test": inv},
                              seed=torch.tensor([child_seed(s_, int(v_)) for s_, v_ in zip(seeds, child.tolist())])))
            if lead:  # (the tree for qa: depth d's centroids, depth d + 1's cells)
                torch.save(dict(ids=ids, cent=cent[d]), os.path.join(ddir, f"cent_d{d:03d}.pt"))
                torch.save(cells[d + 1], os.path.join(ddir, f"cells_d{d + 1:03d}.pt"))
            el = time.time() - td
            pt = float(ps.mean())
            g_ = gt_.get(d + 1)
            drec["depths"].append(dict(d=d, bits=3 * (d + 1), test=pt, cells=len(U), s=el,
                                       clock=since(snap, INNER), gentree=g_))
            say(f"deep test depth {d}: PSNR@{3 * (d + 1)} [enc/cen | {tname}] {pt:.3f} dB"
                + (f" (gentree {g_:.3f}: {pt - g_:+.3f})" if g_ else "") + f"; {len(U)} cells, {el:.1f}s: "
                f"{fmt(since(snap, INNER), el)}")
            if lead:
                with open(os.path.join(ddir, "records.tmp.json"), "w") as f:
                    json.dump(drec, f, indent=1)
                os.replace(os.path.join(ddir, "records.tmp.json"), os.path.join(ddir, "records.json"))
                b_ = [x["bits"] for x in drec["depths"]]
                fig, ax = plt.subplots(figsize=(8, 4.5))
                run_ = [(3 * (x["d"] + 1), x["tree"]["test"]) for x in rec["depths"] if "tree" in x]
                ax.plot([a for a, _ in run_], [c for _, c in run_], "o-", color="#0072B2", ms=3,
                        label="1088d, its own encoder each depth")
                ax.plot(b_, [x["test"] for x in drec["depths"]], "s-", color="#E69F00", ms=3,
                        label=f"depth {e_}'s encoder, frozen")
                if gt_:
                    ax.plot([3 * m for m in sorted(gt_)], [gt_[m] for m in sorted(gt_)], "^--", color="black",
                            ms=3, label="gentree 1055f")
                ax.set_xlabel("bits")
                ax.set_ylabel(f"PSNR [enc/cen | {tname}] (dB)")
                ax.grid(alpha=0.3)
                ax.legend()
                ax.set_title(f"deep test: {tname} to depth {args.deep_test}")
                fig.tight_layout()
                fig.savefig(os.path.join(ddir, "run.png"), dpi=90)
                plt.close(fig)
        say(f"deep test done: depth {args.deep_test}")
        if args.deep_qa and lead:
            t0 = time.time()
            qd = [int(x) for x in args.deep_qa.split(",")]
            n_, k_ = args.deep_qa_n, args.deep_qa_k
            dl_ = max(j for j in range(len(cells)) if os.path.exists(os.path.join(out, "dec", f"d{j:03d}.pt")))
            g = torch.Generator(device=device).manual_seed(args.seed * 7919 + 17)
            Z = torch.randn(n_, k_, 3, 32, 32, device=device, generator=g)  # (the same noise at every depth)
            S_ = torch.zeros(n_, k_, len(qd), D)
            for j_, d in enumerate(qd):
                dec.load_state_dict(torch.load(os.path.join(out, "dec", f"d{min(d, dl_):03d}.pt"), map_location=device,
                                               weights_only=False)["corr"])
                for i in range(n_):
                    S_[i, :, j_] = cell_draws("dec", dec, d, int(cells[d]["cid"]["test"][i]), Z[i]).cpu()
                detail(f"    deep qa: depth {d} ({time.time() - t0:.0f}s)")
            torch.save(dict(depths=qd, samples=S_.half(), test=Y["test"][:n_].cpu().half()),
                       os.path.join(ddir, "qa_samples.pt"))
            rows = n_ * k_
            fig, axs = plt.subplots(rows, len(qd) + 1, figsize=(0.9 * (len(qd) + 1), 0.9 * rows + 0.5),
                                    squeeze=False)
            show_ = lambda x_: ((x_.float().clamp(-1, 1) + 1) / 2).view(3, 32, 32).permute(1, 2, 0).numpy()
            for i in range(n_):
                for a_ in range(k_):
                    r__ = i * k_ + a_
                    axs[r__, 0].imshow(show_(Y["test"][i].cpu()) if a_ == 0 else torch.ones(32, 32, 3).numpy())
                    for j_ in range(len(qd)):
                        axs[r__, j_ + 1].imshow(show_(S_[i, a_, j_]))
            for ax_ in axs.flat:
                ax_.set_xticks([])
                ax_.set_yticks([])
                for sp_ in ax_.spines.values():
                    sp_.set_visible(False)
            axs[0, 0].set_title("test image", fontsize=7)
            for j_, d in enumerate(qd):
                axs[0, j_ + 1].set_title(f"{3 * d} bits", fontsize=7)
            fig.suptitle(f"decoder samples in the test images' cells: {k_} an image, the same noise across a row\n"
                         f"(depth d's decoder, depth {dl_}'s past it; splits by depth {e_}'s encoder past depth {dl})",
                         fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(ddir, "qa_samples.png"), dpi=110)
            plt.close(fig)
            say(f"deep qa: {ddir}/qa_samples.png, {len(qd)} depths x {n_} images x {k_}, "
                f"{time.time() - t0:.0f}s")
        if G > 1:
            dist.destroy_process_group()
        return

    # ---- depth by depth (a resumed run starts from the last finished depth's networks)
    d0 = len(cells) - 1
    if d0 > 0:
        dec.load_state_dict(torch.load(os.path.join(out, "dec", f"d{d0 - 1:03d}.pt"), map_location=device,
                                       weights_only=False)["corr"])
        sd = torch.load(os.path.join(out, "enc", f"d{d0 - 1:03d}.pt"), map_location=device, weights_only=False)
        enc.trunk.load_state_dict(sd["trunk"])
        enc.head.load_state_dict(sd["head"])
        say(f"resumed at depth {d0}: depth {d0 - 1}'s decoder and encoder as the warm starts")
    for d in range(d0, args.depths):
        td = time.time()
        r_: dict[str, Any] | None = next((x for x in rec["depths"] if x["d"] == d), None)
        if r_ is None:
            r_ = {"d": d, "time": {}}
            rec["depths"].append(r_)
        tm: dict[str, float] = r_["time"]
        cid_tr = cells[d]["cid"]["train"]
        nc = len(cells[d]["seed"])
        rec["marks"].append([time.time(), d])
        say(f"── depth {d}: {nc} cells ({N} training, {len(Y['val'])} val, {len(Y['test'])} test images); bits "
            f"{3 * d} -> {3 * (d + 1)} ──")
        bits = 3 * (d + 1)

        # 1. decoder
        dfile = os.path.join(out, "dec", f"d{d:03d}.pt")
        if os.path.exists(dfile):
            dec.load_state_dict(torch.load(dfile, map_location=device, weights_only=False)["corr"])
            say(f"decoder: depth {d}'s from {dfile}")
            rd_: dict[str, Any] | None = r_.get("dec")
            if rd_ is not None and rd_.get("psnr_set") != pname and not os.path.exists(cells_file(d + 1)):
                t0 = time.time()  # (its PSNR on another val set: again on pname, the encoder's reference)
                rd_["psnr_end_full"] = rd_.get("psnr_end")
                rd_["psnr_end"], rd_["psnr_set"] = score("dec", dec, d, "decoder PSNR (again)"), pname
                tm["dec_psnr"] = tm.get("dec_psnr", 0.0) + time.time() - t0
                say(f"decoder: PSNR@{bits} [km(dec)/cen | {pname}] {rd_['psnr_end']:.3f} dB (val1000 "
                    f"{rd_['psnr_end_full']:.3f})")
        elif d == 0:
            r0: dict[str, Any] = {"epochs": []}
            r_["dec"] = r0
            t0 = time.time()
            r0["psnr_end"] = score("dec", dec, d, "decoder PSNR")
            r0["psnr_set"] = pname
            tm["dec_psnr"] = time.time() - t0
            if lead:
                torch.save(dict(corr=dec.state_dict(), corr_config=dec.config, base=args.base, depth=d, val_fm=None),
                           dfile)
            say(f"decoder: depth 0 takes none (the Corrector starts at zero: the base alone); PSNR@{bits} "
                f"[km(dec)/cen | {pname}] {r_['dec']['psnr_end']:.3f} dB ({tm['dec_psnr'] / 60:.1f} min)")
        else:
            rd: dict[str, Any] = {"epochs": []}
            r_["dec"] = rd
            tm["dec_psnr"] = 0.0  # (no PSNR at the start: 32-step draws in every val cell, 4x the decoder's training
            # time at depth 3 of 1088d; the end's is the encoder's reference)
            v0 = dec_val(dec, d) if lead else 0.0
            say(f"decoder (from depth {d - 1}'s): val FM {v0:.5f} at the start; {G} x {args.dec_batch} "
                f"images a step, lr {args.dec_lr:g}")
            tm["dec_train"] = 0.0  # (a rerun phase starts its clock again)
            net = compiled(plain_copy(dec).train().requires_grad_(True), bool(args.compile_dec), train=True)
            run_net = (torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank] if cuda else None)
                       if G > 1 else net)
            opt = torch.optim.AdamW(net.parameters(), lr=args.dec_lr, weight_decay=0.0, fused=cuda)
            gen = torch.Generator(device=device).manual_seed(args.seed * 7919 + 104729 * d + rank)
            step = [0]

            def dec_epoch(ep: int) -> tuple[float, dict]:
                tot, t1 = torch.zeros((), device=device), time.time()
                for s_ in range(args.epoch_steps):
                    for g_ in opt.param_groups:
                        g_["lr"] = args.dec_lr * min(1.0, (step[0] + 1) / args.warmup)
                    ii = torch.randint(N, (args.dec_batch,), device=device, generator=gen)
                    with clock("walls"):
                        walls = cell_walls(d, cid_tr[ii.cpu()])[0]
                    with clock("steps"):
                        y0 = Y["train"][ii].view(-1, 3, 32, 32)
                        t = torch.sigmoid(torch.randn(len(ii), device=device, generator=gen))
                        e = torch.randn(y0.shape, device=device, generator=gen)
                        xt = (1 - t)[:, None, None, None] * y0 + t[:, None, None, None] * e
                        with amp():
                            with torch.no_grad():
                                fb = base_f(t, xt).float()
                            loss = (fb + run_net(t, xt, fb, *walls) - (y0 - e)).square().mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                        ema_to(dec, net)
                    step[0] += 1
                    tot += loss.detach().float()  # (no sync each step)
                    if time.time() - t_eta[0] > 30:
                        t_eta[0] = time.time()
                        detail(f"    decoder epoch {ep}: step {s_ + 1} of {args.epoch_steps}, loss {float(tot) / (s_ + 1):.5f}, "
                               f"{time.time() - t1:.0f}s")
                tm["dec_train"] = tm.get("dec_train", 0.0) + time.time() - t1  # (live: the plot's bar grows each epoch)
                return float(allsum((tot / args.epoch_steps).view(1))[0]) / G, {}

            t0 = time.time()
            phase("decoder", net, dec, dec_epoch, lambda: dec_val(dec, d), lambda ep: {}, rd, v0)
            tm["dec_train"] = time.time() - t0  # (the whole phase: its epochs' val and plot too)
            del run_net, net, opt
            t0 = time.time()
            rd["psnr_end"] = score("dec", dec, d, "decoder PSNR (end)")
            rd["psnr_set"] = pname
            tm["dec_psnr"] += time.time() - t0
            if lead:
                torch.save(dict(corr=dec.state_dict(), corr_config=dec.config, base=args.base, depth=d,
                                val_fm=rd["best"]), dfile)
            say(f"decoder done: {len(rd['epochs'])} epochs, val FM {rd['best']:.5f} at epoch {rd['best_ep']} (start "
                f"{rd['start']:.5f}); PSNR@{bits} [km(dec)/cen | {pname}] {rd['psnr_end']:.3f} dB; "
                f"{tm['dec_train'] / 60:.1f} min training, "
                f"{tm['dec_psnr'] / 60:.1f} min PSNR")
        save_rec()

        # 2. encoder
        efile = os.path.join(out, "enc", f"d{d:03d}.pt")
        dps = r_.get("dec", {}).get("psnr_end")
        if os.path.exists(efile):
            sd = torch.load(efile, map_location=device, weights_only=False)
            enc.trunk.load_state_dict(sd["trunk"])
            enc.head.load_state_dict(sd["head"])
            say(f"encoder: depth {d}'s from {efile}")
        else:
            re: dict[str, Any] = {"epochs": []}
            r_["enc"] = re
            t0 = time.time()
            vc = cells[d]["cid"]["val"][:n_pairs]
            vwalls, vown = cell_walls(d, vc)
            v_y = torch.cat([dec_draw(dec, tuple(w_[i:i + 256] for w_ in vwalls), v_z[i:i + 256])
                             for i in range(0, n_pairs, 256)])

            @torch.no_grad()
            def enc_val() -> float:
                tot = 0.0
                for i in range(0, n_pairs, 256):
                    with amp():
                        x = enc(v_z[i:i + 256], *(w_[i:i + 256] for w_ in vwalls), vown[i:i + 256]).float()
                    tot += float((x - v_y[i:i + 256]).square().mean((1, 2, 3)).sum())
                return tot / n_pairs

            v0 = enc_val() if lead else 0.0
            ps0 = score("enc", enc, d, "encoder PSNR (start)")
            re["psnr_start"] = ps0
            re["psnr_set"] = pname
            tm["enc_psnr"] = time.time() - t0
            tm["enc_teacher"] = 0.0  # (a rerun phase starts its clocks again: 1088d depth 1 kept a killed run's)
            tm["enc_train"] = 0.0
            say(f"encoder (from {'depth ' + str(d - 1) + chr(39) + 's' if d else args.enc_init or 'random weights'}): "
                f"val error {v0:.5f}, PSNR@{bits} [enc/cen | {pname}] {ps0:.3f} dB at the start"
                + (f" ({ps0 - dps:+.3f} vs the decoder's)" if dps is not None else "")
                + f"; {G} x {args.enc_batch} pairs a batch, each used {args.enc_reuse} times, lr {args.enc_lr:g}")
            net = compiled(plain_copy(enc).train().requires_grad_(True), bool(args.compile_enc), train=True)
            run_net = (torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank] if cuda else None,
                                                                 find_unused_parameters=True)
                       if G > 1 else net)  # (the head's rope token layers go unused under the trunk's grids)
            opt = torch.optim.AdamW(net.parameters(), lr=args.enc_lr, weight_decay=0.0, fused=cuda)
            gen = torch.Generator(device=device).manual_seed(args.seed * 6151 + 104723 * d + rank)
            step = [0]
            nb = max(1, args.epoch_steps // args.enc_reuse)
            t_ps = [0.0]

            def enc_epoch(ep: int) -> tuple[float, dict]:
                tot, n_, t_teach, t1 = torch.zeros((), device=device), 0, 0.0, time.time()
                for b_ in range(nb):
                    tt = time.time()
                    ii = torch.randint(N, (args.enc_batch,), device=device, generator=gen)
                    with clock("walls"):
                        walls, own = cell_walls(d, cid_tr[ii.cpu()])
                    with clock("teacher"):
                        z = torch.randn(len(ii), 3, 32, 32, device=device, generator=gen)
                        y = dec_draw(dec, walls, z, args.teacher_steps)
                    t_teach += time.time() - tt
                    for _ in range(args.enc_reuse):
                        with clock("steps"):
                            for g_ in opt.param_groups:
                                g_["lr"] = args.enc_lr * min(1.0, (step[0] + 1) / args.warmup)
                            with amp():
                                loss = (run_net(z, *walls, own) - y).square().mean()
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                            opt.step()
                            ema_to(enc, net)
                            step[0] += 1
                            tot += loss.detach().float()
                            n_ += 1
                    if time.time() - t_eta[0] > 30:
                        t_eta[0] = time.time()
                        detail(f"    encoder epoch {ep}: batch {b_ + 1} of {nb}, error {float(tot) / n_:.5f}, "
                               f"{time.time() - t1:.0f}s ({t_teach:.0f}s teacher)")
                tm["enc_teacher"] = tm.get("enc_teacher", 0.0) + t_teach
                tm["enc_train"] = tm.get("enc_train", 0.0) + time.time() - t1 - t_teach  # (live, as the teacher's)
                return float(allsum((tot / n_).view(1))[0]) / G, dict(teacher_s=t_teach)

            def enc_extra(ep: int) -> dict:
                if ep % args.enc_psnr_every:
                    return {}
                t1 = time.time()
                p_ = score("enc", enc, d, f"encoder PSNR (epoch {ep})")
                t_ps[0] += time.time() - t1
                return dict(psnr=p_)

            t0 = time.time()
            phase("encoder", net, enc, enc_epoch, enc_val, enc_extra, re, v0, dps, args.enc_min_drop)
            tm["enc_psnr"] += t_ps[0]
            tm["enc_train"] = time.time() - t0 - t_ps[0] - tm.get("enc_teacher", 0.0)
            del run_net, net, opt
            if lead:
                torch.save(dict(trunk=enc.trunk.state_dict(), trunk_config=enc.trunk.config,
                                head=enc.head.state_dict(), head_config=enc.head.config, depth=d, val_err=re["best"],
                                teacher_steps=args.teacher_steps, reuse=args.enc_reuse),
                               efile)
            say(f"encoder done: {len(re['epochs'])} epochs, val error {re['best']:.5f} at epoch {re['best_ep']} "
                f"(start {re['start']:.5f}); {(time.time() - t0) / 60:.1f} min")
        save_rec()
        if d == args.stop_after_enc:
            say(f"--stop-after-enc {d}: stopping before the encode")
            break

        # 3. encode: split every depth-d cell, route every image to depth d + 1
        t0 = time.time()
        if not os.path.exists(cells_file(d + 1)):
            snap = dict(clk)
            mine = list(range(rank, nc, G))
            Cm = torch.empty(len(mine), V, D, dtype=torch.float16)
            for i, c in enumerate(mine):
                Cm[i] = split("enc", enc, d, c).half().cpu()
                if lead and time.time() - t_eta[0] > 30:
                    t_eta[0] = time.time()
                    el = time.time() - t0
                    detail(f"    encode: {i + 1} of {len(mine)} cells on this GPU ({nc} on {G}), {el:.0f}s, ETA "
                           f"{el / (i + 1) * (len(mine) - i - 1) / 60:.1f} min")
            torch.save(Cm, os.path.join(tdir, f".shard_d{d:03d}_r{rank}.pt"))
            with clock("waiting"):
                barrier()
            t_m = time.time()
            if lead:
                Call = torch.empty(nc, V, D, dtype=torch.float16)
                for r__ in range(G):
                    fn = os.path.join(tdir, f".shard_d{d:03d}_r{r__}.pt")
                    Call[r__::G] = torch.load(fn, weights_only=False)
                    os.remove(fn)
                Call.numpy().tofile(cent_file(d) + ".tmp")
                os.replace(cent_file(d) + ".tmp", cent_file(d))
                Cd = Call.to(device)
                keys: list[Tensor] = []
                per: dict[str, float] = {}
                for s in SETS:
                    cid = cells[d]["cid"][s].to(device)
                    vs, ps = [], []
                    for i in range(0, len(cid), 4096):
                        Cn = Cd[cid[i:i + 4096]].float()
                        y = Y[s][i:i + 4096]
                        v = nearest(y, Cn)
                        vs.append(v)
                        ps.append(psnr((Cn[torch.arange(len(y), device=device), v] - y).square().mean(1) / 4))
                    keys.append(cid * V + torch.cat(vs))
                    per[s] = float(torch.cat(ps).mean())
                    if s == "val":
                        per["val_full"], per["val"] = per["val"], float(torch.cat(ps)[:P].mean())
                uk, inv = torch.unique(torch.cat(keys), return_inverse=True)
                uk, inv = uk.cpu(), inv.cpu()
                parent, child = uk // V, uk % V
                seeds = cells[d]["seed"][parent].tolist()
                nxt: dict[str, Any] = dict(
                    parent=parent, child=child, cid={}, psnr=per,
                    seed=torch.tensor([child_seed(s_, int(v_)) for s_, v_ in zip(seeds, child.tolist())]))
                o_ = 0
                for s in SETS:
                    nxt["cid"][s] = inv[o_:o_ + len(Y[s])]
                    o_ += len(Y[s])
                torch.save(nxt, cells_file(d + 1) + ".tmp")
                os.replace(cells_file(d + 1) + ".tmp", cells_file(d + 1))
                del Cd
            t_m = time.time() - t_m
            barrier()
            el = time.time() - t0
            r_["clock_encode"] = dict(since(snap, INNER), merge=t_m)
            say(f"  encode: {nc} cells in {el / 60:.1f} min: {fmt(dict(since(snap, INNER), merge=t_m), el, 'min')} min")
        cells.append(torch.load(cells_file(d + 1), weights_only=False))
        load_cent(d)
        tm["encode"] = tm.get("encode", 0.0) + time.time() - t0
        per = cells[d + 1]["psnr"]
        r_["tree"] = dict(val=per["val"], val_full=per.get("val_full", per["val"]), val_set=pname, test=per["test"],
                          train=per["train"], cells=len(cells[d + 1]["seed"]))
        if lead:
            qa(d)
        gt = rec["gentree"].get(str(d + 1))
        say(f"depth {d} done in {(time.time() - td) / 60:.0f} min (encode {tm['encode'] / 60:.1f}): PSNR@{bits} "
            f"[enc/cen] {pname} {per['val']:.3f} dB"
            + (f" (decoder's {dps:.3f}: {per['val'] - dps:+.3f})" if dps is not None else "")
            + f", {tname} {per['test']:.3f}" + (f" (gentree {gt:.3f}: {per['test'] - gt:+.3f})" if gt else "")
            + f", {trname} {per['train']:.3f}; {nc} -> {len(cells[d + 1]['seed'])} cells; evals "
            f"{(tm.get('dec_psnr', 0.0) + tm.get('enc_psnr', 0.0)) / 60:.1f} of {sum(tm.values()) / 60:.1f} min "
            f"({(tm.get('dec_psnr', 0.0) + tm.get('enc_psnr', 0.0)) / max(sum(tm.values()), 1e-9):.0%})")
        save_rec()
        plot()
    say(f"done: {args.depths} depths ({3 * args.depths} bits)")
    if G > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    args_ = parse()
    out_ = args_.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out_, exist_ok=True)
    if os.path.exists(os.path.join(out_, ".ddp_init")):
        os.remove(os.path.join(out_, ".ddp_init"))
    if args_.gpus > 1:
        spawn(run, args=(args_, out_), nprocs=args_.gpus)
    else:
        run(0, args_, out_)
