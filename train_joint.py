"""Joint training of a generator-driven tree's encoder and decoder (the user's spec, 12-04).

  split: V centroids [V, D]; cell: the walls of 0 to --depths splits along a path; path: a full-length cell.
  encoder p(split | cell): dvae/cellenc.py's CentroidFlow (by default about as big as the decoder: the user, 12-05),
    its centroids projected into the cell;
  decoder p(x | cell): --decoder corr, a correction network (dvae/cellflow.py's Corrector) on the frozen 954 base
    flow; --decoder full, its own whole denoiser (a U-Net of the base's shape plus the correction network, all
    trained). Draws are projected into their cell (sample_projected's DDIM steps). Every network starts from random
    weights (only the frozen base of --decoder corr is trained beforehand).

Two buffers in host memory (by default as big as it holds), each a ring filled completely in the first epoch (the
user's spec: fill, train, evict the oldest share), then topped up each epoch with 1/--evict-paths (1/--evict-cells)
of its size (the oldest go), so an entry is used that many times before it is replaced:
  paths: (training image, its path), the path made by the encoder of the epoch it came in. A path's nodes are split
    by the encoder from noise seeded by the node's path (build_gentree.py's child_seed), so images that share a node
    share its split: one tree.
  splits: (cell, --kmeans-runs splits), the cell a node on a random buffered path at a random depth (0 to --depths
    - 1, weighted by --depth-weight: by default 1/(depth+1), favoring the cheap shallow depths, which generalize
    deeper (the user, 12-05)), the splits k-means (each run its own k-means++ start) on --S draws by the decoder in
    the cell.
An epoch: take in new paths, then new splits; one pass of the decoder over the paths (flow matching on each path's
image in its cell at a random depth weighted the same way, a batch to a depth); one pass of the encoder over the splits (flow matching
onto the centroids, train_cellenc.py's loss, each run a target of its own); evaluate.

Evaluation after an epoch, as often as keeps it under --eval-share of the time (every epoch once epochs are long):
on the first --test-n CIFAR-10 test images, the encoder's tree (child centroid mse by depth, against 1041b's leaf
mean at the same bits, and 1055f's k-means tree where --compare has it); the decoder in their cells, its
flow-matching loss (fixed noise) by depth and, at a few depths, two draws per image: one draw's mse, and the mean of
(x - y1)(x - y2), unbiased for the mse of the mean of many draws. Training stops when the tree's mean ratio to 1041b
has not improved for --patience evaluations (counted once both buffers are full); best.pt keeps the best networks,
latest.pt the last evaluated (with optimizers, for --resume). A small eviction share keeps epochs short, so the
networks train many steps for each new path and cell (the user, 12-04: rather than several passes an epoch).

Kept (artifacts/<job>/): run.log (+ .full.log), records.json, run.png (redrawn every epoch, with the latest test
images, decoder draws and centroids at full depth), qa/eEEEE.png (every --qa-every evaluations), best.pt, latest.pt.

Run from the repo: python train_joint.py --decoder corr
"""

import argparse
import contextlib
import json
import math
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from build_gentree import MASK, ages, bisectors, child_seed, kmeans, nearest  # noqa: E402
from dvae.artifacts import artifact  # noqa: E402
from dvae.cellenc import CentroidFlow, sample_centroids  # noqa: E402
from dvae.cellflow import Corrector, parameters_m  # noqa: E402
from dvae.components import Utilization  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.deltatree import pixels  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.unet import UNet  # noqa: E402


def facets(nh: Tensor, b: Tensor, k: int) -> tuple[Tensor, Tensor, Tensor]:
    """A batch of depth-k cells' (nhat [B, F, D], off [B, F], age [B, F]); the root (k = 0, no walls) gets one
    wall that is never met (a zero normal, offset 1), so the networks always have a token to read."""
    B = len(nh)
    if k == 0:
        return (torch.zeros(B, 1, nh.shape[2], dtype=nh.dtype, device=nh.device),
                torch.ones(B, 1, device=nh.device), torch.zeros(B, 1, device=nh.device))
    W = nh.shape[1] // k
    return nh, b, ages(k, W, B, nh.device)


def project_sets(C: Tensor, nhat: Tensor, off: Tensor, iters: int, tol=1e-5) -> Tensor:
    """Points C [B, P, D] (P of them in each of B cells) moved into their cell (nhat [B, F, D] unit normals, off
    [B, F]: n . y <= b) and into [-1, 1]: each iteration projects every point onto its most violated wall, then
    onto the range (the remotest-set version of dvae/cellflow.py's project: each move is a projection onto a convex
    set holding the cell, so none takes a point further from any image of the cell; one batched step an iteration
    instead of one per violated wall), until every point is inside (float32 throughout) or iters run out."""
    C = C.float().clamp(-1, 1)
    n = nhat.float()
    bi = torch.arange(len(C), device=C.device)[:, None]
    with torch.autocast(C.device.type, enabled=False):
        for _ in range(iters):
            s = torch.bmm(C, n.transpose(1, 2)) - off[:, None]  # [B, P, F]
            worst, j = s.max(-1)  # [B, P]
            if not bool((worst > tol).any()):
                break
            C = (C - worst.clamp_min(0)[..., None] * n[bi, j]).clamp(-1, 1)
    return C


def outside(C: Tensor, nhat: Tensor, off: Tensor, tol=1e-4) -> Tensor:
    """Which points C [B, P, D] are outside their cell [B, P]."""
    s = torch.bmm(C.float(), nhat.float().transpose(1, 2)) - off[:, None]
    return (s > tol).any(-1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--decoder", choices=("corr", "full"), required=True,
                   help="corr: a correction network on the frozen --base; full: a whole denoiser of its own")
    p.add_argument("--base", default="artifacts/954-discflow-fm-l40s/state.pt", help="(--decoder corr) the base flow")
    p.add_argument("--ch", type=int, default=96, help="the base U-Net's width (--decoder full: the new one's)")
    p.add_argument("--width", type=int, default=128, help="correction network width")
    p.add_argument("--blocks", type=int, default=2, help="correction network attention blocks")
    p.add_argument("--enc-width", type=int, default=256, help="encoder width (its 8 x 8 middle and tokens)")
    p.add_argument("--enc-chans", default="128,256,256", help="encoder U-Net channels at 32, 16, 8 (the last "
                   "--enc-width); with the defaults about as many weights (18M) as the decoder (base and correction)")
    p.add_argument("--enc-blocks", type=int, default=5, help="encoder self- and cross-attention blocks")
    p.add_argument("--depth-weight", choices=("inv", "uniform"), default="inv", help="how often a depth k is "
                   "trained (decoder steps) and split (new cells): inv weighs it 1/(k+1), the same for every "
                   "doubling of depth")
    p.add_argument("--depths", type=int, default=85, help="a path's length (splits)")
    p.add_argument("--V", type=int, default=8)
    p.add_argument("--paths", type=int, default=0, help="path buffer size (0: as many as host memory holds, less "
                   "--mem-margin, with --cells' share)")
    p.add_argument("--cells", type=int, default=0, help="split buffer size (0: a cell for every 8 paths)")
    p.add_argument("--mem-margin", type=float, default=40.0, help="GB of available host memory left to others")
    p.add_argument("--evict-paths", type=int, default=512, help="once full, each epoch replaces 1/this of the path "
                   "buffer (each path is then used this many times)")
    p.add_argument("--evict-cells", type=int, default=128, help="once full, each epoch replaces 1/this of the split buffer")
    p.add_argument("--loss-bin", type=int, default=5, help="depths pooled in run.png's training loss by depth (an "
                   "epoch has few steps a depth)")
    p.add_argument("--eval-share", type=float, default=0.1, help="evaluate (and save) after an epoch once the time "
                   "since the last evaluation is enough for evaluation to take at most this share (every epoch when "
                   "epochs are long enough)")
    p.add_argument("--qa-every", type=int, default=10, help="keep qa/eEEEEE.png every this many evaluations")
    p.add_argument("--S", type=int, default=1024, help="decoder draws k-means splits a cell")
    p.add_argument("--kmeans-runs", type=int, default=8, help="k-means runs on a cell's draws, every one a target")
    p.add_argument("--lloyd", type=int, default=10)
    p.add_argument("--steps", type=int, default=8, help="decoder sampler steps")
    p.add_argument("--enc-steps", type=int, default=4, help="encoder Euler steps")
    p.add_argument("--step-ramp", type=int, default=32, help="epochs over which the buffer-filling sampler steps "
                   "(decoder and encoder) rise from 0 to --steps and --enc-steps (0: full from the start)")
    p.add_argument("--draw-ramp", type=int, default=-1, help="epochs over which the decoder's sampler steps for new "
                   "cells' k-means draws rise from 0 to --steps (-1: --step-ramp; 0: full from the start). k-means of "
                   "few-step draws collapse (0 steps: noise, centroids of RMS 0.07 against 0.3 for real images), and "
                   "1/--evict-cells eviction keeps them as targets for that many epochs (1059a, 12-05)")
    p.add_argument("--proj-iters", type=int, default=2000, help="most projection iterations (centroids and draws)")
    p.add_argument("--sigma", default=None, metavar="A,B", help="the encoder's offset scale exp(A + B depth) (else "
                   "fit to --sigma-run's k-means targets)")
    p.add_argument("--sigma-run", default="artifacts/1056b-gentree-train-targets")
    p.add_argument("--dec-batch", type=int, default=128)
    p.add_argument("--enc-batch", type=int, default=64, help="(cell, split) pairs a step")
    p.add_argument("--dec-passes", type=int, default=1, help="decoder passes over the path buffer an epoch")
    p.add_argument("--enc-passes", type=int, default=1, help="encoder passes over the split buffer an epoch")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--epochs", type=int, default=100000)
    p.add_argument("--patience", type=int, default=50, help="evaluations without a better tree before stopping "
                   "(counted once both buffers are full)")
    p.add_argument("--test-n", type=int, default=100, help="the first this many CIFAR-10 test images: the tree's eval")
    p.add_argument("--tree", default="artifacts/1041b-vway-V8-pixels", help="the baseline tree ('' for none)")
    p.add_argument("--compare", default="artifacts/1055f-gentree-n2048/records.json",
                   help="a build_gentree.py run on the same test images, drawn for comparison")
    p.add_argument("--enc-images", type=int, default=512, help="images whose paths are made at a time")
    p.add_argument("--enc-chunk", type=int, default=64, help="nodes split at a time")
    p.add_argument("--gen-batch", type=int, default=512, help="decoder draws at a time")
    p.add_argument("--train-n", type=int, default=0, help="training images (0: all 50k; for tests)")
    p.add_argument("--resume", default=None, metavar="RUN", help="carry on from RUN/latest.pt (buffers start empty)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--data-root", default="data")
    args = p.parse_args()
    out = os.path.dirname(artifact("run.log"))
    os.makedirs(os.path.join(out, "qa"), exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_joint.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    began = time.time()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    bf16 = device.type == "cuda" and not args.no_bf16

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()

    M, V = args.depths, args.V
    W = V - 1
    R = args.kmeans_runs

    # data: all 50k CIFAR-10 training images (the tree's val share included); test images for eval and val
    train_all = pixels(torch.cat([load_images("cifar10", "train", args.data_root),
                                  load_images("cifar10", "val", args.data_root)]))
    if args.train_n:
        train_all = train_all[:args.train_n]
    test_all = pixels(load_images("cifar10", "test", args.data_root))
    Ytr = train_all.to(device) * 2 - 1  # [N, D], the networks' [-1, 1]
    Yte = test_all[:args.test_n].to(device) * 2 - 1
    N, D = Ytr.shape

    # baselines on the test images: 1041b's leaf mean (its networks code them), 1055f's k-means tree
    leaf: dict[int, float] = {}
    if args.tree:
        from dvae.components import mse_now
        from train_cellflow import TreeCoder
        t0 = time.time()
        coder = TreeCoder(args.tree, device, log)
        Xb = {"test": test_all[:args.test_n].to(device)}
        groups = {"test": coder.root("test", Xb["test"])}
        for k in range(M):
            coder.split(k, groups, Xb)
            leaf[k + 1] = mse_now(groups["test"])
        del coder, groups, Xb
        log(f"{args.tree} coded the {args.test_n} test images through {M} depths in {time.time() - t0:.0f}s")
    comp: dict[int, float] = {}
    if args.compare and os.path.exists(args.compare):
        with open(args.compare) as f:
            cr = json.load(f)
        if cr["args"]["test_n"] == args.test_n:
            comp = {d["d"]: d["centroid"] for d in cr["depths"]}

    # the encoder's offset scale by depth
    if args.sigma:
        sig_a, sig_b = (float(x) for x in args.sigma.split(","))
    else:
        from dvae.cellenc import fit_sigma
        from train_cellenc import Nodes
        nodes = Nodes(args.sigma_run, device)
        ks, spreads = [], []
        for k in range(1, nodes.M + 1):
            e = nodes.ex[nodes.depth[nodes.ex] == k]
            if len(e):
                own, C, _, _ = nodes.batch(e[:256])
                ks.append(k)
                spreads.append(float((C - own[:, None]).square().mean().sqrt()))
        sig_a, sig_b = fit_sigma(torch.tensor(ks), torch.tensor(spreads))
        del nodes
        log(f"sigma fit to {args.sigma_run}'s k-means targets at depths 1-{ks[-1]}: RMS offset {spreads[0]:.4f} at 1, "
            f"{spreads[-1]:.4f} at {ks[-1]}")

    # networks (all from random weights but the frozen base of --decoder corr)
    enc_chans = tuple(int(c) for c in args.enc_chans.split(","))
    enc = CentroidFlow(D, V, args.enc_width, enc_chans, blocks=args.enc_blocks, sig_a=sig_a, sig_b=sig_b).to(device)
    corr = Corrector(D, args.width, (64, 96, args.width), blocks=args.blocks).to(device)
    base = UNet(args.ch).to(device)
    if args.decoder == "corr":
        base.load_state_dict(torch.load(args.base, map_location=device, weights_only=False)["ema"])
        base.eval().requires_grad_(False)
        if device.type == "cuda" and not args.no_compile:
            torch._dynamo.config.recompile_limit = 64
            run_base = torch.compile(base)
        else:
            run_base = base
        dec_params = list(corr.parameters())
    else:
        run_base = base
        dec_params = list(base.parameters()) + list(corr.parameters())
    opt_d = torch.optim.AdamW(dec_params, lr=args.lr, weight_decay=0.0)
    opt_e = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=0.0)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lambda st: min(1.0, (st + 1) / args.warmup))
    sch_e = torch.optim.lr_scheduler.LambdaLR(opt_e, lambda st: min(1.0, (st + 1) / args.warmup))
    records: dict = dict(kind="joint", args=vars(args), sigma=[sig_a, sig_b], leaf_1041b=leaf, compare=comp, epochs=[],
                         evals=[])
    best = (float("inf"), 0)
    epoch0 = 0
    if args.resume:
        st = torch.load(os.path.join(args.resume, "latest.pt"), map_location=device, weights_only=False)
        enc.load_state_dict(st["enc"])
        corr.load_state_dict(st["corr"])
        if args.decoder == "full":
            base.load_state_dict(st["base"])
        opt_d.load_state_dict(st["opt_d"])
        opt_e.load_state_dict(st["opt_e"])
        sch_d.load_state_dict(st["sch_d"])
        sch_e.load_state_dict(st["sch_e"])
        records["epochs"], records["evals"] = st["records"]["epochs"], st["records"]["evals"]
        best, epoch0 = tuple(st["best"]), st["epoch"]
        log(f"resumed {args.resume} after epoch {epoch0} (best {best[0]:.4f} at epoch {best[1]}); buffers start empty")
    log(f"{N} training images; sigma = exp({sig_a:.3f} + {sig_b:.4f} depth); encoder {parameters_m(enc):.2f}M "
        f"parameters, decoder {'frozen base ' if args.decoder == 'corr' else 'base '}{parameters_m(base):.1f}M + "
        f"correction {parameters_m(corr):.2f}M ({sum(x.numel() for x in dec_params) / 1e6:.2f}M trained)")

    def set_train(on: bool):
        enc.train(on)
        corr.train(on)
        if args.decoder == "full":
            base.train(on)

    def dec_pred(t: Tensor, xt: Tensor, walls) -> Tensor:
        if args.decoder == "corr":
            with torch.no_grad():
                fb = run_base(t, xt).float()
        else:
            fb = run_base(t, xt).float()
        return fb + corr(t, xt, fb, *walls)

    last = [time.time()]

    def every(sec=20.0) -> bool:
        if time.time() - last[0] > sec:
            last[0] = time.time()
            return True
        return False

    def ramp(full: int, epoch: int, over: int = -1) -> int:
        """Sampler steps for filling the buffers at epoch: 0 at the first, rising linearly to full over --step-ramp
        (or over) epochs (the user, 12-04: the first models are poor, so many steps of theirs buy little).
        Evaluation always uses full."""
        over = args.step_ramp if over < 0 else over
        return full if over <= 0 else min(full, round(full * (epoch - 1) / over))

    # ---- the encoder's tree: paths of images
    @torch.no_grad()
    def split_nodes(wn: Tensor, wb: Tensor, own: Tensor, k: int, seeds: list[int], steps: int) -> tuple[Tensor, float]:
        """V centroids [K, V, D] for each depth-k node (walls wn, wb; own centroids own [K, D]), from noise seeded
        by its path, projected into its cell; and the share of centroids the encoder put outside it."""
        outs, bad = [], 0
        for i in range(0, len(seeds), args.enc_chunk):
            j = torch.arange(i, min(i + args.enc_chunk, len(seeds)), device=device)
            z = torch.stack([torch.randn(V, D, device=device, generator=torch.Generator(device=device)
                                         .manual_seed(seeds[a] ^ 0x2545F491)) for a in j.tolist()])
            walls = facets(wn[j], wb[j], k)
            C = sample_centroids(enc, own[j], torch.full((len(j),), k, device=device), walls, z, steps, amp)
            if k > 0:
                bad += int(outside(C, walls[0], walls[1]).sum())
            outs.append(project_sets(C, walls[0], walls[1], args.proj_iters))
        return torch.cat(outs), bad / (len(seeds) * V)

    @torch.no_grad()
    def encode(Y: Tensor, what: str, steps: int, track: int = 0) -> dict:
        """Paths of images Y [n, D]: walls [n, M W, D] (float16), offsets [n, M W], own centroids [n, M + 1, D]
        (float16; depth 0's is 0), the child centroid's mse by depth, and the first track images' child centroids
        [track, M, D]."""
        n = len(Y)
        node_of = torch.zeros(n, dtype=torch.long, device=device)
        wn = torch.zeros(1, 0, D, dtype=torch.float16, device=device)
        wb = torch.zeros(1, 0, device=device)
        own_n = torch.zeros(1, D, device=device)
        seeds = [args.seed & MASK]
        own_img = torch.zeros(n, M + 1, D, dtype=torch.float16, device=device)
        kids = torch.zeros(track, M, D, dtype=torch.float16, device=device)
        mse, outs, t0 = [], [], time.time()
        for k in range(M):
            own_img[:, k] = own_n[node_of].half()
            C, bad = split_nodes(wn, wb, own_n, k, seeds, steps)
            outs.append(bad)
            Cn = C[node_of]
            v = (Cn.square().sum(-1) - 2 * torch.einsum("nd,nvd->nv", Y, Cn)).argmin(-1)
            child = Cn[torch.arange(n, device=device), v]
            mse.append(float(((child - Y) ** 2).mean() / 4))
            kids[:, k] = child[:track].half()
            uniq, new_of = torch.unique(node_of * V + v, return_inverse=True)
            par, cv = uniq // V, uniq % V
            n_new, b_new = bisectors(C[par], cv)
            wn = torch.cat([wn[par], n_new], 1)
            wb = torch.cat([wb[par], b_new], 1)
            seeds = [child_seed(seeds[int(a)], int(b)) for a, b in zip(par.tolist(), cv.tolist())]
            own_n = C[par, cv]
            node_of = new_of
            if every():
                log.detail(f"  {what}: depth {k + 1} of {M}, {len(seeds)} nodes, {time.time() - t0:.0f}s")
        own_img[:, M] = own_n[node_of].half()
        return dict(wn=wn[node_of], wb=wb[node_of], own=own_img, mse=mse, outside=outs, kids=kids)

    # ---- decoder draws in a cell
    @torch.no_grad()
    def draw(nh: Tensor, b: Tensor, k: int, n: int, gen: torch.Generator | None, steps: int) -> Tensor:
        """n draws [n, D] by the decoder in one depth-k cell (nh [k W, D], b [k W]), projected DDIM steps."""
        walls1 = facets(nh[None], b[None], k)
        ys = []
        for i in range(0, n, args.gen_batch):
            m = min(args.gen_batch, n - i)
            walls = tuple(w.expand(m, *w.shape[1:]) for w in walls1)
            x = torch.randn((m, 3, 32, 32), device=device, generator=gen)
            ts = [1 - s / max(steps, 1) for s in range(steps + 1)]
            # (0 steps: the noise itself, projected into the cell)
            x0 = project_sets(x.view(1, m, D), walls1[0], walls1[1], args.proj_iters)[0] if steps == 0 else x.flatten(1)
            for s in range(steps):
                t, u = ts[s], ts[s + 1]
                with amp():
                    f = dec_pred(torch.full((m,), t, device=device), x, walls).float()
                x0 = project_sets((x + t * f).view(1, m, D), walls1[0], walls1[1], args.proj_iters)[0]
                e = (x.flatten(1) - (1 - t) * x0) / t
                x = ((1 - u) * x0 + u * e).view(m, 3, 32, 32)
            ys.append(x0)
        return torch.cat(ys)

    @torch.no_grad()
    def draw_cells(nh: Tensor, b: Tensor, k: int, P: int, gen: torch.Generator | None, steps: int) -> Tensor:
        """P draws [B, P, D] by the decoder in each of B depth-k cells (nh [B, k W, D], b [B, k W])."""
        per = max(1, args.gen_batch // P)
        outs = []
        for i in range(0, len(nh), per):
            w1 = facets(nh[i:i + per], b[i:i + per], k)
            B = len(w1[0])
            wr = tuple(w.repeat_interleave(P, 0) for w in w1)
            x = torch.randn((B * P, 3, 32, 32), device=device, generator=gen)
            ts = [1 - s / max(steps, 1) for s in range(steps + 1)]
            x0 = (project_sets(x.view(B, P, D), w1[0], w1[1], args.proj_iters).flatten(0, 1) if steps == 0
                  else x.flatten(1))
            for s in range(steps):
                t, u = ts[s], ts[s + 1]
                with amp():
                    f = dec_pred(torch.full((B * P,), t, device=device), x, wr).float()
                x0 = project_sets((x + t * f).view(B, P, D), w1[0], w1[1], args.proj_iters).flatten(0, 1)
                e = (x.flatten(1) - (1 - t) * x0) / t
                x = ((1 - u) * x0 + u * e).view(B * P, 3, 32, 32)
            outs.append(x0.view(B, P, D))
        return torch.cat(outs)

    # ---- buffers (host memory): rings
    F_ = M * W
    path_bytes = F_ * D * 2 + F_ * 4 + (M + 1) * D * 2 + 8
    cell_bytes = (M - 1) / 2 * W * (D * 2 + 4) + D * 2 + R * V * D * 2  # (a cell at the mean depth)
    avail = 0.0
    if not args.paths:
        with open("/proc/meminfo") as f:
            avail = next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable:"))
        budget = avail - args.mem_margin * 2**30
        args.paths = int(budget / (path_bytes + (cell_bytes / 8 if not args.cells else 0)))
        if args.cells:
            args.paths = int((budget - args.cells * cell_bytes) / path_bytes)
    if not args.cells:
        args.cells = max(1, args.paths // 8)
    # (torch.empty: pages are only taken as the ring fills)
    PW = torch.empty(args.paths, F_, D, dtype=torch.float16)
    PB = torch.empty(args.paths, F_)
    PO = torch.empty(args.paths, M + 1, D, dtype=torch.float16)
    PI = torch.zeros(args.paths, dtype=torch.long)
    path_n, path_at = 0, 0
    splits: list[dict] = []
    split_at = 0
    log(f"{f'host memory available {avail / 2**30:.0f} GB; ' if avail else ''}path buffer {args.paths} paths of {M} "
        f"splits ({args.paths * path_bytes / 2**30:.1f} GB), split buffer {args.cells} cells x {R} k-means runs (about "
        f"{args.cells * cell_bytes / 2**30:.1f} GB); the first epoch fills both, then each takes in "
        f"{args.paths // args.evict_paths} paths and {args.cells // args.evict_cells} cells ({args.S} draws each)")

    def fill_paths(n_new: int, epoch: int) -> dict:
        nonlocal path_n, path_at
        t0 = time.time()
        pick = torch.randint(0, N, (n_new,))
        for i in range(0, n_new, args.enc_images):
            idx = pick[i:i + args.enc_images]
            el = time.time() - t0
            eta = f", about {el / i * (n_new - i):.0f}s more" if i else ""
            res = encode(Ytr[idx.to(device)], f"epoch {epoch} paths {i}-{i + len(idx)} of {n_new} ({el:.0f}s{eta})",
                         ramp(args.enc_steps, epoch))
            slots = (path_at + torch.arange(len(idx))) % args.paths
            PW[slots] = res["wn"].cpu()
            PB[slots] = res["wb"].cpu()
            PO[slots] = res["own"].cpu()
            PI[slots] = idx
            path_at = int(slots[-1] + 1) % args.paths
            path_n = min(args.paths, path_n + len(idx))
            del res
        return dict(paths_s=time.time() - t0)

    def depth_weights(n: int) -> Tensor:
        """Sampling weights of depths 0 to n - 1 (--depth-weight)."""
        k = torch.arange(n, dtype=torch.float64)
        return 1.0 / (k + 1) if args.depth_weight == "inv" else torch.ones(n, dtype=torch.float64)

    dec_w, split_w = depth_weights(M + 1), depth_weights(M)
    log(f"depth weights ({args.depth_weight}): decoder steps at depth 0 {float(dec_w[0] / dec_w.sum()):.1%}, "
        f"0-7 {float(dec_w[:8].sum() / dec_w.sum()):.1%}, {M} {float(dec_w[M] / dec_w.sum()):.2%}; new cells at "
        f"depth 0 {float(split_w[0] / split_w.sum()):.1%}, 0-7 {float(split_w[:8].sum() / split_w.sum()):.1%}")

    def fill_splits(n_new: int, epoch: int) -> dict:
        nonlocal split_at
        t0 = time.time()
        gen = torch.Generator(device=device).manual_seed(args.seed * 7919 + epoch)
        cpu_gen = torch.Generator().manual_seed(args.seed * 7919 + epoch)
        empty = inside = 0.0
        for i in range(n_new):
            pth = int(torch.randint(0, path_n, (1,), generator=cpu_gen))
            k = int(torch.multinomial(split_w, 1, generator=cpu_gen))
            nh = PW[pth, :k * W].to(device)
            b = PB[pth, :k * W].to(device)
            set_train(False)
            X = draw(nh, b, k, args.S, gen, ramp(args.steps, epoch, args.draw_ramp))
            if k > 0:
                inside += float((~outside(X[None], nh[None], b[None])).float().mean())
            else:
                inside += 1.0
            U = torch.rand(R, V, device=device, generator=gen)
            C = kmeans(X[None].expand(R, -1, -1), U, args.lloyd)  # [R, V, D]
            lab = nearest(X[None].expand(R, -1, -1), C)
            empty += float((torch.nn.functional.one_hot(lab, V).sum(1) == 0).any(1).float().mean())
            item = dict(nh=nh.cpu(), b=b.cpu(), own=PO[pth, k].clone(), k=k, targets=C.half().cpu(), epoch=epoch)
            if len(splits) < args.cells:
                splits.append(item)
            else:
                splits[split_at] = item
            split_at = (split_at + 1) % args.cells
            if every():
                el = time.time() - t0
                log.detail(f"  epoch {epoch} splits: {i + 1} of {n_new} cells (depth {k}), {el:.0f}s, about "
                           f"{el / (i + 1) * (n_new - i - 1):.0f}s more")
        return dict(splits_s=time.time() - t0, draws_inside=inside / max(n_new, 1), empty=empty / max(n_new, 1))

    def train_decoder(epoch: int) -> dict:
        t0 = time.time()
        set_train(True)
        losses = []
        by: dict[int, list[float]] = {}
        gen = torch.Generator(device=device).manual_seed(args.seed * 104729 + epoch)
        cpu_gen = torch.Generator().manual_seed(args.seed * 104729 + epoch)
        steps = max(1, path_n // args.dec_batch) * args.dec_passes
        order = torch.cat([torch.randperm(path_n, generator=cpu_gen) for _ in range(args.dec_passes + 1)])
        for s in range(steps):
            idx = order[s * args.dec_batch:(s + 1) * args.dec_batch]
            k = int(torch.multinomial(dec_w, 1, generator=cpu_gen))
            nh = PW[idx, :k * W].to(device, non_blocking=True)
            b = PB[idx, :k * W].to(device, non_blocking=True)
            walls = facets(nh, b, k)
            y0 = Ytr[PI[idx].to(device)].view(-1, 3, 32, 32)
            t = torch.rand(len(y0), device=device, generator=gen)
            eps = torch.randn(y0.shape, device=device, generator=gen)
            xt = (1 - t)[:, None, None, None] * y0 + t[:, None, None, None] * eps
            with amp():
                pred = dec_pred(t, xt, walls)
            loss = ((pred.float() - (y0 - eps)) ** 2).mean()
            opt_d.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
            opt_d.step()
            sch_d.step()
            losses.append(float(loss.detach()))
            by.setdefault(k // args.loss_bin * args.loss_bin, []).append(losses[-1])
            if every():
                log.detail(f"  epoch {epoch} decoder: step {s + 1} of {steps}, loss {sum(losses[-50:]) / len(losses[-50:]):.5f}"
                           f" (depth {k}), {time.time() - t0:.0f}s")
        return dict(dec_s=time.time() - t0, dec_loss=sum(losses) / len(losses), dec_steps=steps,
                    dec_by={b: sum(v) / len(v) for b, v in sorted(by.items())})

    def train_encoder(epoch: int) -> dict:
        t0 = time.time()
        set_train(True)
        cpu_gen = torch.Generator().manual_seed(args.seed * 15485863 + epoch)
        gen = torch.Generator(device=device).manual_seed(args.seed * 15485863 + epoch)
        per = max(1, args.enc_batch // R)  # (cells a step: each with its R runs)
        batches = []
        for _ in range(args.enc_passes):
            by_k: dict[int, list[int]] = {}
            for i in torch.randperm(len(splits), generator=cpu_gen).tolist():
                by_k.setdefault(splits[i]["k"], []).append(i)
            for k, ids in by_k.items():
                batches += [(k, ids[j:j + per]) for j in range(0, len(ids), per)]
        batches = [batches[i] for i in torch.randperm(len(batches), generator=cpu_gen).tolist()]
        losses = []
        by: dict[int, list[float]] = {}
        for s, (k, ids) in enumerate(batches):
            its = [splits[i] for i in ids]
            nh = torch.stack([it["nh"] for it in its]).to(device).repeat_interleave(R, 0)
            b = torch.stack([it["b"] for it in its]).to(device).repeat_interleave(R, 0)
            own = torch.stack([it["own"] for it in its]).to(device).float().repeat_interleave(R, 0)
            C = torch.stack([it["targets"] for it in its]).to(device).float().flatten(0, 1)  # [c R, V, D]
            walls = facets(nh, b, k)
            dep = torch.full((len(C),), k, device=device)
            sig = enc.sigma(dep)[:, None, None]
            r = (C - own[:, None]) / sig
            z = torch.randn(r.shape, device=device, generator=gen)
            t = torch.rand(len(C), device=device, generator=gen)
            xt = (1 - t)[:, None, None] * r + t[:, None, None] * z
            with amp():
                pred = enc(t, xt.view(-1, V, 3, 32, 32), own.view(-1, 3, 32, 32), dep, *walls)
            loss = (pred.float().flatten(2) - (r - z)).square().mean()
            opt_e.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt_e.step()
            sch_e.step()
            losses.append(float(loss.detach()))
            by.setdefault(k // args.loss_bin * args.loss_bin, []).append(losses[-1])
            if every():
                log.detail(f"  epoch {epoch} encoder: step {s + 1} of {len(batches)}, loss "
                           f"{sum(losses[-50:]) / len(losses[-50:]):.5f} (depth {k}), {time.time() - t0:.0f}s")
        return dict(enc_s=time.time() - t0, enc_loss=sum(losses) / max(len(losses), 1), enc_steps=len(batches),
                    enc_by={b: sum(v) / len(v) for b, v in sorted(by.items())})

    val_depths = sorted({0, 1, 2, 4, 8, 16, 32, 64, M} & set(range(M + 1)))
    eval_depths = sorted({1, 4, 16, 40, M} & set(range(1, M + 1)))
    qa_last: dict = {}

    def strip(rows: list[Tensor]) -> Tensor:
        """Images [n, D] per row -> one picture [H, W, 3] in [0, 1], 2-pixel gaps."""
        n = max(len(r) for r in rows)
        out = torch.ones(len(rows) * 34, n * 34, 3)
        for r, x in enumerate(rows):
            for c in range(len(x)):
                out[r * 34:r * 34 + 32, c * 34:c * 34 + 32] = ((x[c].float().view(3, 32, 32).clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu()
        return out

    @torch.no_grad()
    def evaluate(epoch: int) -> dict:
        """The encoder's tree on the test images (child centroid mse by depth); the decoder in their cells: the
        flow-matching loss (fixed noise) by depth, and at a few depths two draws per image: one draw's mse and the
        mean over pixels of (x - y1)(x - y2), unbiased for the mse of the mean of many draws."""
        t0 = time.time()
        set_train(False)
        te = encode(Yte, f"epoch {epoch} eval tree", args.enc_steps, track=8)
        ratio = [te["mse"][k - 1] / leaf[k] for k in range(1, M + 1) if k in leaf]
        score = sum(ratio) / len(ratio) if ratio else sum(te["mse"]) / M
        gen = torch.Generator(device=device).manual_seed(4242)
        vl = {}
        for k in val_depths:
            tot = 0.0
            for i in range(0, len(Yte), 256):
                y0 = Yte[i:i + 256].view(-1, 3, 32, 32)
                walls = facets(te["wn"][i:i + 256, :k * W], te["wb"][i:i + 256, :k * W], k)
                t = torch.rand(len(y0), device=device, generator=gen)
                eps = torch.randn(y0.shape, device=device, generator=gen)
                xt = (1 - t)[:, None, None, None] * y0 + t[:, None, None, None] * eps
                with amp():
                    pred = dec_pred(t, xt, walls)
                tot += float(((pred.float() - (y0 - eps)) ** 2).mean((1, 2, 3)).sum())
            vl[k] = tot / len(Yte)
        g2 = torch.Generator(device=device).manual_seed(5)
        dm = {}
        for k in eval_depths:
            Y2 = draw_cells(te["wn"][:, :k * W], te["wb"][:, :k * W], k, 2, g2, args.steps)
            d1, d2 = Y2[:, 0] - Yte, Y2[:, 1] - Yte
            dm[k] = dict(one=float(d1.square().mean() / 4), mean=float((d1 * d2).mean() / 4))
            if k == M:
                qa_last.update(epoch=epoch, img=strip([Yte[:8], Y2[:8, 0], te["kids"][:8, M - 1]]))
        if len(records["evals"]) % args.qa_every == 0:
            plt.imsave(os.path.join(out, "qa", f"e{epoch:05d}.png"), qa_last["img"].numpy())
        return dict(eval_s=time.time() - t0, tree=te["mse"], score=score, outside=te["outside"],
                    val=vl, val_mean=sum(vl.values()) / len(vl), draws=dm)

    def plot():
        E, X = records["epochs"], records["evals"]
        if not X:
            return
        fig, ax = plt.subplots(3, 4, figsize=(24, 13.5))
        gs = ax[2, 2].get_gridspec()
        ax[2, 2].remove()
        ax[2, 3].remove()
        qa_ax = fig.add_subplot(gs[2, 2:])
        ep, xe = [e["epoch"] for e in E], [x["epoch"] for x in X]
        a = ax[0, 0]
        a.plot(ep, [e["dec_loss"] for e in E], lw=0.8, label="decoder train")
        a.plot(xe, [x["val_mean"] for x in X], "o-", ms=3, label="decoder val (test images, fixed noise)")
        a.plot(ep, [e["enc_loss"] for e in E], lw=0.8, label="encoder train")
        a.set_yscale("log")
        a.set_xlabel("epoch")
        a.set_title("Flow-matching losses")
        a.legend(fontsize=8)
        a.grid(alpha=0.3, which="both")
        a = ax[0, 1]
        a.plot(xe, [100 * (x["score"] - 1) if leaf else x["score"] for x in X], "o-", ms=3)
        if leaf:
            a.axhline(0, color="k", lw=0.8)
            a.set_ylabel("% vs 1041b (mean over depths)")
        a.set_xlabel("epoch")
        a.set_title(f"Encoder tree on {args.test_n} test images, child centroid mse (below 0: better than 1041b)")
        a.grid(alpha=0.3)
        a = ax[0, 2]
        ks = list(range(1, M + 1))
        bi = min(range(len(X)), key=lambda i: X[i]["score"])
        for x, lab, c in ((X[-1], f"epoch {X[-1]['epoch']} (latest)", "C0"), (X[bi], f"epoch {X[bi]['epoch']} (best)", "C2")):
            if leaf:
                a.plot(ks, [100 * (x["tree"][k - 1] / leaf[k] - 1) for k in ks], color=c, label=lab)
            else:
                a.plot(ks, x["tree"], color=c, label=lab)
        if leaf and comp:
            kc = [k for k in ks if k in comp]
            a.plot(kc, [100 * (comp[k] / leaf[k] - 1) for k in kc], "k:", label="1055f: k-means on 2048 draws a node")
        if leaf:
            a.axhline(0, color="k", lw=0.8)
        a.set_xlabel("depth")
        a.set_ylabel("% vs 1041b leaf mean" if leaf else "mse")
        a.set_title("Encoder tree by depth")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
        a = ax[1, 0]
        bottom = [0.0] * len(E)
        for key, c in (("paths_s", "C0"), ("splits_s", "C1"), ("dec_s", "C2"), ("enc_s", "C3"), ("eval_s", "C7")):
            vals = [e[key] / 60 for e in E]
            a.bar(ep, vals, width=1.0, bottom=bottom, color=c, label=key[:-2])
            bottom = [x + y for x, y in zip(bottom, vals)]
        a.set_xlabel("epoch")
        a.set_ylabel("minutes")
        a.set_title("Time per epoch, and GPU utilization")
        a.legend(fontsize=8, loc="upper left")
        a2 = a.twinx()
        a2.plot(ep, [e["util"] if e.get("util") is not None else float("nan") for e in E], "k-", lw=0.8,
                label="GPU utilization")
        a2.set_ylim(0, 105)
        a2.set_ylabel("GPU utilization (%)")
        a2.legend(fontsize=8, loc="upper right")
        a = ax[1, 1]
        for k in val_depths:
            a.plot(xe, [x["val"][k] if k in x["val"] else x["val"][str(k)] for x in X], label=f"depth {k}")
        a.set_yscale("log")
        a.set_xlabel("epoch")
        a.set_title("Decoder val loss by depth")
        a.legend(fontsize=7)
        a.grid(alpha=0.3, which="both")
        a = ax[1, 2]
        a.plot(ep, [100 * e["draws_inside"] for e in E], lw=0.8, label="decoder draws inside their cell")
        a.plot(ep, [100 * e["empty"] for e in E], lw=0.8, label="k-means runs with an empty cluster")
        a.plot(xe, [100 * sum(x["outside"]) / len(x["outside"]) for x in X], "o-", ms=3,
               label="encoder centroids outside (before projection)")
        a.set_ylim(-2, 102)
        a.set_xlabel("epoch")
        a.set_ylabel("%")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
        # training loss by depth, one line an epoch (colour: epoch)
        cmap = plt.get_cmap("viridis")
        norm = Normalize(vmin=ep[0], vmax=max(ep[-1], ep[0] + 1))
        every_n = max(1, len(E) // 300)
        for a, key, name in ((ax[2, 0], "dec_by", "Decoder"), (ax[2, 1], "enc_by", "Encoder")):
            for e in E[::every_n] + ([E[-1]] if (len(E) - 1) % every_n else []):
                d = {int(b): v for b, v in e[key].items()}
                bs = sorted(d)
                a.plot([b + (args.loss_bin - 1) / 2 for b in bs], [d[b] for b in bs], "-", lw=0.7,
                       color=cmap(norm(e["epoch"])), alpha=0.8)
            a.set_yscale("log")
            a.set_xlabel(f"depth (pooled over {args.loss_bin})")
            a.set_ylabel("flow-matching loss")
            a.set_title(f"{name} training loss by depth, one line an epoch")
            a.grid(alpha=0.3, which="both")
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=a, label="epoch")
        # the decoder: mean of many draws (estimate) and one draw, against 1041b's leaf mean at the same bits
        a = ax[0, 3]
        for i_, k in enumerate(eval_depths):
            ys = [x["draws"].get(k, x["draws"].get(str(k))) for x in X]
            ref = leaf.get(k) if leaf else None
            f_ = (lambda v: 100 * (v / ref - 1)) if ref else (lambda v: v)
            a.plot(xe, [f_(y["mean"]) if y else float("nan") for y in ys], "-", color=f"C{i_}", lw=1, label=f"depth {k}")
        if leaf:
            a.axhline(0, color="k", lw=0.8)
        a.set_xlabel("epoch")
        a.set_ylabel("% vs 1041b leaf mean" if leaf else "mse")
        a.set_title("Decoder: mean of many draws (two-draw estimate)")
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
        a = ax[1, 3]
        last = X[-1]
        dd = {int(k): v for k, v in last["draws"].items()}
        kk = sorted(dd)
        ref_ = [leaf.get(k, float("nan")) if leaf else 1.0 for k in kk]
        g_ = (lambda v, r: 100 * (v / r - 1)) if leaf else (lambda v, r: v)
        a.plot(kk, [g_(dd[k]["mean"], r) for k, r in zip(kk, ref_)], "o-", ms=3, label="mean of many draws (estimate)")
        a.plot(kk, [g_(dd[k]["one"], r) for k, r in zip(kk, ref_)], "s--", ms=3, label="one draw")
        a.plot(kk, [g_(last["tree"][k - 1], r) for k, r in zip(kk, ref_)], "^:", ms=3, label="child centroid (encoder)")
        if leaf:
            a.axhline(0, color="k", lw=0.8)
        a.set_xlabel("depth")
        a.set_ylabel("% vs 1041b leaf mean" if leaf else "mse")
        a.set_title(f"Epoch {last['epoch']}: reconstructions by depth")
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
        if qa_last:
            qa_ax.imshow(qa_last["img"].numpy(), interpolation="nearest")
            qa_ax.set_title(f"Epoch {qa_last['epoch']}, depth {M}: test images / one decoder draw in the cell / "
                            f"child centroid", fontsize=9)
        qa_ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "run.png"), dpi=80)
        plt.close(fig)
        with open(os.path.join(out, "records.json"), "w") as f:
            json.dump(records, f)

    def nets() -> dict:
        d = dict(enc=enc.state_dict(), enc_config=enc.config, corr=corr.state_dict(), corr_config=corr.config,
                 decoder=args.decoder)
        if args.decoder == "full":
            d["base"] = base.state_dict()
        return d

    util = Utilization(device)
    stale = 0
    since_eval, eval_cost = 0.0, 0.0
    for epoch in range(epoch0 + 1, epoch0 + args.epochs + 1):
        te0 = time.time()
        rec: dict = dict(epoch=epoch)
        # (a buffer short of full is filled; a full one gets its share of new entries in place of the oldest)
        rec.update(fill_paths(args.paths - path_n if path_n < args.paths else max(1, args.paths // args.evict_paths), epoch))
        rec.update(fill_splits(args.cells - len(splits) if len(splits) < args.cells else max(1, args.cells // args.evict_cells),
                               epoch))
        rec.update(train_decoder(epoch))
        rec.update(train_encoder(epoch))
        rec.update(paths=path_n, cells=len(splits), eval_s=0.0)
        log(f"epoch {epoch} (sampler steps {ramp(args.steps, epoch, args.draw_ramp)}, encoder {ramp(args.enc_steps, epoch)}): decoder loss {rec['dec_loss']:.5f} ({rec['dec_steps']} steps), encoder loss "
            f"{rec['enc_loss']:.5f} ({rec['enc_steps']} steps); draws inside {100 * rec['draws_inside']:.1f}%, "
            f"empty clusters {100 * rec['empty']:.1f}%; buffers {path_n} paths, {len(splits)} cells; "
            f"{time.time() - te0:.0f}s (paths {rec['paths_s']:.0f}s, splits {rec['splits_s']:.0f}s, decoder "
            f"{rec['dec_s']:.0f}s, encoder {rec['enc_s']:.0f}s)")
        since_eval += time.time() - te0
        due = (not records["evals"] or since_eval >= eval_cost * (1 - args.eval_share) / args.eval_share
               or epoch == epoch0 + args.epochs)
        if due:
            ev = evaluate(epoch)
            since_eval, eval_cost = 0.0, ev["eval_s"]
            rec["eval_s"] = ev["eval_s"]
            since = [e for e in records["epochs"] if e["epoch"] > (records["evals"][-1]["epoch"] if records["evals"] else 0)] + [rec]
            ev.update(epoch=epoch, run_h=(time.time() - began) / 3600, util=util.mean(since[0].get("t0", te0)),
                      dec_steps=sum(e["dec_steps"] for e in records["epochs"]) + rec["dec_steps"],
                      enc_steps=sum(e["enc_steps"] for e in records["epochs"]) + rec["enc_steps"],
                      dec_loss=sum(e["dec_loss"] for e in since) / len(since),
                      enc_loss=sum(e["enc_loss"] for e in since) / len(since),
                      minutes={k: sum(e[k] for e in since) / 60 for k in ("paths_s", "splits_s", "dec_s", "enc_s", "eval_s")})
        rec.update(seconds=time.time() - te0, t0=te0, util=util.mean(te0))
        records["epochs"].append(rec)
        if not due:
            plot()  # (the training curves every epoch; the tree's points at each evaluation)
            continue
        records["evals"].append(ev)
        improved = ev["score"] < best[0]
        if improved:
            best = (ev["score"], epoch)
            stale = 0
            torch.save(dict(nets(), epoch=epoch, score=ev["score"], args=vars(args)), os.path.join(out, "best.pt"))
        elif path_n >= args.paths and len(splits) >= args.cells:
            stale += 1
        torch.save(dict(nets(), opt_d=opt_d.state_dict(), opt_e=opt_e.state_dict(), sch_d=sch_d.state_dict(),
                        sch_e=sch_e.state_dict(), records=records, best=list(best), epoch=epoch, args=vars(args)),
                   os.path.join(out, "latest.pt"))
        tr = ev["tree"]
        at = sorted({1, 2, 4, 8, 16, 32, 64, M} & set(range(1, M + 1)))
        pct = (lambda k: f"{tr[k - 1]:.5f} ({100 * (tr[k - 1] / leaf[k] - 1):+.1f}%)") if leaf else (lambda k: f"{tr[k - 1]:.5f}")
        sc = f"tree vs 1041b, mean over depths {100 * (ev['score'] - 1):+.1f}%" if leaf else f"tree mse {ev['score']:.5f}"
        mn = ev["minutes"]
        dr = ev["draws"]
        pd = (lambda k: f"{dr[k]['mean']:.5f} ({100 * (dr[k]['mean'] / leaf[k] - 1):+.1f}%)") if leaf else (lambda k: f"{dr[k]['mean']:.5f}")
        log(f"epoch {epoch}: {sc}{' (best)' if improved else ''}; by depth " + ", ".join(f"d{k} {pct(k)}" for k in at)
            + "; decoder mean of many draws " + ", ".join(f"d{k} {pd(k)}" for k in eval_depths)
            + f"; decoder val {ev['val_mean']:.5f}, train {ev['dec_loss']:.5f} ({ev['dec_steps']} steps so far); encoder "
            f"train {ev['enc_loss']:.5f} ({ev['enc_steps']} steps so far); encoder centroids outside "
            f"{100 * sum(ev['outside']) / M:.1f}%; buffers {path_n} paths, {len(splits)} cells; since the last eval "
            f"{len(since)} epochs, {sum(mn.values()):.1f} min (paths {mn['paths_s']:.1f}, splits {mn['splits_s']:.1f}, "
            f"decoder {mn['dec_s']:.1f}, encoder {mn['enc_s']:.1f}, eval {mn['eval_s']:.1f}); run {ev['run_h']:.2f} h")
        plot()
        if stale >= args.patience:
            break
    log(f"done: best tree {best[0]:.4f} at epoch {best[1]}; {(time.time() - began) / 3600:.2f} h")


if __name__ == "__main__":
    main()
