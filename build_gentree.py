"""A generator-driven V-way tree (the user's aim for the cell-conditioned correction networks, 12-04): every node's
split is k-means on images drawn inside it, instead of a trained tree's networks. 1041b's tree is the baseline.

Depth by depth, for the nodes the tracked images (the first --test-n CIFAR-10 test images) reach:
  1. Each node holds --S images drawn inside it (the root: the base alone; a node at depth k: the base plus
     --corr-run's model k, dvae/cellflow.py's projected sampler, so every draw is inside the node's walls).
  2. k-means (V clusters, k-means++ start, --lloyd Lloyd steps) on a node's images gives V centroids; each tracked
     image goes to its nearest one, and its child cell gains the V - 1 Voronoi walls against the other centroids.
  3. A child keeps the parent's images that fall in it (the user's perception samples) and is topped up to --S with
     fresh draws by the next depth's model. With --budget, each depth's nodes share that many images instead (at
     least --S each), so the shallow depths, with few nodes, split far more draws for the same cost a depth.
Everything random about a node (its k-means++ start, its fresh draws' noise) is seeded from its path alone, so a
decoder holding the code redraws the same tree (up to the GPU's arithmetic: batches here mix nodes).

Reconstructions measured on the tracked images, against 1041b's leaf mean and 1054d's decoder in 1041b's cells
(--baseline's records.json) at the same bits:
  - centroid: the image's child centroid (the mean of the parent's draws that fell in the child);
  - refilled: the mean of the child's --S images after topping up (what the next split works from).

Kept (artifacts/<job>/): run.log (+ .full.log), records.json, run.png (redrawn every depth), qa/dKKK.png, tree/codes.pt (the
tracked images' codes) and tree/dKKK.pt (each depth's node centroids, with each child's parent, index and seed).

Run from the repo: python build_gentree.py --depths 85
"""

import argparse
import json
import math
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.cellenc import CentroidFlow, sample_centroids  # noqa: E402
from dvae.cellflow import Corrector, sample_projected  # noqa: E402
from dvae.components import Utilization  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.deltatree import pixels  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.unet import UNet  # noqa: E402

MASK = (1 << 61) - 1


def child_seed(seed: int, v: int) -> int:
    """A child's seed from its parent's and its index (splitmix-style; Python ints)."""
    z = (seed * 0x9E3779B97F4A7C15 + (v + 1) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 30)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return (z ^ (z >> 31)) & MASK


def ages(depth: int, W: int, B: int, device) -> torch.Tensor:
    """Each facet's age [B, depth W]: depths since its split, over depth (as train_cellflow.py gives them)."""
    j = torch.arange(depth, device=device).repeat_interleave(W)
    return ((depth - 1 - j) / max(depth, 1)).float()[None].expand(B, -1)


def nearest(X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Each point's nearest centroid: X [K, S, D], C [K, V, D] -> [K, S]."""
    return (C.square().sum(-1)[:, None] - 2 * torch.einsum("ksd,kvd->ksv", X, C)).argmin(-1)


def kmeans(X: torch.Tensor, U: torch.Tensor, steps: int) -> torch.Tensor:
    """V centroids [K, V, D] per node from its points X [K, S, D] (float32): k-means++ picks driven by the node's
    uniforms U [K, V], then Lloyd steps (an emptied cluster keeps its centroid)."""
    K, S, _ = X.shape
    V = U.shape[1]
    ar = torch.arange(K, device=X.device)
    C = [X[ar, (U[:, 0] * S).long().clamp(max=S - 1)]]
    d2 = (X - C[0][:, None]).square().sum(-1)
    for v in range(1, V):
        cdf = d2.cumsum(-1)
        j = torch.searchsorted(cdf, (U[:, v] * cdf[:, -1])[:, None].contiguous()).squeeze(1).clamp(max=S - 1)
        C.append(X[ar, j])
        d2 = torch.minimum(d2, (X - C[-1][:, None]).square().sum(-1))
    Cs = torch.stack(C, 1)
    for _ in range(steps):
        oh = F.one_hot(nearest(X, Cs), V).float()  # [K, S, V]
        cnt = oh.sum(1)
        Cs = torch.where(cnt[..., None] > 0, torch.einsum("ksv,ksd->kvd", oh, X) / cnt.clamp_min(1)[..., None], Cs)
    return Cs


def bisectors(C: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Child v [N]'s V - 1 walls against its siblings' centroids C [N, V, D] (the base's space): unit normals
    [N, V - 1, D] (float16) and offsets [N, V - 1], the cell being n . y <= b."""
    N, V, D = C.shape
    others = torch.arange(V, device=C.device)[None].expand(N, V)
    others = others[others != v[:, None]].view(N, V - 1)
    cv = C[torch.arange(N, device=C.device), v]
    cj = C.gather(1, others[..., None].expand(N, V - 1, D))
    n = cj - cv[:, None]
    b = (cj.square().sum(-1) - cv.square().sum(-1)[:, None]) / 2
    norm = n.norm(dim=-1).clamp_min(1e-12)
    return (n / norm[..., None]).half(), b / norm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corr-run", default="artifacts/1054d-cellflow-full-resume",
                   help="train_cellflow.py run whose models/mKKK.pt sample depth k cells (frozen)")
    p.add_argument("--baseline", default="artifacts/1054d-cellflow-full-resume/records.json",
                   help="records.json with 1041b's leaf mse and the decoder's on the same test images")
    p.add_argument("--tree", default="artifacts/1041b-vway-V8-pixels",
                   help="the baseline tree, run on the tracked images when --test-n differs from --baseline's")
    p.add_argument("--base", default="artifacts/954-discflow-fm-l40s/state.pt")
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--depths", type=int, default=85)
    p.add_argument("--V", type=int, default=8)
    p.add_argument("--S", type=int, default=64, help="images held in each node (with --budget: at least this many)")
    p.add_argument("--budget", type=int, default=0, help="images held per depth, shared evenly by its nodes (0: --S "
                   "each): shallow depths, with few nodes, split many more draws")
    p.add_argument("--steps", type=int, default=8, help="sampler steps")
    p.add_argument("--lloyd", type=int, default=10, help="Lloyd steps after the k-means++ start")
    p.add_argument("--test-n", type=int, default=1000, help="tracked images: the first this many CIFAR-10 test images "
                   "(or, with --source train, this many training images picked at random)")
    p.add_argument("--source", choices=("test", "train"), default="test",
                   help="train: CIFAR-10 training images (all 50k, the tree's val share included), e.g. to make "
                        "training cells and k-means targets for an encoder")
    p.add_argument("--encoder", default=None, help="a train_cellenc.py model.pt: split every node below the root by "
                   "its centroids (sampled from noise seeded by the node's path) instead of k-means on draws; nothing "
                   "is drawn")
    p.add_argument("--enc-steps", type=int, default=4, help="the encoder's Euler steps")
    p.add_argument("--root-tree", default="artifacts/1055f-gentree-n2048/tree/d001.pt",
                   help="with --encoder: the tree file whose root centroids the root splits by")
    p.add_argument("--gen-batch", type=int, default=512)
    p.add_argument("--qa-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--data-root", default="data")
    args = p.parse_args()
    out = os.path.dirname(artifact("run.log"))
    os.makedirs(os.path.join(out, "qa"), exist_ok=True)
    os.makedirs(os.path.join(out, "tree"), exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== build_gentree.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    began = time.time()
    bf16 = device.type == "cuda" and not args.no_bf16

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16)

    base = UNet(args.ch).to(device)
    base.load_state_dict(torch.load(args.base, map_location=device, weights_only=False)["ema"])
    base.eval().requires_grad_(False)
    if device.type == "cuda" and not args.no_compile:
        torch._dynamo.config.recompile_limit = 64
        run_base = torch.compile(base)
    else:
        run_base = base

    def model(k: int) -> Corrector | None:
        if k == 0:
            return None
        saved = torch.load(os.path.join(args.corr_run, "models", f"m{k:03d}.pt"), map_location=device, weights_only=False)
        c = Corrector(**saved["config"]).to(device)
        c.load_state_dict(saved["state_dict"])
        return c.eval().requires_grad_(False)

    with open(args.baseline) as f:
        bl = json.load(f)
    if args.source == "train":
        tracked = pixels(torch.cat([load_images("cifar10", "train", args.data_root),
                                    load_images("cifar10", "val", args.data_root)]))
        tracked = tracked[torch.randperm(len(tracked), generator=torch.Generator().manual_seed(args.seed + 1))[:args.test_n]]
    else:
        tracked = pixels(load_images("cifar10", "test", args.data_root))[:args.test_n]
    same = args.source == "test" and bl["args"]["test_n"] == args.test_n
    base_dec = {d["d"]: d["many"]["test"] for d in bl["depths"] if d.get("many")} if same else {}
    if same:
        base_leaf = {0: bl["root"]["leaf"]["test"], **{d["d"]: d["leaf"]["test"] for d in bl["depths"]}}
    else:
        # (1041b's leaf mse on exactly the tracked images: its networks code them through every depth)
        from train_cellflow import TreeCoder
        from dvae.components import mse_now
        t0 = time.time()
        coder = TreeCoder(args.tree, device, log)
        Xb = {"test": tracked.to(device)}
        groups = {"test": coder.root("test", Xb["test"])}
        base_leaf = {0: mse_now(groups["test"])}
        for k in range(args.depths):
            coder.split(k, groups, Xb)
            base_leaf[k + 1] = mse_now(groups["test"])
        del coder, groups, Xb
        log(f"{args.tree} coded the {args.test_n} tracked images through {args.depths} depths in "
            f"{time.time() - t0:.0f}s: leaf mse {base_leaf[1]:.6f} at depth 1, {base_leaf[args.depths]:.6f} at "
            f"{args.depths}")

    Yt = tracked.to(device) * 2 - 1  # [N, D], [-1, 1]
    N, D = Yt.shape
    V, W, S = args.V, args.V - 1, args.S

    def size(K: int) -> int:
        """Images held by each of K nodes."""
        return max(S, args.budget // K) if args.budget else S
    util = Utilization(device)

    # (the nodes at the current depth: walls, seeds, held images; each tracked image's node)
    node_of = torch.zeros(N, dtype=torch.long, device=device)
    wn = torch.zeros(1, 0, D, dtype=torch.float16, device=device)
    wb = torch.zeros(1, 0, device=device)
    seeds = [args.seed & MASK]
    codes = torch.zeros(N, args.depths, dtype=torch.uint8)
    records: dict = dict(kind="gentree", args=vars(args), depths=[])
    last = [time.time()]

    def refill(depth: int, keep: torch.Tensor, kept_n: torch.Tensor, what: str) -> tuple[torch.Tensor, dict]:
        """Fill each node at depth up to its size, in place: keep [K, size, D] (float16) holds its kept ones first
        (kept_n [K] of them); the rest are drawn by model depth in the node, from noise seeded by the node's path
        (all of a node's noise drawn at once, when its first draw comes up)."""
        K, Sk = len(kept_n), keep.shape[1]
        need = (Sk - kept_n).tolist()
        corr = model(depth)
        rows = [torch.full((m,), k, dtype=torch.long, device=device) for k, m in enumerate(need) if m > 0]
        slots = [torch.arange(int(kept_n[k]), Sk, device=device) for k in range(K) if need[k] > 0]
        st = dict(drawn=0, inside=1.0, draw_s=0.0)
        if not rows:
            return keep, st
        rows_t, slot_t = torch.cat(rows), torch.cat(slots)
        t0 = time.time()
        cache: dict[int, torch.Tensor] = {}
        bad = 0
        for i in range(0, len(rows_t), args.gen_batch):
            r, sl = rows_t[i:i + args.gen_batch], slot_t[i:i + args.gen_batch]
            nodes, counts = torch.unique_consecutive(r, return_counts=True)
            zs, at = [], 0
            for k, c in zip(nodes.tolist(), counts.tolist()):
                if k not in cache:
                    g = torch.Generator(device=device).manual_seed(seeds[k])
                    cache[k] = torch.randn((need[k], 3, 32, 32), device=device, generator=g)
                j = sl[at:at + c] - int(kept_n[k])
                zs.append(cache[k][j])
                if int(sl[at + c - 1]) == Sk - 1:
                    del cache[k]
                at += c
            n_, b_ = wn[r], wb[r]
            walls = (n_, b_, ages(depth, W, len(r), device))
            y = sample_projected(run_base, corr, walls, len(r), args.steps, None, amp, device,
                                 noise=torch.cat(zs)).flatten(1)
            if depth > 0:
                d = torch.bmm(n_.float(), y[..., None]).squeeze(-1) - b_
                bad += int((d > 1e-4).any(1).sum())
            keep[r, sl] = y.half()
            if time.time() - last[0] > 20:
                last[0] = time.time()
                done = i + len(r)
                el = time.time() - t0
                log.detail(f"  {what}: {done} of {len(rows_t)} draws in {K} nodes, {el:.0f}s, "
                           f"about {el / done * (len(rows_t) - done):.0f}s more")
        st.update(drawn=len(rows_t), inside=1 - bad / len(rows_t), draw_s=time.time() - t0)
        return keep, st

    enc: CentroidFlow | None = None
    own = torch.zeros(1, D, device=device)  # (each node's own centroid: its parent's centroid for it)
    if args.encoder:
        saved = torch.load(args.encoder, map_location=device, weights_only=False)
        enc = CentroidFlow(**saved["config"]).to(device)
        enc.load_state_dict(saved["state_dict"])
        enc.eval().requires_grad_(False)
        root_C = torch.load(args.root_tree, map_location=device, weights_only=False)["centroids"][:1].float()
        held = torch.zeros(1, 1, D, dtype=torch.float16, device=device)
        records["root"] = dict(leaf=base_leaf[0])
        log(f"encoder {args.encoder} (chunk {saved.get('chunk')}, val {saved.get('val')}), {args.enc_steps} "
            f"Euler steps a split; the root splits by {args.root_tree}'s centroids")
    else:
        # depth 0: the root's draws (the base alone)
        held, st0 = refill(0, torch.zeros(1, size(1), D, dtype=torch.float16, device=device),
                           torch.zeros(1, dtype=torch.long, device=device), "root")
        root = dict(refilled=float(((held[0].float().mean(0) - Yt) ** 2).mean() / 4), leaf=base_leaf[0])
        records["root"] = root
        log(f"depth 0: {held.shape[1]} draws by the base in {st0['draw_s']:.0f}s; their mean's test mse "
            f"{root['refilled']:.6f} (1041b's root mean {root['leaf']:.6f})")

    def plot():
        ds = records["depths"]
        if not ds:
            return
        bits = [d["bits"] for d in ds]
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        a = ax[0, 0]
        a.plot(bits, [d["centroid"] for d in ds], "-", color="C0", label="new tree, child centroid")
        a.plot(bits, [d["refilled"] for d in ds], "-", color="C2", label="new tree, mean of the child's images")
        a.plot(bits, [d["leaf_1041b"] for d in ds], "k--", label="1041b tree, leaf mean (baseline)")
        dd = [(d["bits"], d["dec_1054d"]) for d in ds if d.get("dec_1054d")]
        if dd:
            a.plot(*zip(*dd), ":", color="C3", label="1041b's cells, flow decoder (1054d)")
        a.set_yscale("log")
        a.set_xlabel("bits")
        a.set_ylabel("test mse")
        a.set_title("Test mse by bits")
        a.legend(fontsize=8)
        a.grid(alpha=0.3, which="both")
        a = ax[0, 1]
        for key, c, lab in (("centroid", "C0", "child centroid"), ("refilled", "C2", "mean of the child's images")):
            a.plot(bits, [100 * (d[key] / d["leaf_1041b"] - 1) for d in ds], color=c, label=f"new tree, {lab}")
        if dd:
            a.plot([b for b, _ in dd], [100 * (v / next(x["leaf_1041b"] for x in ds if x["bits"] == b) - 1)
                                        for b, v in dd], ":", color="C3", label="1041b's cells, flow decoder")
        a.axhline(0, color="k", lw=0.8)
        a.set_xlabel("bits")
        a.set_ylabel("% vs 1041b leaf mean")
        a.set_title("Test mse vs the 1041b tree at the same bits (below 0: better)")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
        a = ax[1, 0]
        ks = [d["d"] for d in ds]
        a.bar(ks, [d["draw_s"] for d in ds], color="C0", label="drawing")
        a.bar(ks, [d["kmeans_s"] for d in ds], bottom=[d["draw_s"] for d in ds], color="C1", label="k-means")
        a.bar(ks, [d["seconds"] - d["draw_s"] - d["kmeans_s"] for d in ds],
              bottom=[d["draw_s"] + d["kmeans_s"] for d in ds], color="C7", label="other")
        a.set_xlabel("depth")
        a.set_ylabel("seconds")
        a.set_title("Seconds per depth")
        a.legend(fontsize=8)
        a2 = a.twinx()
        a2.plot(ks, [d["nodes"] for d in ds], "k.-", ms=3)
        a2.set_ylabel("nodes reached")
        a = ax[1, 1]
        a.plot(ks, [100 * d["kept"] for d in ds], color="C0", label="child's images kept from the parent (%)")
        a.plot(ks, [100 * d["draws_inside"] for d in ds], color="C2", label="fresh draws inside their node")
        a.plot(ks, [100 * d["empty"] for d in ds], color="C3", label="nodes with an empty cluster")
        a.set_xlabel("depth")
        a.set_ylabel("%")
        a.set_ylim(-2, 102)
        a.set_title("Draws kept, in the cell, empty clusters")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "run.png"), dpi=90)
        plt.close(fig)
        with open(os.path.join(out, "records.json"), "w") as f:
            json.dump(records, f)

    for k in range(args.depths):
        t_depth = time.time()
        m = k + 1
        K = len(seeds)
        # 1. every node's centroids: k-means on its images, or the encoder's
        t0 = time.time()
        Sk = held.shape[1]
        lab = None
        if enc is not None:
            if k == 0:
                C = root_C
            else:
                outs = []
                for i in range(0, K, 128):
                    j = torch.arange(i, min(i + 128, K), device=device)
                    z = torch.stack([torch.randn(V, D, device=device, generator=torch.Generator(device=device)
                                                 .manual_seed(seeds[int(a)] ^ 0x2545F491)) for a in j.tolist()])
                    walls = (wn[j], wb[j], ages(k, W, len(j), device))
                    dep = torch.full((len(j),), k, device=device)
                    outs.append(sample_centroids(enc, own[j], dep, walls, z, args.enc_steps, amp).clamp(-1, 1))
                C = torch.cat(outs)
            empty = 0.0
        else:
            U = torch.stack([torch.rand(V, generator=torch.Generator().manual_seed(s ^ 0x5DEECE66D)) for s in seeds]).to(device)
            ch = max(1, 65536 // Sk)  # (nodes at a time: [nodes, Sk, D] float32 temporaries)
            C = torch.cat([kmeans(held[i:i + ch].float(), U[i:i + ch], args.lloyd) for i in range(0, K, ch)])
            lab = torch.cat([nearest(held[i:i + ch].float(), C[i:i + ch]) for i in range(0, K, ch)])  # [K, Sk]
            cnt = F.one_hot(lab, V).sum(1)  # [K, V]
            empty = float((cnt == 0).any(1).float().mean())
        kmeans_s = time.time() - t0
        # 2. each image's child: its node's nearest centroid
        Cn = C[node_of]  # [N, V, D]
        v = (Cn.square().sum(-1) - 2 * torch.einsum("nd,nvd->nv", Yt, Cn)).argmin(-1)
        codes[:, k] = v.to(torch.uint8).cpu()
        centroid_mse = float(((Cn[torch.arange(N, device=device), v] - Yt) ** 2).mean() / 4)
        # 3. the children reached: walls, seeds, the parent's images kept
        pair = node_of * V + v
        uniq, new_of = torch.unique(pair, return_inverse=True)
        par, cv = uniq // V, uniq % V
        n_new, b_new = bisectors(C[par], cv)
        wn = torch.cat([wn[par], n_new], 1)
        wb = torch.cat([wb[par], b_new], 1)
        seeds = [child_seed(seeds[int(a)], int(b)) for a, b in zip(par.tolist(), cv.tolist())]
        K2 = len(uniq)
        own = C[par, cv].float()
        if lab is not None:
            S2 = size(K2)
            keep = torch.zeros(K2, S2, D, dtype=torch.float16, device=device)
            mine = lab[par] == cv[:, None]  # [K2, Sk]: the parent's images in this child
            kept_n = mine.sum(1).clamp(max=S2)
            order = torch.argsort((~mine).to(torch.int8), dim=1, stable=True)[:, :S2]  # (kept ones first)
            T = order.shape[1]
            for i in range(0, K2, 64):  # (a few nodes at a time: the gather is [nodes, T, D])
                keep[i:i + 64, :T] = held[par[i:i + 64, None], order[i:i + 64]]
                keep[i:i + 64, :T] *= (torch.arange(T, device=device)[None] < kept_n[i:i + 64, None])[..., None]
            del held
        else:
            S2, keep = 1, torch.zeros(K2, 1, D, dtype=torch.float16, device=device)
            kept_n = torch.zeros(K2, dtype=torch.long, device=device)
        torch.save(dict(centroids=C.half().cpu(), parent=par.cpu(), child=cv.cpu(), seeds=torch.tensor(seeds)),
                   os.path.join(out, "tree", f"d{m:03d}.pt"))
        node_of = new_of
        img_in = torch.bmm(wn[node_of].float(), Yt[..., None]).squeeze(-1) - wb[node_of]
        img_inside = float((img_in <= 1e-4).all(1).float().mean())
        # 4. top up to S images by model m (none with the encoder: its reconstruction is the child centroid)
        if lab is not None:
            held, st = refill(m, keep, kept_n, f"depth {m} refill")
            means = torch.cat([held[i:i + 256].float().mean(1) for i in range(0, K2, 256)])  # [K2, D]
        else:
            st = dict(drawn=0, inside=1.0, draw_s=0.0)
            held, means = keep, own
        refilled_mse = float(((means[node_of] - Yt) ** 2).mean() / 4)
        took = time.time() - t_depth
        rec = dict(d=m, bits=m * math.log2(V), nodes=K2, parents=K, centroid=centroid_mse, refilled=refilled_mse,
                   leaf_1041b=base_leaf.get(m), dec_1054d=base_dec.get(m), kept=float((kept_n.float() / S2).mean()),
                   held=S2, held_parent=Sk,
                   empty=empty, img_inside=img_inside, draws_inside=st["inside"], drawn=st["drawn"],
                   draw_s=st["draw_s"], kmeans_s=kmeans_s, seconds=took, run_seconds=time.time() - began,
                   util=util.mean(t_depth))
        records["depths"].append(rec)
        lf = rec["leaf_1041b"]
        vs = (lambda x: f" ({100 * (x / lf - 1):+.1f}% vs 1041b)") if lf else (lambda x: "")
        dec = f"; 1054d's decoder in 1041b's cells {rec['dec_1054d']:.6f}{vs(rec['dec_1054d'])}" if rec["dec_1054d"] else ""
        kept = float((kept_n.float() / S2).mean())
        log(f"depth {m} done ({m * math.log2(V):.0f} bits): {K2} nodes; test mse child centroid {centroid_mse:.6f}"
            f"{vs(centroid_mse)}, mean of the child's {S2} images {refilled_mse:.6f}{vs(refilled_mse)}; 1041b leaf "
            f"{lf if lf is None else f'{lf:.6f}'}{dec}; split {Sk} images a node; kept {100 * kept:.0f}% of the child's {S2} from the parent, "
            f"{st['drawn']} fresh draws ({100 * st['inside']:.1f}% inside); images inside their cell "
            f"{100 * img_inside:.1f}%; nodes with an empty cluster {100 * empty:.1f}%; {took:.0f}s (drawing "
            f"{st['draw_s']:.0f}s, k-means {kmeans_s:.1f}s); run {(time.time() - began) / 3600:.2f} h")
        if m % args.qa_every == 0 or m == args.depths or m == 1:
            n8 = 8
            rows_ = (("original", Yt[:n8]), ("child centroid", Cn[torch.arange(n8, device=device), v[:n8]]),
                     (f"mean of {S2}", means[node_of[:n8]]), ("one draw in the cell", held[node_of[:n8], S2 - 1]))
            if lab is None:
                rows_ = rows_[:2]
            fig, ax = plt.subplots(len(rows_), n8, figsize=(n8 * 1.3, len(rows_) * 1.35), squeeze=False)
            for r, (lab_, x) in enumerate(rows_):
                for i in range(n8):
                    ax[r, i].axis("off")
                    ax[r, i].imshow(((x[i].float().view(3, 32, 32).clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy(),
                                    interpolation="nearest")
                ax[r, 0].set_title(lab_, fontsize=8, loc="left")
            fig.suptitle(f"new tree, depth {m} ({m * math.log2(V):.0f} bits)", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "qa", f"d{m:03d}.png"), dpi=90)
            plt.close(fig)
        plot()
        torch.save(dict(args=vars(args), codes=codes[:, :m].clone()), os.path.join(out, "tree", "codes.pt"))
    log(f"done: {args.depths} depths in {(time.time() - began) / 3600:.2f} h")


if __name__ == "__main__":
    main()
