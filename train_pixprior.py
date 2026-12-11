"""A cross-entropy prior over tree tokens that sees the decoded candidates (the user, 11-20): at each node the V
children (the prefix's reconstruction plus each candidate) are decoded to pixels by the outer decoder, a small conv
net with a depth embedding (train_seqgan.py's DepthResDisc, from scratch: no pretrained weights) gives each child a
logit, and p(token = v | prefix) = softmax over the children. Trained by token cross-entropy on the training images'
tree codes; pixels only (the user's choice: no latent inputs, no base prior).

Data: every training image's code at --depths-per-image random depths, each kept as its V children's latents and its
token; every epoch the examples of the next --refresh images are replaced by fresh depths (the tree re-codes them),
so the net does not see one fixed set. An epoch is --examples-per-epoch examples; then the val cross-entropy
(val images at --val-depths random depths each) is checked, early-stopped with --patience. Val bits per image are
estimated as K times the mean bits per token; with --compare (a RemPrior) its bits on the same val examples beside.

At the end --sample codes are drawn from the prior (each depth: the children decoded and scored) to samples.pt
(real val + test codes beside, for rejudge.py and fid_judge.py).

run.log: a line per epoch (train and val bits, seconds by part); run.png from the start, refreshed every epoch: bits
per image (train at mid-epoch, val, and --compare's), seconds per epoch, and the latest samples (drawn every
--qa-every epochs) above their closest training images. Kept: pixprior.pt (the net, best val), samples.pt.

Run from the repo: python train_pixprior.py --tree artifacts/675-vway-V8-cifar-save-l40s --depths 512 --bf16 --compile
    --compare artifacts/842-remprior-c128b8-tokw300/prior.pt
"""

import argparse
import copy
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.components import Utilization  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
from dvae.remprior import RemPrior  # noqa: E402
from dvae.vprior import CodeQA, NodeInputs  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import load_prior  # noqa: E402
from train_depthwise import Codes  # noqa: E402
from train_seqgan import make_disc  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True)
    p.add_argument("--depths", type=int, required=True)
    p.add_argument("--compare", default=None, help="a RemPrior whose val bits are reported on the same examples")
    p.add_argument("--train", type=int, default=None, help="training images (default: all)")
    p.add_argument("--depths-per-image", type=int, default=16)
    p.add_argument("--refresh", type=int, default=2000, help="images re-coded at fresh depths every epoch")
    p.add_argument("--val", type=int, default=2000)
    p.add_argument("--val-depths", type=int, default=32)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--batch", type=int, default=256, help="examples (nodes) per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True,
                   help="a node's children mirrored together at random")
    p.add_argument("--examples-per-epoch", type=int, default=65536)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--max-epochs", type=int, default=300)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--sample", type=int, default=15000, help="codes drawn from the prior at the end")
    p.add_argument("--chunk", type=int, default=1000, help="codes sampled at once")
    p.add_argument("--qa-every", type=int, default=5)
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--code-batch", type=int, default=2500, help="images coded through the tree at once")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_pixprior.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()
    util = Utilization(device)
    torch.backends.cudnn.benchmark = True

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    tree = VTree(args.tree, device, args.depths, node_batch=2048)
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    C, H, W = shape = tuple(lat["shape"])
    D = C * H * W
    Wn = 16
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    lmean = lat["mean"].to(device)[None, :, None, None]
    lstd = lat["std"].to(device)[None, :, None, None]
    qa.model.decoder.eval()
    for q_ in qa.model.decoder.parameters():
        q_.requires_grad_(False)
    decoder = torch.compile(qa.model.decoder) if args.compile else qa.model.decoder
    compare: RemPrior | None = None
    if args.compare:
        loaded, _ = load_prior(args.compare, device)
        assert isinstance(loaded, RemPrior)
        compare = loaded.eval()
        Wn = compare.window

    def images(z):
        """Latents [n, D] -> images [n, 3, h, w] in [-1, 1], no gradient."""
        with torch.no_grad(), amp():
            return (decoder(z.float().view(-1, C, H, W) / lat["scale"] * lstd + lmean).clamp(0, 1) * 2 - 1)

    net = make_disc(K, args.channels, in_channels=6).to(device)  # (the parent's image and a child's difference;
    # its head starts at zero: uniform over the children)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    fwd = torch.compile(net) if args.compile else net

    def child_logits(parent, cands, dep, model=fwd, flip=False):
        """Parents [n, D] and their candidates [n, V, D] at depths dep [n] (1..K) -> logits [n, V]. Each child is
        seen as the parent's image beside its difference from it, the node's V differences scaled to unit rms
        (siblings decode to nearly the same image: 912's first version, scoring child images alone, stayed uniform)."""
        n = len(parent)
        pimg = images(parent)  # [n, 3, h, w]
        cimg = images((parent[:, None].float() + cands.float()).reshape(n * V, D)).view(n, V, *pimg.shape[1:])
        diff = cimg - pimg[:, None]
        diff = diff / diff.square().mean((1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)
        x = torch.cat([pimg[:, None].expand_as(diff), diff], 2)  # [n, V, 6, h, w]
        if flip:
            m = torch.rand(n, device=device, generator=gen) < 0.5
            x = torch.where(m[:, None, None, None, None], x.flip(-1), x)
        j = (dep - 1).repeat_interleave(V)
        with amp():
            return model(x.reshape(n * V, *x.shape[2:]).float(), j).float().view(n, V)

    @torch.no_grad()
    def code_examples(X, deps, with_compare=False):
        """Images X [n, D] coded through the tree; at depths deps [n, S] (1..K): the parents' latents [n, S, D] and
        candidates [n, S, V, D] (float16), tokens [n, S], and (with_compare) --compare's log probabilities."""
        n, S = deps.shape
        par = torch.zeros(n, S, D, dtype=torch.float16, device=device)
        kids = torch.zeros(n, S, V, D, dtype=torch.float16, device=device)
        toks = torch.zeros(n, S, dtype=torch.long, device=device)
        lpc = torch.zeros(n, S, V, device=device) if with_compare else None
        for s in range(0, n, args.code_batch):
            r = torch.arange(s, min(n, s + args.code_batch), device=device)
            codes = Codes(tree, X[r], len(r), Wn)
            jw = torch.arange(Wn, device=device)
            for d0 in range(K):
                codes.answers(d0)
                assert codes.cands is not None and codes.parts is not None
                hit = (deps[r] == d0 + 1).nonzero()
                cells = codes.nearest_cells()
                if len(hit):
                    i, c = hit[:, 0], hit[:, 1]
                    par[r[i], c] = codes.mean[i].half()
                    kids[r[i], c] = codes.cands[i]
                    toks[r[i], c] = cells[i]
                    if lpc is not None and compare is not None:
                        m = len(i)
                        valid = (jw >= Wn - min(d0, Wn)).expand(m, -1)
                        dd = torch.full((m,), d0, dtype=torch.long, device=device)
                        x = NodeInputs(codes.cands[i].float(), codes.win[i].float(), valid, codes.mean.new_zeros(m, D),
                                       dd.bool(), codes.mean[i], dd, codes.parts[i].float(), None)
                        with amp():
                            lpc[r[i], c] = compare(x).float().log_softmax(-1)
                codes.descend(cells)
        return par, kids, toks, lpc

    def rand_depths(n, S):
        return torch.randint(1, K + 1, (n, S), device=device, generator=gen)

    t0 = time.time()
    Xtr = lat["train"].flatten(1)[:args.train].float().to(device)
    Xva = lat["val"].flatten(1)[:args.val].float().to(device)
    S = args.depths_per_image
    dep_tr = rand_depths(len(Xtr), S)
    par_tr, kids_tr, tok_tr, _ = code_examples(Xtr, dep_tr)
    t1 = time.time()
    dep_va = rand_depths(len(Xva), args.val_depths)
    par_va, kids_va, tok_va, lp_cmp = code_examples(Xva, dep_va, with_compare=compare is not None)
    cmp_bits = None
    if lp_cmp is not None:
        cmp_bits = -lp_cmp.gather(-1, tok_va[..., None]).mean().item() / LN2 * K
    log(f"examples: {len(Xtr)} training images at {S} random depths ({t1 - t0:.0f}s), {len(Xva)} val images at "
        f"{args.val_depths} ({(kids_tr.numel() + kids_va.numel() + par_tr.numel()) * 2 / 2**30:.1f} GiB of latents); tree "
        f"{args.tree}, {K} depths, V = {V}; net {sum(q.numel() for q in net.parameters()):,} parameters"
        + (f"; --compare's val bits per image on these examples {cmp_bits:.1f}" if cmp_bits is not None else ""))

    @torch.no_grad()
    def val_bits(model):
        model.eval()
        tot, cnt = 0.0, 0
        pf, kf, tf, df = par_va.view(-1, D), kids_va.view(-1, V, D), tok_va.view(-1), dep_va.view(-1)
        for s in range(0, len(kf), 2048):
            lg = child_logits(pf[s:s + 2048], kf[s:s + 2048], df[s:s + 2048], model).log_softmax(-1)
            tot -= lg.gather(-1, tf[s:s + 2048, None]).sum().item()
            cnt += len(lg)
        return tot / cnt / LN2 * K

    @torch.no_grad()
    def sample(n, model):
        """n codes drawn from the prior: their latents [n, D]."""
        model.eval()
        outs = []
        for s in range(0, n, args.chunk):
            m = min(args.chunk, n - s)
            codes = Codes(tree, None, m, Wn)
            for d0 in range(K):
                codes.answers(d0)
                assert codes.cands is not None
                lg = child_logits(codes.mean, codes.cands, torch.full((m,), d0 + 1, device=device), model)
                codes.descend(torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0])
            outs.append(codes.mean.clone())
        return torch.cat(outs)

    records: dict = dict(args=vars(args), K=K, compare_bits=cmp_bits, epochs=[])
    shown: dict = {}

    def refresh_plot():
        with open(os.path.join(out, "records.json"), "w") as f:
            json.dump(records, f)
        plot(records, shown, os.path.join(out, "run.png"))

    v0 = val_bits(net)
    best = (v0, 0, copy.deepcopy(net.state_dict()))
    records["epochs"].append(dict(e=0, train=None, val=v0))
    log(f"start: val bits per image {v0:.1f} (uniform: {K * math.log2(V):.1f})")
    refresh_plot()
    nex = len(Xtr) * S
    stream = torch.empty(0, dtype=torch.long, device=device)
    cursor = 0
    e = 0
    for e in range(1, args.max_epochs + 1):
        te = time.time()
        if args.hours is not None and te - began > args.hours * 3600:
            log(f"past {args.hours} h: done")
            break
        # refresh: the next --refresh images re-coded at fresh depths
        tr0 = time.time()
        if args.refresh > 0:
            r = (cursor + torch.arange(args.refresh, device=device)) % len(Xtr)
            cursor = (cursor + args.refresh) % len(Xtr)
            dnew = rand_depths(len(r), S)
            p_, k_, t_, _ = code_examples(Xtr[r], dnew)
            par_tr[r], kids_tr[r], tok_tr[r], dep_tr[r] = p_, k_, t_, dnew
        t_refresh = time.time() - tr0
        tt = time.time()
        net.train()
        tl = torch.zeros((), device=device)
        nb = 0
        for b in range(0, args.examples_per_epoch, args.batch):
            if len(stream) < args.batch:
                stream = torch.cat([stream, torch.randperm(nex, device=device, generator=gen)])
            idx, stream = stream[:args.batch], stream[args.batch:]
            i, c = idx // S, idx % S
            lg = child_logits(par_tr[i, c], kids_tr[i, c], dep_tr[i, c], fwd, flip=args.flip)
            loss = F.cross_entropy(lg, tok_tr[i, c])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.detach()
            nb += 1
        train_bits = tl.item() / nb / LN2 * K
        t_train = time.time() - tt
        tv = time.time()
        vb = val_bits(net)
        t_val = time.time() - tv
        better = vb < best[0]
        if better:
            best = (vb, e, copy.deepcopy(net.state_dict()))
            torch.save(dict(state_dict=net.state_dict(), K=K, V=V, channels=args.channels, arch="res", args=vars(args)),
                       os.path.join(out, "pixprior.pt"))
        t_qa = 0.0
        if e % args.qa_every == 0:
            tq = time.time()
            z = sample(args.qa_n, net)
            near, _ = qa.nearest(z)
            shown.update(epoch=e, images=qa.decode(z), nearest=near)
            t_qa = time.time() - tq
        records["epochs"].append(dict(e=e, train=train_bits, val=vb, util=util.mean(te),
                                      timing=dict(refresh=t_refresh, train=t_train, val=t_val, qa=t_qa)))
        refresh_plot()
        log(f"epoch {e}: bits per image train {train_bits:.1f}, val {vb:.1f}{' *' if better else '  '}"
            + (f" (--compare {cmp_bits:.1f})" if cmp_bits is not None else "")
            + f"; {time.time() - te:.0f}s (re-coding {t_refresh:.0f}, training {t_train:.0f}, val {t_val:.0f}, "
              f"samples {t_qa:.0f})")
        if e - best[1] >= args.patience:
            break
    net.load_state_dict(best[2])
    log(f"best val bits per image {best[0]:.1f} at epoch {best[1]} of {e}"
        + (f" (--compare {cmp_bits:.1f})" if cmp_bits is not None else ""))

    if args.sample > 0:
        ts = time.time()
        Zr = torch.cat([lat["val"].float().flatten(1), lat["test"].float().flatten(1)])[:args.sample].to(device)
        real = torch.cat([Zr[i:i + 1000] - tree.code(Zr[i:i + 1000], K)[0].R for i in range(0, len(Zr), 1000)])
        zs = []
        for s in range(0, args.sample, 3000):
            zs.append(sample(min(3000, args.sample - s), net))
            log.detail(f"    sampling: {s + len(zs[-1])} of {args.sample} codes, {(time.time() - ts) / 60:.1f} min")
        z = torch.cat(zs)
        torch.save({"shape": list(shape), "real": real.half().cpu(), "pixprior": z.half().cpu()},
                   os.path.join(out, "samples.pt"))
        near, nd = qa.nearest(z[:args.qa_n])
        shown.update(epoch=best[1], images=qa.decode(z[:args.qa_n]), nearest=near)
        refresh_plot()
        _, nd_all = qa.nearest_dist(z[:500])
        log(f"{len(z)} codes sampled in {(time.time() - ts) / 60:.1f} min; median distance to the closest training "
            f"image {nd_all.median().item():.4f} (val images' {qa.val_nn:.4f})")
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def plot(records: dict, shown: dict, path: str):
    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.8))
    ax_b, ax_t = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    es = records["epochs"]
    if es:
        ax_b.plot([r["e"] - 0.5 for r in es if r["train"] is not None], [r["train"] for r in es if r["train"] is not None],
                  color=COMPONENT_COLORS["train"], linewidth=1.0, label="train (the epoch's mean: at its middle)")
        ax_b.plot([r["e"] for r in es], [r["val"] for r in es], color=COMPONENT_COLORS["val"], linewidth=1.0,
                  marker=".", label="val")
        if records.get("compare_bits") is not None:
            ax_b.axhline(records["compare_bits"], color=INK, linestyle="--", linewidth=0.8,
                         label="--compare (842) on the same val examples")
        vals = [r["val"] for r in es[1:]] or [es[0]["val"]]
        lo = min(vals + ([records["compare_bits"]] if records.get("compare_bits") else []))
        ax_b.set_ylim(lo - 20, max(vals) + 20)
        ax_b.legend(frameon=False, labelcolor=INK, fontsize=8)
        timed = [r for r in es if "timing" in r]
        if timed:
            x = np.array([r["e"] for r in timed])
            bottom = np.zeros(len(timed))
            for part, color in (("refresh", MUTED), ("train", COMPONENT_COLORS["train"]), ("val", COMPONENT_COLORS["val"]),
                                ("qa", COMPONENT_COLORS["test"])):
                ys = np.array([r["timing"][part] for r in timed])
                ax_t.bar(x, ys, bottom=bottom, color=color, width=1.0,
                         label=dict(refresh="re-coding examples", qa="QA samples").get(part, part))
                bottom += ys
            busy = [(r["e"], r["util"]) for r in timed if r.get("util") is not None]
            if busy:
                twin = ax_t.twinx()
                twin.plot(*zip(*busy), color=INK, linewidth=0.8)
                twin.set_ylim(0, 105)
                twin.set_ylabel("GPU % busy (line)", color=MUTED)
                twin.tick_params(colors=MUTED)
            ax_t.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    _style(ax_b, "Bits per image (K x mean bits per token)", "epoch", "bits")
    _style(ax_t, "Seconds per epoch by part", "epoch", "seconds")
    ax_q = fig.add_subplot(grid[1, :])
    if shown:
        ax_q.imshow(_rows_grid([shown["images"].numpy(), shown["nearest"].numpy()]), interpolation="nearest")
        ax_q.set_title(f"Samples from the prior (epoch {shown['epoch']}, top) above their closest training images",
                       loc="left", fontsize=11, color=INK)
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for side in ax_q.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
