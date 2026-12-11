"""How much a full-code discriminator can improve a prior's samples: discriminator resampling.

A discriminator's logit l(z) estimates log p_real(z) / p_fake(z), so a pool of the prior's samples reweighted by
exp(l) is (in the limit of a large pool) a sample of p_real; selecting from the pool by the weights exp(beta l) is
sampling-importance-resampling, and beta = 0 is a random subset (the control). Unlike a prefix discriminator guiding
the tree's tokens (train_guide.py, train_distill.py), this one sees only whole codes, as the fresh judge does, so it
asks whether the discriminator's signal helps at all, before any question of passing it down the tree.

Steps: real = training images coded by the tree (never val, which the judge's real side is); a discriminator
(judge_prior.py's LatentDisc) trains by cross-entropy on real against --disc-n of the pool's samples, early-stopped on
a held-out tenth of each; it scores the rest of the pool; for each beta in --betas, --n codes are taken from the rest
without replacement by Gumbel top-k on beta l, and each selection is judged by train_guide.py's cross-validated fresh
judge against the pool's real val codes, with its samples' median distance to the closest training image (a
discriminator trained on training codes could favour copies of them) and their coverage and density of real val codes
in the latents (a selection could drop modes: coverage falls).

What the run keeps (artifacts/<job>/): run.log, run.full.log, records.json, disc.pt, samples.pt (real and each beta's
selection, float16: rejudge.py), tokens.pt (each selection's token paths, if the pool's were saved), run.png (the discriminator's curves, judge accuracy and nearest distance by beta, the
pool's logits, and the beta = 0 and the best beta's samples above their closest training images).

Run from the repo: python resample.py --samples artifacts/<judge_prior job>/samples.pt --key t1 --tree
artifacts/<inner job> --depths 512
"""

import argparse
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
from dvae.vprior import CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import LatentDisc  # noqa: E402
from train_guide import judge  # noqa: E402
from train_remprior import flipped_latents  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", required=True, help="a samples.pt (judge_prior.py's): real val codes and the pool")
    p.add_argument("--key", default="t1", help="the pool's key in it")
    p.add_argument("--tree", required=True, help="the tree that coded them (for the real training codes)")
    p.add_argument("--depths", type=int, required=True, help="the depths the pool's codes have (the prior's run's)")
    p.add_argument("--real-n", type=int, default=20000, help="training images coded as the discriminator's real side")
    p.add_argument("--disc-n", type=int, default=20000, help="pool samples the discriminator trains on")
    p.add_argument("--n", type=int, default=10000, help="codes selected for each beta")
    p.add_argument("--betas", default="0,0.5,1,2,4")
    p.add_argument("--flip", action="store_true", help="the discriminator's real side also holds the mirrored "
                   "training images (as train_remprior.py --flip encodes them), coded by the tree")
    p.add_argument("--judge-test", action="store_true", help="the judge's real side: val and test images (15k on "
                   "CIFAR-10), not val alone (5k), for a judge that can rank selections it cannot otherwise tell apart")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--max-epochs", type=int, default=300)
    p.add_argument("--judge-patience", type=int, default=20)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== resample.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    codes = torch.load(args.samples, map_location="cpu")
    shape, real_val, pool = tuple(codes["shape"]), codes["real"], codes[args.key].float()
    C, H, W = shape
    perm = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed))
    pool = pool[perm]
    fake_d, rest = pool[:args.disc_n], pool[args.disc_n:]
    tokens_pt = os.path.join(os.path.dirname(args.samples), "tokens.pt")  # (the pool's token paths, if saved)
    rest_paths = None
    if os.path.exists(tokens_pt):
        saved = torch.load(tokens_pt, map_location="cpu")
        if args.key in saved:
            rest_paths = saved[args.key][perm][args.disc_n:]
    assert len(rest) >= args.n, f"{len(pool)} pool codes: {args.disc_n} for the discriminator leaves too few"
    tree = VTree(args.tree, device, args.depths)
    qa = CodeQA(tree, 1, args.data_root, args.seed)
    Zt = qa.lat["train"].float().flatten(1)
    if args.flip:  # (the mirrored training images too: twice the real codes, so a less overfitted discriminator)
        Zt = torch.cat([Zt, flipped_latents(qa, qa.lat, args.data_root, device, log).float()])
    Zt = Zt[torch.randperm(len(Zt), generator=torch.Generator().manual_seed(args.seed + 1))[:args.real_n]]

    def coded(Z, what):
        got = []
        for i in range(0, len(Z), args.chunk):
            X = Z[i:i + args.chunk].to(device)
            g, _ = tree.code(X, tree.K)
            got.append((X - g.R).cpu())
            log.detail(f"    real: coded {min(i + args.chunk, len(Z))} of {len(Z)} {what} images")
        return torch.cat(got)

    real_t = coded(Zt, "training")
    if args.judge_test:  # (the judge's real side grows: val then test images, all unseen by the discriminator)
        real_val = torch.cat([real_val.float(), coded(qa.lat["test"].float().flatten(1), "test")]).half()
    log(f"pool {args.samples}:{args.key}: {len(pool)} samples, {len(fake_d)} for the discriminator and {len(rest)} "
        f"to select from; {len(real_t)} training images coded to depth {tree.K} as real; {len(real_val)} real "
        f"codes (val{' and test' if args.judge_test else ''}) for the judge; {time.time() - began:.0f}s")

    # the discriminator: real training codes against the pool's first disc_n, a tenth of each held out
    hr, hf = len(real_t) // 10, len(fake_d) // 10
    tr_x = torch.cat([real_t[hr:], fake_d[hf:]]).view(-1, C, H, W).to(device)
    tr_y = torch.cat([torch.ones(len(real_t) - hr), torch.zeros(len(fake_d) - hf)]).to(device)
    ho_r, ho_f = real_t[:hr].view(-1, C, H, W).to(device), fake_d[:hf].view(-1, C, H, W).to(device)
    net = LatentDisc(C, args.channels, args.dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)

    @torch.no_grad()
    def held():
        net.eval()
        sr, sf = net(ho_r), net(ho_f)
        net.train()
        return dict(loss=(F.softplus(-sr).mean() + F.softplus(sf).mean()).item(),
                    log_trust=F.logsigmoid(sf).mean().item(),
                    acc=0.5 * ((sr > 0).float().mean() + (sf < 0).float().mean()).item())

    history = []
    best = (float("inf"), 0, net.state_dict())
    t0 = time.time()
    for e in range(1, args.max_epochs + 1):
        order = torch.randperm(len(tr_x), device=device)
        tot = 0.0
        for s in range(0, len(order), args.batch):
            j = order[s:s + args.batch]
            loss = F.binary_cross_entropy_with_logits(net(tr_x[j]), tr_y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        h = dict(epoch=e, train=tot / len(order), **held())
        history.append(h)
        log(f"discriminator epoch {e}: held-out loss {h['loss']:.4f} (2 ln 2 = {2 * LN2:.4f}), accuracy "
            f"{h['acc'] * 100:.1f}%, log trust {h['log_trust']:.4f}; train loss {h['train']:.4f}; "
            f"{time.time() - t0:.0f}s")
        if h["loss"] < best[0]:
            best = (h["loss"], e, {k: v.clone() for k, v in net.state_dict().items()})
        if e - best[1] >= args.patience:
            break
    net.load_state_dict(best[2])
    net.eval()
    torch.save(dict(state_dict=net.state_dict(), config=dict(C=C, channels=args.channels, dropout=args.dropout)),
               os.path.join(out, "disc.pt"))
    log(f"kept the discriminator of epoch {best[1]} (held-out loss {best[0]:.4f})")

    with torch.no_grad():
        logit = torch.cat([net(rest[i:i + 4096].view(-1, C, H, W).to(device)).float().cpu()
                           for i in range(0, len(rest), 4096)])
    log(f"the rest's logits: mean {logit.mean():.4f}, sd {logit.std():.4f}, min {logit.min():.4f}, max "
        f"{logit.max():.4f}")

    rv = real_val[:5000].float()
    real_cov = coverage(rv[:len(rv) // 2].to(device), rv[len(rv) // 2:].to(device))["coverage"]
    records: dict = dict(args=vars(args), disc=history, disc_epoch=best[1], real_halves_coverage=real_cov, betas={})
    picks = {}
    chosen: dict = {}  # (each selection's token paths: train_remprior.py --extra replays them)
    gen = torch.Generator().manual_seed(args.seed + 3)
    for beta in [float(b) for b in args.betas.split(",")]:
        gumbel = -torch.log(-torch.log(torch.rand(len(rest), generator=gen).clamp(1e-12, 1 - 1e-12)))
        idx = (beta * logit + gumbel).topk(args.n).indices
        z = rest[idx]
        w = (beta * logit).softmax(0)
        ess = 1 / w.square().sum().item()  # the pool's effective size under the weights
        _, nd = qa.nearest_dist(z[:2000].to(device))
        score = judge(real_val, z, shape, args.judge_patience, args.seed, device, log)
        cov = coverage(real_val[:5000].float().to(device), z[:5000].float().to(device))
        rec = dict(beta=beta, ess=ess, mean_logit=logit[idx].mean().item(), nn=nd.median().item(), **cov,
                   **{k: score[k] for k in ("acc", "acc_sd", "loss", "log_trust", "epoch")})
        records["betas"][f"{beta:g}"] = rec
        picks[beta] = z
        if rest_paths is not None:
            chosen[f"b{beta:g}"] = rest_paths[idx]
            torch.save(chosen, os.path.join(out, "tokens.pt"))
        log(f"beta {beta:g}: fresh judge accuracy {rec['acc'] * 100:.1f}% (folds' sd {rec['acc_sd'] * 100:.1f}%), "
            f"log trust {rec['log_trust']:.4f} (-ln 2 = {-LN2:.4f}); selected codes' mean logit "
            f"{rec['mean_logit']:.4f}; pool's effective size {ess:.0f} of {len(rest)}; samples' median distance to "
            f"the closest training image {rec['nn']:.4f} (val images' {qa.val_nn:.4f}); coverage of real val {cov['coverage']:.3f} "
            f"(real halves' {real_cov:.3f}), density {cov['density']:.3f}; {len(z)} samples")
        with open(os.path.join(out, "records.json"), "w") as f:
            json.dump(records, f)
        torch.save(dict(shape=list(shape), real=real_val, **{f"b{b:g}": v.half() for b, v in picks.items()}),
                   os.path.join(out, "samples.pt"))
        plot(records, picks, logit, qa, args.qa_n, device, os.path.join(out, "run.png"))
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


@torch.no_grad()
def coverage(real: torch.Tensor, fake: torch.Tensor, k: int = 5) -> dict:
    """Naeem et al.'s (2020) diversity and fidelity checks in the latents: each real code's ball reaches its k-th
    nearest real code; coverage is the share of real codes whose ball holds a fake one (mode dropping lowers it),
    density the mean number of real balls a fake code is in, over k (1 when fakes are spread as reals are)."""
    rr = torch.cdist(real, real)
    rr.fill_diagonal_(float("inf"))
    radius = rr.kthvalue(k, 1).values
    d = torch.cdist(fake, real)
    return dict(coverage=(d.min(0).values <= radius).float().mean().item(),
                density=((d <= radius[None]).float().sum(1).mean() / k).item())


def plot(records, picks, logit, qa, k, device, path):
    bs = sorted(records["betas"].values(), key=lambda r: r["beta"])
    best = min(bs, key=lambda r: r["acc"])["beta"]
    shown = [0.0] + ([best] if best != 0 else [])
    shown = [b for b in shown if b in picks]
    fig = plt.figure(figsize=(16, 5 + 2.6 * len(shown)))
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.55 * len(shown) + 0.1))
    ax_d, ax_j, ax_l = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2])
    h = records["disc"]
    ep = [r["epoch"] for r in h]
    ax_d.plot(ep, [r["loss"] for r in h], color=COMPONENT_COLORS["val"], linewidth=1.6, label="held-out loss")
    ax_d.plot(ep, [r["train"] for r in h], color=COMPONENT_COLORS["train"], linewidth=1.2, label="train loss")
    ax_d.axhline(2 * LN2, color=MUTED, linestyle=":", linewidth=1.0, label="2 ln 2")
    ax_d.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_d, "Full-code discriminator", "epoch", "nats")
    x = [r["beta"] for r in bs]
    ax_j.errorbar(x, [r["acc"] * 100 for r in bs], yerr=[r["acc_sd"] * 100 for r in bs], fmt="o-",
                  color=COMPONENT_COLORS["val"], label="fresh judge accuracy (%)")
    ax_j.axhline(50, color=MUTED, linestyle=":", linewidth=1.0)
    ax_j.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    ax_n = ax_j.twinx()
    ax_n.plot(x, [r["nn"] for r in bs], "s--", color=COMPONENT_COLORS["train"], label="median nn distance")
    ax_n.axhline(qa.val_nn, color=COMPONENT_COLORS["train"], linestyle=":", linewidth=0.8, label="val images' nn")
    ax_n.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    _style(ax_j, "Selections by beta", "beta", "%")
    ax_l.hist(logit.numpy(), bins=80, color=COMPONENT_COLORS["val"])
    _style(ax_l, "Discriminator logits on the pool", "logit", "codes")
    if shown:
        ax = fig.add_subplot(grid[1, :])
        rows, labels = [], []
        for b in shown:
            z = picks[b][:k].to(device)
            rows += [qa.decode(z).numpy(), qa.nearest(z)[0].numpy()]
            labels += [f"beta {b:g} samples", "closest training image"]
        ax.imshow(_rows_grid(rows), interpolation="nearest")
        Hh = rows[0].shape[2]
        ax.set_yticks([r * (Hh + 4) + Hh / 2 for r in range(len(rows))])
        ax.set_yticklabels(labels, color=INK, fontsize=8)
        ax.set_xticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
