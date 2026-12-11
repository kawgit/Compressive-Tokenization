"""Sequential Monte Carlo with a prefix discriminator: codes sampled from a prior a token at a time in populations,
reweighted at each of the discriminator's checkpoints by its realness gain and resampled, so that fake-looking
prefixes are dropped early and real-looking ones multiply.

With l_c a depth-conditioned discriminator's logit for a code's prefix at checkpoint c (log p_data / p of the prefix,
at an optimal discriminator trained against prior p's samples, train_seqppo.py's DepthPixelDisc), a particle's
weight at checkpoint c is exp(beta (l_c - l_c')) since the last resampling at c'; the weights telescope to
exp(beta l_K), so at beta = 1 the population is p exp(l_K) ~ p_data in the limit (the full-code resampling of
resample.py, but with the prefixes' realness corrected along the way instead of all at the end). Populations are
resampled (systematic) whenever their effective sample size falls below --ess of their size, and once more at the
end. Each beta in --betas makes --n codes (beta 0: the prior's plain samples).

Kept (artifacts/<job>/): run.log, samples.pt (real val/test codes and each beta's samples, float16: rejudge.py),
samples.png (decoded samples for each beta, above each one's closest training images for the first row), run.png
(effective sample size and distinct ancestors by depth for each beta).

Run from the repo: python smc_sample.py --init artifacts/<remprior run>/prior.pt --disc artifacts/<run>/disc.pt --bf16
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

from dvae.artifacts import artifact  # noqa: E402
from dvae.components import refresh_stats  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
from dvae.remprior import RemPrior  # noqa: E402
from dvae.vprior import CodeQA, NodeInputs  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import load_prior  # noqa: E402
from train_depthwise import Codes  # noqa: E402
from train_seqgan import make_disc  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="the prior: a train_remprior.py prior.pt")
    p.add_argument("--disc", required=True, help="train_seqppo.py disc.pt files trained against that prior, comma "
                   "separated: their logits averaged (an ensemble: each one's adversarial regions are its own)")
    p.add_argument("--final-resample", action=argparse.BooleanOptionalAction, default=True, help="resample once more "
                   "at the full code (exact; but the clones it makes stay identical)")
    p.add_argument("--depths", type=int, default=None, help="the codes' depths (default: the prior's run's)")
    p.add_argument("--betas", default="0,0.5,1")
    p.add_argument("--n", type=int, default=5000, help="codes per beta")
    p.add_argument("--pop", type=int, default=1000, help="particles per population")
    p.add_argument("--cap", type=float, default=None, help="cap each checkpoint's logit at this quantile of real "
                   "codes' logits there (849: uncapped, beta 1 resampled every particle into one adversarial image the "
                   "discriminator scored at logit 42, real images 5.7)")
    p.add_argument("--ess", type=float, default=0.5, help="resample when the effective sample size falls below this "
                   "share of the population")
    p.add_argument("--real-n", type=int, default=5000)
    p.add_argument("--sample-draws", type=int, default=64)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grid", type=int, default=10)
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
    log(f"=== smc_sample.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    loaded, pargs = load_prior(args.init, device)
    assert isinstance(loaded, RemPrior)
    prior: RemPrior = loaded
    prior.samples = args.sample_draws
    torch.backends.cudnn.benchmark = True
    if args.compile:
        prior.dist = torch.compile(prior.dist, dynamic=True)
    discs = []
    cks: list = []
    for path in args.disc.split(","):
        saved = torch.load(path, map_location=device, weights_only=False)
        assert not cks or saved["checkpoints"] == cks, "the ensemble's checkpoints differ"
        cks = saved["checkpoints"]
        net_ = make_disc(len(cks), saved["args"]["disc_channels"], saved.get("arch", "plain")).to(device).eval()
        net_.load_state_dict(saved["state_dict"])
        discs.append(net_)
    J = len(cks)
    cpos = {c: j for j, c in enumerate(cks)}
    tree = VTree(pargs["tree"], device, args.depths or pargs.get("depths"), node_batch=pargs.get("node_batch", 2048))
    K, V = tree.K, tree.args["V"]
    assert cks[-1] == K, (cks[-1], K)
    qa = CodeQA(tree, 1, args.data_root, args.seed)
    lat = qa.lat
    C, H, W = shape = tuple(lat["shape"])
    D = C * H * W
    Wn = prior.window
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    log(f"prior {args.init}; discriminator {args.disc} ({J} checkpoints, {cks[0]} ... {cks[-1]}); tree "
        f"{pargs['tree']}, {K} depths")

    @torch.no_grad()
    def logits_at(z, j):
        mean = lat["mean"].to(device)[None, :, None, None]
        std = lat["std"].to(device)[None, :, None, None]
        img = qa.model.decoder(z.float().view(-1, C, H, W) / lat["scale"] * std + mean).clamp(0, 1) * 2 - 1
        jj = torch.full((len(z),), j, dtype=torch.long, device=device)
        return torch.stack([net_(img, jj).float() for net_ in discs]).mean(0)

    def resample(codes: Codes, idx: torch.Tensor):
        g = codes.g
        g.R = g.R[idx]
        g.node = g.node[idx]
        refresh_stats(g)
        codes.mean = codes.mean[idx]
        codes.win = codes.win[idx]

    def systematic(logw: torch.Tensor) -> torch.Tensor:
        w = logw.softmax(0).double()
        n = len(w)
        u = (torch.rand((), generator=gen, device=device, dtype=torch.float64) + torch.arange(n, device=device)) / n
        return torch.searchsorted(w.cumsum(0), u).clamp_max(n - 1)

    @torch.no_grad()
    def population(m: int, beta: float):
        """m codes by SMC at beta: their latents [m, D], and by checkpoint the effective sample size before any
        resampling there and the distinct particles' share of their ancestry at that depth."""
        codes = Codes(tree, None, m, Wn)
        logw = torch.zeros(m, device=device)
        prev = torch.zeros(m, device=device)
        anc = torch.arange(m, device=device)  # (each particle's ancestor among the population at each checkpoint)
        ess_log, uniq_log, resamples = [], [], 0
        ar = torch.arange(m, device=device)
        jw = torch.arange(Wn, device=device)
        for d in range(K):
            codes.answers(d)
            assert codes.cands is not None and codes.parts is not None
            valid = (jw >= Wn - min(d, Wn)).expand(m, -1)
            dd = torch.full((m,), d, dtype=torch.long, device=device)
            x = NodeInputs(codes.cands.float(), codes.win.float(), valid, codes.mean.new_zeros(m, D),
                           dd.bool(), codes.mean, dd, codes.parts.float(), None)
            with amp():
                lp = prior(x).float()
            token = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
            codes.descend(token)
            if d + 1 in cpos and beta > 0:
                j = cpos[d + 1]
                ell = logits_at(codes.mean, j).clamp_max(caps[j])
                logw += beta * (ell - prev)
                prev = ell
                w = logw.softmax(0)
                ess = (1 / w.square().sum()).item() / m
                ess_log.append(ess)
                if ess < args.ess or (d + 1 == K and args.final_resample):
                    idx = systematic(logw)
                    resample(codes, idx)
                    prev, anc = prev[idx], anc[idx]
                    logw = torch.zeros(m, device=device)
                    resamples += 1
                uniq_log.append(len(torch.unique(anc)) / m)
                if j % 8 == 0:
                    anc = ar.clone()  # (ancestry from here on: distinct lines since this checkpoint)
        return codes.mean.clone(), ess_log, uniq_log, resamples

    caps = torch.full((J,), float("inf"), device=device)
    if args.cap is not None:
        with torch.no_grad():
            Zc = lat["val"].float().flatten(1)[:1000].to(device)
            _, shots = tree.code(Zc, K, snapshots=set(cks))
            for j, c in enumerate(cks):
                caps[j] = torch.quantile(logits_at(shots[c].to(device), j), args.cap)
        log(f"logit caps (the {args.cap:g} quantile of 1000 val codes' logits) at checkpoints {cks[0]}, {cks[J // 2]}, "
            f"{cks[-1]}: {caps[0]:.2f}, {caps[J // 2]:.2f}, {caps[-1]:.2f}")

    # real codes for the judge
    Zr = torch.cat([lat["val"].float().flatten(1), lat["test"].float().flatten(1)])[:args.real_n].to(device)
    real = torch.cat([Zr[i:i + 1000] - tree.code(Zr[i:i + 1000], K)[0].R for i in range(0, len(Zr), 1000)])
    out_samples: dict = dict(shape=list(shape), real=real.half().cpu())
    records: dict = dict(args=vars(args), checkpoints=cks, betas={})
    for beta in [float(b) for b in args.betas.split(",")]:
        t0 = time.time()
        zs, esses, uniqs, nres = [], [], [], 0
        for s in range(0, args.n, args.pop):
            z, ess_log, uniq_log, res = population(min(args.pop, args.n - s), beta)
            zs.append(z)
            esses.append(ess_log)
            uniqs.append(uniq_log)
            nres += res
            log.detail(f"    beta {beta:g}: {s + len(z)} of {args.n} codes; {time.time() - t0:.0f}s")
        z = torch.cat(zs)
        z = z[torch.randperm(len(z), generator=gen, device=device)]  # (clones apart in the grids)
        distinct = len(torch.unique(z.half(), dim=0))
        key = f"b{beta:g}"
        out_samples[key] = z.half().cpu()
        torch.save(out_samples, os.path.join(out, "samples.pt"))
        ess_mean = [sum(e[k] for e in esses) / len(esses) for k in range(len(esses[0]))] if esses[0] else []
        uniq_mean = [sum(u[k] for u in uniqs) / len(uniqs) for k in range(len(uniqs[0]))] if uniqs[0] else []
        with torch.no_grad():
            full = torch.cat([logits_at(z[i:i + 1000], J - 1) for i in range(0, len(z), 1000)])
            real_full = torch.cat([logits_at(real[i:i + 1000], J - 1) for i in range(0, len(real), 1000)])
        _, nd = qa.nearest_dist(z[:500])
        records["betas"][key] = dict(distinct=distinct, ess=ess_mean, uniq=uniq_mean, resamples=nres / max(1, len(zs)),
                                     disc_logit=full.mean().item(), disc_acc_fake=(full < 0).float().mean().item(),
                                     nn_dist=nd.median().item(), seconds=time.time() - t0)
        log(f"beta {beta:g}: {len(z)} codes ({distinct} distinct) in {time.time() - t0:.0f}s; {nres / max(1, len(zs)):.1f} resamplings a "
            f"population; the discriminator's mean full-code logit {full.mean().item():.3f} (real codes "
            f"{real_full.mean().item():.3f}), share it calls fake {(full < 0).float().mean().item() * 100:.1f}%; "
            f"median distance to the closest training image {nd.median().item():.4f} (val images' {qa.val_nn:.4f})"
            + (f"; distinct lines kept by depth 64 / 256 / 512: {uniq_mean[7]:.2f} / {uniq_mean[31]:.2f} / "
               f"{uniq_mean[-1]:.2f}" if len(uniq_mean) >= 32 else ""))
        with open(os.path.join(out, "records.json"), "w") as f:
            json.dump(records, f)
        plot(records, out_samples, qa, device, args.grid, out)
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def plot(records, samples, qa, device, g, out):
    cks = records["checkpoints"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for k, (key, r) in enumerate(records["betas"].items()):
        if r["ess"]:
            col = list(COMPONENT_COLORS.values())[k % len(COMPONENT_COLORS)]
            axes[0].plot(cks[:len(r["ess"])], r["ess"], color=col, linewidth=1.0, label=key)
            axes[1].plot(cks[:len(r["uniq"])], r["uniq"], color=col, linewidth=1.0, label=key)
    for ax, title in ((axes[0], "Effective sample size before resampling (share of the population)"),
                      (axes[1], "Distinct lines kept since the last 64-depth mark (share)")):
        ax.axhline(1, color=MUTED, linestyle="--", linewidth=0.8)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
        _style(ax, title, "depth", "")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "run.png"), dpi=100)
    plt.close(fig)
    keys = [k for k in samples if k not in ("shape", "real")]
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(7 * (len(keys) + 1), 7.4))
    for ax, key in zip(axes, ["real"] + keys):
        pics = qa.decode(samples[key][:g * g].to(device)).numpy()
        ax.imshow(_rows_grid([pics[r * g:(r + 1) * g] for r in range(g)]), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        r = records["betas"].get(key)
        ax.set_title(key if r is None else f"{key}: discriminator calls {r['disc_acc_fake'] * 100:.0f}% fake",
                     loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "samples.png"), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
