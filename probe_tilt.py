"""The tilted sampler (the user, 12-02): fill a cell C with p(x) 1_C(x) by drawing from p(x) N(x; mu, sigma^2 I) and
reweighting by w = 1_C(x) exp(|x - mu|^2 / (2 sigma^2)) (self-normalized; the tilt's normalizer cancels). Any (mu,
sigma) gives the right answer; this probe measures which pairs make it cheap, on real cells saved by a flow-tree run
(eval_codec.py --save-cells).

p(x) N(x; mu, sigma^2 I) is the posterior of a clean image given the noisy observation mu = x + sigma eps, which a
flow-matching model trained with independent Gaussian noise samples by running its stochastic (ancestral) sampler from
x_t = (1 - t) mu at t = sigma / (1 + sigma) down to 0. The model here: our flow-matching UNet (954; x_t = (1 - t) x0 +
t eps, t = 1 noise, the net predicting x0 - eps). Its steps are DDPM's posterior q(x_u | x_t, x0 = the net's x0) with
alpha_t = 1 - t, sigma_t = t.

For each saved cell, mu in {the pool's mean, its two 2-means centroids} (all computable by a decoder), sigma on a grid
times s0 = ||Lambda||_F^(1/2) (Lambda: the pool's pixel covariance; the scale where the weights' spread over the cell
is about one), --proposals draws each:
  inside   share of proposals in the cell
  ess      effective sample size of the weights, (sum w)^2 / sum w^2, as a share of the proposals
  calls    network calls per effective sample (steps x proposals / ess)
  top      the largest weight's share of the total
  gap      mse (per pixel, [0, 1]) between the weighted mean and the pool's mean, vs the pool's own spread
  img      mse of the weighted mean to the test image (the pool mean's alongside)
The baseline: the flow tree's cost per in-cell sample at that depth (1 / its in-cell share, one-step calls).

Kept: run.log, run.full.log, results.json, run.png.

Run from the repo: python probe_tilt.py --cells artifacts/1035a-save-cells --init artifacts/954-discflow-fm-l40s/state.pt
"""

import argparse
import glob
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.codecs import two_means  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import _style  # noqa: E402
from dvae.unet import UNet  # noqa: E402


@torch.no_grad()
def tilted(net, mu: torch.Tensor, sigma: float, n: int, steps: int, gen: torch.Generator, chunk: int = 512) -> torch.Tensor:
    """n samples [n, D] of p(x) N(x; mu, sigma^2 I) by the net's ancestral sampler from t0 = sigma / (1 + sigma), in
    uniform steps of t. Each step takes the net's x0 as exact, so the samples' spread comes out a little narrow: with
    an exact net on Gaussian data, variance 12% low at 32 steps, 3% at 128 (EDM's spacing, dense at low noise, was
    worse: 20% at 32)."""
    dev = mu.device
    t0 = sigma / (1 + sigma)
    ts = [t0 * (1 - i / steps) for i in range(steps + 1)]
    outs = []
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        x = (1 - t0) * mu[None].expand(m, -1).clone()
        for i in range(steps):
            t, u = ts[i], ts[i + 1]
            f = net(torch.full((m,), t, device=dev), x.view(-1, 3, 32, 32)).flatten(1)
            x0 = x + t * f
            if u <= 0:
                x = x0
                break
            at, au = 1 - t, 1 - u
            a = at / au  # alpha_{t|u}
            s2 = t * t - a * a * u * u  # sigma^2_{t|u}
            mean = (a * u * u / (t * t)) * x + (au * s2 / (t * t)) * x0
            var = s2 * u * u / (t * t)
            x = mean + math.sqrt(max(var, 0.0)) * torch.randn(m, x.shape[1], device=dev, generator=gen)
        outs.append(x)
    return torch.cat(outs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cells", required=True, help="a run folder with cells_<depth>.pt")
    p.add_argument("--init", default="artifacts/954-discflow-fm-l40s/state.pt")
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--proposals", type=int, default=512)
    p.add_argument("--factors", default="0.25,0.5,0.71,1,1.41,2,4", help="sigma / s0")
    p.add_argument("--tf32", action="store_true")
    args = p.parse_args()
    out = os.path.dirname(artifact("run.log"))
    device = get_device(None)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== probe_tilt.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    net = UNet(args.ch).to(device)
    net.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["ema"])
    net.eval()
    factors = [float(v) for v in args.factors.split(",")]
    results: dict = {}
    files = sorted(glob.glob(os.path.join(args.cells, "cells_*.pt")), key=lambda f: int(f.split("_")[-1][:-3]))
    for f in files:
        cell = torch.load(f, map_location=device, weights_only=False)
        k = cell["depth"]
        A, b = cell["A"].to(device), cell["b"].to(device)
        for i, px in enumerate(cell["pool_x"]):
            px = px.to(device)
            img = cell["images"][i].to(device) if cell["images"] is not None else None
            pm = px.mean(0)
            xc = (px - pm).double()
            lam = torch.linalg.eigvalsh((xc @ xc.T / max(len(px) - 1, 1)).cpu())
            s0 = float(lam.clamp(min=0).square().sum().sqrt().sqrt())  # ||Lambda||_F^(1/2)
            spread = float(lam.clamp(min=0).sum()) / px.shape[1] / 4  # the pool's mean squared distance to its mean, per pixel
            a2, b2 = two_means(px)
            side = px @ a2 >= b2
            mus = {"pool mean": pm, "centroid 0": px[~side].mean(0) if (~side).any() else pm,
                   "centroid 1": px[side].mean(0) if side.any() else pm}
            base = 1 / max(cell["accept"][i], 1e-9)
            pool_img = ((pm - img) ** 2).mean().item() / 4 if img is not None else float("nan")
            log(f"depth {k}, image {i}: pool {len(px)}, spread {spread:.5f}, s0 {s0:.3f}, flow tree in-cell share "
                f"{cell['accept'][i]:.3f} ({base:.1f} one-step calls per in-cell sample), pool mean's mse to the image "
                f"{pool_img:.5f}")
            for mname, mu in mus.items():
                for fac in factors:
                    t0 = time.time()
                    sigma = fac * s0
                    g = torch.Generator(device=device).manual_seed(1000 * k + 10 * i + int(100 * fac))
                    x = tilted(net, mu, sigma, args.proposals, args.steps, g)
                    xcl = x.clamp(-1, 1)
                    ins = ((xcl @ A[i].T) >= b[i]).all(1)
                    logw = ((x - mu) ** 2).sum(1) / (2 * sigma * sigma)
                    logw = torch.where(ins, logw, torch.full_like(logw, -float("inf")))
                    row = dict(depth=k, image=i, mu=mname, factor=fac, sigma=sigma, inside=ins.float().mean().item())
                    if ins.any():
                        w = torch.exp(logw - logw.max())
                        w = w / w.sum()
                        ess = 1 / (w * w).sum().item()
                        wm = (w[:, None] * xcl).sum(0)
                        row.update(ess=ess / args.proposals, calls=args.steps * args.proposals / ess, top=w.max().item(),
                                   gap=((wm - pm) ** 2).mean().item() / 4,
                                   img=((wm - img) ** 2).mean().item() / 4 if img is not None else float("nan"))
                    else:
                        row.update(ess=0.0, calls=float("inf"), top=float("nan"), gap=float("nan"), img=float("nan"))
                    row.update(spread=spread, base_calls=base, pool_img=pool_img, secs=time.time() - t0)
                    results.setdefault(str(k), []).append(row)
                    log(f"  {mname}, sigma {fac:g} s0 = {sigma:.3f}: inside {100 * row['inside']:.1f}%, ess "
                        f"{100 * row['ess']:.2f}%, {row['calls']:.0f} calls per effective sample, top weight "
                        f"{row['top']:.3f}, gap to the pool mean {row['gap']:.5f} (spread {spread:.5f}), weighted "
                        f"mean's mse to the image {row['img']:.5f} (pool's {pool_img:.5f}); {row['secs']:.1f}s")
                with open(os.path.join(out, "results.json"), "w") as fh:
                    json.dump(dict(args=vars(args), results=results), fh)
        plot(results, os.path.join(out, "run.png"))
    log(f"done; {out}")


def plot(results, path):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for j, (k, rows) in enumerate(sorted(results.items(), key=lambda kv: int(kv[0]))):
        for mname, style in (("pool mean", "o-"), ("centroid 0", "s--")):
            fs = sorted({r["factor"] for r in rows})
            for key, a in (("inside", ax[0]), ("ess", ax[1]), ("calls", ax[2])):
                vals = [sum(r[key] for r in rows if r["factor"] == fc and r["mu"] == mname)
                        / max(1, sum(1 for r in rows if r["factor"] == fc and r["mu"] == mname)) for fc in fs]
                a.plot(fs, vals, style, color=f"C{j}", label=f"depth {k}, {mname}")
        base = sum(r["base_calls"] for r in rows) / len(rows)
        ax[2].axhline(base, color=f"C{j}", linestyle=":", linewidth=0.8)
    for a, (t, y) in zip(ax, [("share of proposals in the cell", "inside"), ("effective sample share", "ess"),
                              ("network calls per effective sample (dotted: flow tree, one-step calls)", "calls")]):
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.legend(frameon=False, fontsize=7)
        _style(a, t, "sigma / s0", y)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
