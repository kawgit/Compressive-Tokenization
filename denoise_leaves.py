"""Denoising a tree's leaf means with our flow-matching model (the user, 12-03): do plausible images come out, and
what happens to the mse?

A leaf mean m (the average training image of the leaf an image codes to; train_inner_vway.py --recode saves them
with the images) is blurry. Treating it as a noisy image at noise level t, x_t = (1 - t) m + t eps (954's path: t = 1
is noise), 954's model can
  denoise   in one step, to its estimate of the clean image, x_t + t f(t, x_t) (f predicts x0 - eps); or
  sample    with its Heun sampler from t down to 0 (SDEdit): fresh noise is added to m first, and the deterministic
            sampler then maps the noised m to one image (not a draw from p(x | x_t)); or
  tilt      sample exactly from p(x) N(x; m, sigma^2 I), sigma = t / (1 - t): m itself is the noisy observation, so
            the sampler starts at x_t = (1 - t) m with no added noise and takes ancestral (stochastic) steps
            (probe_tilt.py's sampler, --tilt-steps uniform steps of t).
For each recon file and t this reports the mse (per pixel, [0, 1]) to the true image of: the leaf mean, the one-step
denoise, one sample, and the mean of --samples samples, for both samplers; and draws a grid (true, leaf mean, then a
SDEdit sample and a tilt sample at each t).
The leaf mean is the best guess under mse given the code, so the samples should cost mse; the question is how
plausible they look and at what cost.

Kept: run.log, run.full.log, results.json, run.png, grid_dNNN.png.

Run from the repo: python denoise_leaves.py --recon artifacts/<recode job>/recon_d043.pt,...
"""

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import _style  # noqa: E402
from dvae.unet import UNet  # noqa: E402


@torch.no_grad()
def sample_from(net, x: torch.Tensor, t: float, steps: int) -> torch.Tensor:
    """954's Heun sampler from noise level t down to 0, from x [n, 3, 32, 32] in [-1, 1]."""
    ss = [t * (1 - i / steps) for i in range(steps + 1)]
    for i in range(steps):
        s, u = ss[i], ss[i + 1]
        f1 = net(torch.full((len(x),), s, device=x.device), x)
        xe = x + (s - u) * f1
        f2 = net(torch.full((len(x),), u, device=x.device), xe)
        x = x + (s - u) * 0.5 * (f1 + f2)
    return x


@torch.no_grad()
def tilted_from(net, m: torch.Tensor, t0: float, steps: int, gen: torch.Generator) -> torch.Tensor:
    """Samples of p(x) N(x; m, sigma^2 I), sigma = t0 / (1 - t0), one per row of m [n, 3, 32, 32] in [-1, 1]: start at
    x = (1 - t0) m and take DDPM posterior (ancestral) steps with alpha_t = 1 - t, sigma_t = t, each taking the
    net's x0 as exact (probe_tilt.py's tilted, batched over different observations)."""
    ts = [t0 * (1 - i / steps) for i in range(steps + 1)]
    x = (1 - t0) * m
    for i in range(steps):
        t, u = ts[i], ts[i + 1]
        f = net(torch.full((len(x),), t, device=x.device), x)
        x0 = x + t * f
        if u <= 0:
            return x0
        a = (1 - t) / (1 - u)
        s2 = t * t - a * a * u * u
        mean = (a * u * u / (t * t)) * x + ((1 - u) * s2 / (t * t)) * x0
        var = s2 * u * u / (t * t)
        x = mean + max(var, 0.0) ** 0.5 * torch.randn(x.shape, device=x.device, generator=gen)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", required=True, help="comma-separated recon_dNNN.pt files (train_inner_vway.py --recode)")
    p.add_argument("--init", default="artifacts/954-discflow-fm-l40s/state.pt")
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--ts", default="0.1,0.2,0.3,0.5,0.7", help="noise levels t (954's: 1 is pure noise)")
    p.add_argument("--steps", type=int, default=16, help="Heun steps from t to 0")
    p.add_argument("--samples", type=int, default=8, help="samples per image for the mean of samples")
    p.add_argument("--tilt-steps", type=int, default=64, help="ancestral steps of the exact tilted sampler")
    p.add_argument("--split", default="val", choices=("val", "test"),
                   help="which coded images: val is part of CIFAR-10's training set, which 954 trained on; test is not")
    p.add_argument("--n", type=int, default=1000, help="images measured")
    p.add_argument("--grid", type=int, default=16, help="val images drawn")
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--tf32", action="store_true")
    args = p.parse_args()
    out = os.path.dirname(artifact("run.log"))
    device = get_device(None)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== denoise_leaves.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    net = UNet(args.ch).to(device)
    net.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["ema"])
    net.eval()
    ts = [float(v) for v in args.ts.split(",")]
    results: dict = {}
    files = args.recon.split(",")
    began = time.time()
    for fi, path in enumerate(files):
        rec = torch.load(path, map_location="cpu", weights_only=False)
        bits, shape = rec["bits"], tuple(rec["shape"])
        real = rec[args.split]["real"][:args.n].float().to(device) * 2 - 1  # ([0, 1] -> [-1, 1])
        mean = rec[args.split]["recon"][:args.n].float().to(device).clamp(0, 1) * 2 - 1
        n = len(real)

        def mse(a):
            return float(((a.clamp(-1, 1) - real) ** 2).mean() / 4)

        row = dict(bits=bits, depths=rec["depths"], V=rec["V"], run=rec["run"], leaf=mse(mean), ts={})
        log(f"{path}: {rec['run']} at {rec['depths']} depths ({bits:.0f} bits); {n} {args.split} images; leaf mean's mse "
            f"{row['leaf']:.6f}")
        g = torch.Generator(device=device).manual_seed(1000 + fi)
        grid_rows = {}
        for t in ts:
            t0 = time.time()
            one, first, avg = torch.empty_like(real), torch.empty_like(real), torch.zeros_like(real)
            tfirst, tavg = torch.empty_like(real), torch.zeros_like(real)
            for c in range(0, n, args.chunk):
                m = mean[c:c + args.chunk].view(-1, *shape)
                for k in range(args.samples):
                    eps = torch.randn(m.shape, device=device, generator=g)
                    xt = (1 - t) * m + t * eps
                    if k == 0:
                        with torch.no_grad():
                            one[c:c + len(m)] = (xt + t * net(torch.full((len(m),), t, device=device), xt)).flatten(1)
                    x = sample_from(net, xt, t, args.steps).flatten(1).clamp(-1, 1)
                    if k == 0:
                        first[c:c + len(m)] = x
                    avg[c:c + len(m)] += x / args.samples
                    y = tilted_from(net, m, t, args.tilt_steps, g).flatten(1).clamp(-1, 1)
                    if k == 0:
                        tfirst[c:c + len(m)] = y
                    tavg[c:c + len(m)] += y / args.samples
                    done = (c + len(m) * (k + 1) / args.samples) / n
                    el = time.time() - t0
                    log.detail(f"  {os.path.basename(path)}, t {t}: images {c}-{c + len(m)} of {n}, sample {k + 1} of "
                               f"{args.samples}; {el:.0f}s, ETA for this t {el / done * (1 - done):.0f}s; "
                               f"{time.time() - began:.0f}s in all")
            r = dict(denoise=mse(one), sample=mse(first), mean_of_samples=mse(avg), tilt_sample=mse(tfirst),
                     tilt_mean_of_samples=mse(tavg), secs=time.time() - t0)
            row["ts"][str(t)] = r
            grid_rows[t] = (first[:args.grid], tfirst[:args.grid])
            log(f"  t {t} (tilt sigma {t / (1 - t):.3f}): mse one-step denoise {r['denoise']:.6f}; SDEdit: one sample "
                f"{r['sample']:.6f}, mean of {args.samples} {r['mean_of_samples']:.6f}; exact tilt: one sample "
                f"{r['tilt_sample']:.6f}, mean of {args.samples} {r['tilt_mean_of_samples']:.6f} (leaf mean "
                f"{row['leaf']:.6f}); {r['secs']:.0f}s")
            results[f"{rec['run']}:{rec['depths']}"] = row
            with open(os.path.join(out, "results.json"), "w") as fh:
                json.dump(dict(args=vars(args), results=results), fh)
        draw_grid([real[:args.grid], mean[:args.grid]] + [r_ for t in ts for r_ in grid_rows[t]],
                  ["true", "leaf mean"] + [lab for t in ts for lab in (f"SDEdit, t {t}", f"exact tilt, t {t}")], shape,
                  os.path.join(out, f"grid_d{rec['depths']:03d}_{os.path.basename(os.path.dirname(path))}.png"),
                  f"{rec['run']}: {bits:.0f} bits")
        plot(results, ts, os.path.join(out, "run.png"))
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def draw_grid(rows, labels, shape, path, title):
    k = len(rows[0])
    fig, ax = plt.subplots(len(rows), k, figsize=(k * 0.9, len(rows) * 1.0))
    for i, (r, lab) in enumerate(zip(rows, labels)):
        for j in range(k):
            img = ((r[j].view(*shape).permute(1, 2, 0).float().cpu() + 1) / 2).clamp(0, 1).numpy()
            ax[i, j].imshow(img)
            ax[i, j].axis("off")
        ax[i, 0].set_title(lab, fontsize=6, loc="left")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot(results, ts, path):
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    for j, (key, row) in enumerate(results.items()):
        got = [t for t in ts if str(t) in row["ts"]]
        for name, style in (("sample", "o-"), ("mean_of_samples", "s--"), ("denoise", "^:"), ("tilt_sample", "x-"),
                            ("tilt_mean_of_samples", "d--")):
            ax.plot(got, [row["ts"][str(t)][name] for t in got], style, color=f"C{j}",
                    label=f"{row['bits']:.0f} bits, {name.replace('_', ' ')}")
        ax.axhline(row["leaf"], color=f"C{j}", linewidth=0.8)
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=6)
    _style(ax, "mse to the true image (solid line: the leaf mean)", "noise level t", "mse")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
