"""Evaluation only (the user, 11-20: pretrained weights may judge finished runs, never enter training): FID and a
feature-space two-sample judge on torchvision's ImageNet Inception v3, for samples.pt files from any sampler.

Why: the fixed pixel judge (rejudge.py) is a small from-scratch conv net, the same family as the ratio stack's
discriminators, so the stack learns to fool it: the user told 892 p_4's samples from real ones 91.3% of the time in
the 903 quiz where that judge managed 54.9%. Inception's features are an outside yardstick.

For each set "path:key" (a samples.pt and the key of its sampled codes) the codes are decoded by the outer
decoder, resized to 299 and passed through Inception v3 (its 2048-d pooled features). Against the reference, the
real val + test codes of the first file (tree-coded, decoded: what every prior is compared with), it reports:
  FID (torchvision's Inception, so not comparable with published numbers; comparable between rows here), and
  the feature judge: a logistic regression on standardised features, 5-fold cross-validated balanced accuracy
  (50% = indistinguishable in Inception's eyes).
Also reported: raw CIFAR test images against the reference (the decoder's own floor: what no prior can beat).

Kept (artifacts/<job>/): run.log, results.json, run.png (FID and feature-judge accuracy by set).

Run from the repo: python fid_judge.py --sets artifacts/855-smc-ens5-nofinal/samples.pt:b0,... --labels plain,...
"""

import argparse
import contextlib
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.outer import decode_latents, load_outer  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _style  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", required=True, help="comma-separated path:key of sampled codes")
    p.add_argument("--labels", default=None, help="comma-separated names for the sets (default: path:key)")
    p.add_argument("--outer", default="artifacts/609-outer-cifar-16x16-v100", help="the outer autoencoder run")
    p.add_argument("--n", type=int, default=15000, help="images per set")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== fid_judge.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    began = time.time()
    sets = args.sets.split(",")
    labels = args.labels.split(",") if args.labels else sets
    assert len(labels) == len(sets)

    model, lat = load_outer(args.outer, device)
    net = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
    setattr(net, "fc", torch.nn.Identity())  # (its 2048-d pooled features)
    net = net.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.no_grad()
    def features(images):
        """Images [n, 3, 32, 32] in [0, 1] -> Inception's pooled features [n, 2048] (float64, host)."""
        outs = []
        for s in range(0, len(images), 500):
            x = F.interpolate(images[s:s + 500].to(device).float(), size=(299, 299), mode="bilinear",
                              align_corners=False)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                f = net((x - mean) / std)
            outs.append(f.float().double().cpu())
        return torch.cat(outs)

    def decoded(z):
        return decode_latents(model, lat, z.to(device).float(), contextlib.nullcontext).view(-1, 3, 32, 32)

    def fid(a, b):
        mu1, mu2 = a.mean(0), b.mean(0)
        s1, s2 = torch.cov(a.T), torch.cov(b.T)
        ev = torch.linalg.eigvals(s1 @ s2)
        tr = ev.sqrt().real.sum()
        return ((mu1 - mu2).square().sum() + s1.trace() + s2.trace() - 2 * tr).item()

    def judge(a, b):
        """5-fold balanced accuracy of a logistic regression telling features a (real) from b (other)."""
        g = torch.Generator().manual_seed(args.seed)
        n = min(len(a), len(b))
        x = torch.cat([a[:n], b[:n]]).float()
        y = torch.cat([torch.ones(n), torch.zeros(n)])
        perm = torch.randperm(2 * n, generator=g)
        x, y = x[perm], y[perm]
        accs = []
        for k in range(args.folds):
            te = torch.zeros(2 * n, dtype=torch.bool)
            te[k * 2 * n // args.folds:(k + 1) * 2 * n // args.folds] = True
            xtr, ytr, xte, yte = x[~te].to(device), y[~te].to(device), x[te].to(device), y[te].to(device)
            mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
            xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
            w = torch.zeros(x.shape[1], device=device, requires_grad=True)
            b0 = torch.zeros((), device=device, requires_grad=True)
            opt = torch.optim.LBFGS([w, b0], max_iter=200, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(xtr @ w + b0, ytr) + 1e-3 * w.square().sum()
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                pred = (xte @ w + b0) > 0
                acc = 0.5 * ((pred[yte == 1]).float().mean() + (~pred[yte == 0]).float().mean()).item()
            accs.append(acc)
        return sum(accs) / len(accs), (sum((a_ - sum(accs) / len(accs)) ** 2 for a_ in accs) / len(accs)) ** 0.5

    t0 = time.time()
    first = torch.load(sets[0].rsplit(":", 1)[0], map_location="cpu")
    real = features(decoded(first["real"][:args.n]))
    log(f"reference: {len(real)} real val + test codes, decoded, through Inception; {time.time() - t0:.0f}s")
    raw = load_images(lat.get("dataset", "cifar10"), "test", args.data_root)[:args.n].float() / 255
    rows = [("raw CIFAR test (the decoder's floor)", features(raw))]
    for spec, label in zip(sets, labels):
        path, key = spec.rsplit(":", 1)
        z = torch.load(path, map_location="cpu")[key][:args.n]
        rows.append((label, features(decoded(z))))
        log.detail(f"    {label}: {len(z)} codes through Inception, {(time.time() - began) / 60:.1f} min")
    results = []
    for label, f in rows:
        acc, sd = judge(real, f)
        r = dict(label=label, fid=fid(real, f), acc=acc, acc_sd=sd, n=len(f))
        results.append(r)
        log(f"{label}: FID {r['fid']:.2f}; feature judge {acc * 100:.1f}% (folds' sd {sd * 100:.1f}%)")
        with open(os.path.join(out, "results.json"), "w") as fh:
            json.dump(results, fh, indent=1)
        plot(results, os.path.join(out, "run.png"))
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def plot(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, max(4, 0.45 * len(results) + 1.5)))
    y = list(range(len(results)))[::-1]
    names = [r["label"] for r in results]
    axes[0].barh(y, [r["fid"] for r in results], color=COMPONENT_COLORS["val"])
    axes[1].barh(y, [r["acc"] * 100 for r in results], xerr=[r["acc_sd"] * 100 for r in results],
                 color=COMPONENT_COLORS["train"])
    axes[1].axvline(50, color=MUTED, linestyle="--", linewidth=0.8)
    lo = min(r["acc"] for r in results) * 100
    axes[1].set_xlim(max(40, math.floor(lo - 5)), 100)
    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8, color=INK)
    _style(axes[0], "FID against decoded real val + test codes (lower is better)", "FID", "")
    _style(axes[1], "Inception-feature judge's balanced accuracy (50% = can't tell)", "%", "")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
