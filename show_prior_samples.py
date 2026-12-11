"""Decode a few of a prior's sampled codes (a samples.pt from train_ratiostack.py --sample-only) with the outer decoder
and draw them as a grid, for showing generation results. CPU is enough for a few dozen.

Run from the repo: python show_prior_samples.py artifacts/901-judge-892-p4/samples.pt:p4 --n 36 --cols 12 --out grid.png
"""

import argparse
import contextlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from dvae.outer import decode_latents, load_outer  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", help="path:key of sampled latent codes")
    p.add_argument("--outer", default="artifacts/609-outer-cifar-16x16-v100")
    p.add_argument("--n", type=int, default=36)
    p.add_argument("--cols", type=int, default=12)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device("cpu")
    model, lat = load_outer(args.outer, device)
    path, key = args.spec.rsplit(":", 1)
    z = torch.load(path, map_location="cpu", weights_only=False)[key][:args.n].float()
    with torch.no_grad():
        x = decode_latents(model, lat, z, contextlib.nullcontext).view(-1, 3, 32, 32).clamp(0, 1)
    rows = (len(x) + args.cols - 1) // args.cols
    fig, ax = plt.subplots(rows, args.cols, figsize=(args.cols * 1.5, rows * 1.5), dpi=100, squeeze=False)
    fig.patch.set_facecolor("#F6F4EE")
    for i, a in enumerate(ax.flat):
        a.axis("off")
        if i < len(x):
            a.imshow(x[i].permute(1, 2, 0).numpy(), interpolation="nearest")
    fig.subplots_adjust(0.003, 0.003, 0.997, 0.997, 0.05, 0.05)
    fig.savefig(args.out, facecolor="#F6F4EE")
    print(f"{len(x)} samples -> {args.out}")


if __name__ == "__main__":
    main()
