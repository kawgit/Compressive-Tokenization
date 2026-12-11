"""FID of saved round generators on common random numbers: every checkpoint samples the same noise (Heun 32 steps; the
current net at t >= its tlo, v0 below), --draws x 10k samples against the CIFAR test images. Judging only. Each draw's FID
is printed: the spread of those is the noise, and paired differences between checkpoints are far less noisy.

Kept: run.log, run.png (FID per checkpoint), results.json.

Run from the repo: python eval_gens.py name=path [name=path ...]   (path: a gen_rXX.pt, or an fm_*.pt)
"""

import argparse
import json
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
from train_discflow import UNet  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gens", nargs="+", help="name=path")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()
    out = os.path.dirname(artifact("run.log"))
    device = get_device(None)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== eval_gens.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8
    torch.backends.cudnn.benchmark = True

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    test = load_images("cifar10", "test", "data")
    inc = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
    setattr(inc, "fc", torch.nn.Identity())
    inc = inc.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.no_grad()
    def feats(x01):
        outs = []
        for s in range(0, len(x01), 500):
            x = F.interpolate(x01[s:s + 500].to(device).float(), size=(299, 299), mode="bilinear", align_corners=False)
            with amp():
                outs.append(inc((x - mean) / std).float().double().cpu())
        return torch.cat(outs)

    def fid(a, b):
        s1, s2 = torch.cov(a.T), torch.cov(b.T)
        tr = torch.linalg.eigvals(s1 @ s2).sqrt().real.sum()
        return ((a.mean(0) - b.mean(0)).square().sum() + s1.trace() + s2.trace() - 2 * tr).item()

    ref = feats(test.float() / 255)
    # a second reference no run was chosen by and nothing trained on: the training images outside every run's 10k + 5120
    every = torch.cat([load_images("cifar10", "train", "data"), load_images("cifar10", "val", "data")])
    unused = every[torch.randperm(len(every), generator=torch.Generator().manual_seed(0))[15120:]]
    ref2 = feats(unused.float() / 255)
    results: dict = {}
    v0s: dict = {}
    for g in args.gens:
        name, path = g.split("=", 1)
        d = torch.load(path, map_location=device, weights_only=False)
        net = UNet(96).to(device)
        net.load_state_dict(d["ema"])
        net.eval()
        tlo, v0_path = d.get("tlo", 0.0), d.get("v0", path)
        if v0_path not in v0s:
            v0 = UNet(96).to(device)
            v0.load_state_dict(torch.load(v0_path, map_location=device, weights_only=False)["ema"])
            v0s[v0_path] = v0.eval()
        v0 = v0s[v0_path]
        nc, vc = (torch.compile(net), torch.compile(v0)) if args.compile else (net, v0)
        fids, fids2 = [], []
        all_f = []
        for draw in range(args.draws):
            gen = torch.Generator(device).manual_seed(1000 + draw)  # (the same noise for every checkpoint)
            samples = []
            t0 = time.time()
            with torch.no_grad():
                for s in range(0, args.n, args.chunk):
                    x = torch.randn(args.chunk, 3, 32, 32, device=device, generator=gen)
                    for i in range(args.steps):
                        t, u = 1 - i / args.steps, 1 - (i + 1) / args.steps
                        use_t, use_u = (nc if t >= tlo else vc), (nc if u >= tlo else vc)
                        with amp():
                            a = use_t(torch.full((len(x),), t, device=device), x).float()
                        xe = x + (t - u) * a
                        with amp():
                            b = use_u(torch.full((len(x),), u, device=device), xe).float()
                        x = x + (t - u) * 0.5 * (a + b)
                    samples.append(((x.clamp(-1, 1) + 1) / 2).cpu())
            f = feats(torch.cat(samples)[:args.n])
            all_f.append(f)
            fids.append(fid(ref, f))
            fids2.append(fid(ref2, f))
            log.detail(f"    {name}: draw {draw + 1} of {args.draws}: FID {fids[-1]:.2f} ({time.time() - t0:.0f}s)")
        fs = torch.cat(all_f)
        m = sum(fids) / len(fids)
        sd = (sum((v - m) ** 2 for v in fids) / max(1, len(fids) - 1)) ** 0.5
        results[name] = dict(fids=fids, mean=m, sd=sd, pooled=fid(ref, fs), n_pooled=len(fs), fids_unused=fids2, round=d.get("round"))
        log(f"{name}: FID {m:.2f} (draws {[round(v, 2) for v in fids]}, sd {sd:.2f}); all {len(fs)} samples pooled {results[name]['pooled']:.2f}; against {len(unused)} unused training images {sum(fids2) / len(fids2):.2f} ({[round(v, 2) for v in fids2]})")
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(results, f)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        names = list(results)
        ax.errorbar(range(len(names)), [results[k]["mean"] for k in names], yerr=[results[k]["sd"] for k in names], fmt="o")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("FID (10k, mean of draws)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "run.png"), dpi=80)
        plt.close(fig)
    log(f"done; {out}")


if __name__ == "__main__":
    main()
