"""Fresh samples from a train_depthwise.py run's saved chain (models/dDDD.pt: each depth's calibrated prior and its
discriminator), drawn as the run drew its pools: at each depth every code's token from log_softmax(log q_d + w
logit_d), for each w in --weights (0: the priors alone), and the codes move a depth down. Saved with real val codes
(val images coded by the same tree) for rejudge.py, so a depthwise chain is judged as any other sampler.

What the run keeps (artifacts/<job>/): run.log, run.full.log, samples.pt (real and each w's codes, float16), run.png
(each w's decoded samples above their closest training images).

Run from the repo: python sample_depthwise.py --run artifacts/<train_depthwise job> --weights 0,1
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
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import INK, _rows_grid  # noqa: E402
from dvae.remprior import RemDisc, RemPrior  # noqa: E402
from dvae.vprior import CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from train_depthwise import Codes  # noqa: E402

LN2 = math.log(2)


def load(cls, saved: dict, device):
    config = dict(saved["config"])
    config.pop("kind")
    net = cls(**config)
    net.load_state_dict({k: v.float() for k, v in saved["state_dict"].items()})
    return net.to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a train_depthwise.py run (its models/ and records.json)")
    p.add_argument("--weights", default="0,1", help="w for each sampler: log q + w logit (0: the priors alone)")
    p.add_argument("--n", type=int, default=2000, help="codes per sampler, and real val codes")
    p.add_argument("--chunk", type=int, default=500, help="real codes coded at once")
    p.add_argument("--batch", type=int, default=512, help="nodes through a network at once")
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--bf16", action="store_true", help="the networks under bfloat16 autocast (not on V100s)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== sample_depthwise.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    began = time.time()
    with open(os.path.join(args.run, "records.json")) as f:
        rargs = json.load(f)["args"]
    bf16 = args.bf16
    tree = VTree(rargs["tree"], device, rargs["depths"], node_batch=rargs.get("node_batch", 2048))
    K = tree.K
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    shape = tuple(qa.lat["shape"])
    weights = [float(w) for w in args.weights.split(",")]
    W = rargs["history"]
    log(f"run {args.run}: tree {rargs['tree']}, {K} depths, history {W}; {args.n} codes for each w in {weights}")

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16)

    # real: val images coded by the tree
    Zv = qa.lat["val"][:args.n].float().flatten(1)
    real = []
    for i in range(0, len(Zv), args.chunk):
        X = Zv[i:i + args.chunk].to(device)
        g, _ = tree.code(X, K)
        real.append((X - g.R).cpu())
    real = torch.cat(real)
    log(f"real: {len(real)} val images coded in {time.time() - began:.0f}s")

    gen = torch.Generator(device).manual_seed(args.seed)
    pools = {w: Codes(tree, None, args.n, W) for w in weights}
    t0 = time.time()
    for d in range(K):
        saved = torch.load(os.path.join(args.run, "models", f"d{d:03d}.pt"), map_location="cpu", weights_only=False)
        prior, disc = load(RemPrior, saved["prior"], device), load(RemDisc, saved["disc"], device)
        for w, c in pools.items():
            c.answers(d)
            cells = []
            with torch.no_grad():
                for i in torch.arange(c.n, device=device).split(args.batch):
                    with amp():
                        x = c.inputs(i)
                        logits = prior(x).float()
                        if w:
                            logits = logits + w * disc(x).float()
                    cells.append(torch.multinomial(logits.log_softmax(-1).exp(), 1, generator=gen)[:, 0])
            c.descend(torch.cat(cells))
        if (d + 1) % 32 == 0 or d + 1 == K:
            log.detail(f"    depth {d + 1} of {K}; {time.time() - t0:.0f}s")
    codes = dict(shape=list(shape), real=real.half(), **{f"w{w:g}": (-c.g.R).half().cpu() for w, c in pools.items()})
    torch.save(codes, os.path.join(out, "samples.pt"))
    log(f"sampled {args.n} codes for each w in {time.time() - t0:.0f}s")

    rows, labels = [qa.decode(real[:args.qa_n].to(device)).numpy()], ["real val, coded by the tree"]
    for w, c in pools.items():
        z = -c.g.R
        near, _ = qa.nearest(z[:args.qa_n])
        _, nd = qa.nearest_dist(z[:500])
        log(f"w = {w:g}: samples' median distance to the closest training image {nd.median().item():.4f} (val "
            f"images' {qa.val_nn:.4f})")
        rows += [qa.decode(z[:args.qa_n]).numpy(), near.numpy()]
        labels += [f"w = {w:g} samples", "closest training image"]
    fig, ax = plt.subplots(figsize=(16, 1.4 * len(rows) + 1))
    ax.imshow(_rows_grid(rows), interpolation="nearest")
    Hh = rows[0].shape[2]
    ax.set_yticks([r * (Hh + 4) + Hh / 2 for r in range(len(rows))])
    ax.set_yticklabels(labels, color=INK, fontsize=8)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"{os.path.basename(args.run.rstrip('/'))}: fresh samples and their closest training images",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "run.png"), dpi=100)
    plt.close(fig)
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


if __name__ == "__main__":
    main()
