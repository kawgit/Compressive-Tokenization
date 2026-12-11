"""Re-scores the codes runs saved (train_guide.py's and train_depthwise.py's samples.pt: real val codes and each
sampler's, float16) with train_guide.py's cross-validated fresh judge, so runs are compared on the same footing (one
judge recipe, several seeds) without sampling again.

Each run's samples are judged against that run's own real codes (the same val images coded by the same tree, when
the runs share a tree). Scores: the folds' mean held-out log trust in the samples (-ln 2 when the judge cannot tell),
accuracy (and its spread over folds) and loss.

What the run keeps (artifacts/<job>/): run.log, run.full.log, records.json.

A stronger judge, to see how far the default one is from telling samples apart: --channels widens its net, --flip
and --shift augment its training batches, and --pixels judges the codes decoded to images by the outer decoder of
the tree's latents instead of the codes.

Run from the repo: python rejudge.py artifacts/<run> [artifacts/<run> ...] [--seeds 2] [--real <run>/samples.pt]
    [--channels 128] [--flip] [--shift 1] [--pixels artifacts/<tree>]
"""

import argparse
import contextlib
import json
import math
import os
import time
from typing import Callable

import torch

from dvae.artifacts import artifact
from dvae.data import get_device
from dvae.logs import RunLog
from dvae.outer import decode_latents, load_outer
from train_guide import judge

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders holding a samples.pt")
    p.add_argument("--real", default=None, help="another run's samples.pt whose real codes every run's samples are "
                   "judged against (a cross-check: real codes coded on another GPU)")
    p.add_argument("--seeds", type=int, default=1, help="cross-validated judges per sampler, each its own seed")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--channels", type=int, default=64, help="the judge's width")
    p.add_argument("--arch", choices=("res", "patch", "global"), default="res", help="res: judge_prior.py's ResDisc "
                   "(residual blocks with GroupNorm: no plateau, 914; the default since 11-20); patch: LatentDisc "
                   "(15x15-pixel features, averaged: every judge before); global: GlobalDisc (a dense head)")
    p.add_argument("--flip", action="store_true", help="augment the judge's batches by left-right mirroring")
    p.add_argument("--shift", type=int, default=0, help="augment the judge's batches by translations up to this")
    p.add_argument("--pixels", default=None, help="a tree run: judge the codes decoded by its latents' outer decoder")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== rejudge.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    records: dict = dict(args=vars(args), scores={})
    began = time.time()
    decode: Callable[[torch.Tensor], torch.Tensor] | None = None
    if args.pixels:
        with open(os.path.join(args.pixels, "records.json")) as f:
            outer, lat = load_outer(json.load(f)["args"]["outer"], device)

        def to_images(z: torch.Tensor) -> torch.Tensor:
            return decode_latents(outer, lat, z.to(device), contextlib.nullcontext).cpu()
        decode = to_images
    for run in args.runs:
        codes = torch.load(os.path.join(run, "samples.pt"), map_location="cpu")
        shape, real = tuple(codes["shape"]), codes["real"]
        if args.real:
            real = torch.load(args.real, map_location="cpu")["real"]
        if decode is not None:
            real = decode(real)
            side = math.isqrt(real.shape[1] // 3)
            shape = (3, side, side)
        for key, z in codes.items():
            if key in ("shape", "real"):
                continue
            if decode is not None:
                z = decode(z)
            got = [judge(real, z, shape, args.patience, args.seed + 1000 * s, device, log, args.folds, args.channels,
                         args.flip, args.shift, args.arch) for s in range(args.seeds)]
            score = {k: sum(g[k] for g in got) / len(got) for k in ("loss", "log_trust", "acc", "acc_sd", "epoch")}
            records["scores"][f"{os.path.basename(run.rstrip('/'))}:{key}"] = dict(**score, n=len(z), seeds=got)
            log(f"{os.path.basename(run.rstrip('/'))} {key}: log trust {score['log_trust']:.4f} (-ln 2 = {-LN2:.4f}), "
                f"accuracy {score['acc'] * 100:.1f}% (folds' sd {score['acc_sd'] * 100:.1f}%), held-out loss "
                f"{score['loss']:.4f} (2 ln 2 = {2 * LN2:.4f}); {len(z)} samples")
            with open(os.path.join(out, "records.json"), "w") as f:
                json.dump(records, f)
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


if __name__ == "__main__":
    main()
