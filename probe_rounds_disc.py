"""How much can a discriminator tell apart, level by level, of a flow-matching generator's trajectory points against
reals noised to the same level? (train_rounds_k.py's discriminator sits at chance after a round's few hundred steps; this
trains it long, in several settings, on one fixed set of trajectories from v0, and reports held-out loss, accuracy and ESS
by level.) Each setting starts from a fresh discriminator and sees the same trajectories and held-out sets.

Kept (artifacts/<job>/): run.log, run.full.log, run.png (held-out loss by level against steps, per setting),
disc_<setting>.pt (its best by mean held-out loss), results.json.

Run from the repo: python probe_rounds_disc.py --init artifacts/966b-discloop-shared-l40s/fm_best.pt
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import _style  # noqa: E402
from train_discflow import Level, TauDisc, UNet, noised, sinusoid, zero_init  # noqa: E402

SETTINGS = {  # name: (reals, kind ("tau", channels) or ("unet", None), lr, batch, augment)
    "base": ("shared", ("tau", 64), 2e-4, 128, False),
    "fresh": ("fresh", ("tau", 64), 2e-4, 128, False),
    "wide": ("shared", ("tau", 128), 2e-4, 128, False),
    "big-batch": ("shared", ("tau", 64), 5e-4, 512, False),
    "wide-fresh": ("fresh", ("tau", 128), 2e-4, 128, False),
    "unet-up-aug": ("shared", ("unet", "up"), 2e-5, 128, True),
    "unet-up-fresh": ("fresh", ("unet", "up"), 2e-5, 128, True),
    "unet-up-slow": ("shared", ("unet", "up"), 5e-6, 128, True),
    "unet-up-head": ("shared", ("unet", "up-frozen"), 1e-3, 128, True),
    "base-aug": ("shared", ("tau", 64), 2e-4, 128, True),
    "unet-aug": ("shared", ("unet", None), 2e-5, 128, True),
    "unet-aug-fresh": ("fresh", ("unet", None), 2e-5, 128, True),
    "unet-noaug": ("shared", ("unet", None), 2e-5, 128, False),
    "unet-head": ("shared", ("unet", "frozen"), 1e-3, 128, True),
    "unet-slow": ("shared", ("unet", None), 5e-6, 128, True),
}


class UNetDisc(torch.nn.Module):
    """Real-or-sampled logit for images at level t: the generator's own U-Net encoder and middle (v0's weights, not any
    outside pretraining), mean-pooled features at every resolution, a two-layer head with zero output."""

    def __init__(self, v0, frozen, up=False):
        super().__init__()
        self.up = up
        self.net = copy.deepcopy(v0)
        for q in self.net.parameters():
            q.requires_grad_(not frozen)
        self.frozen = frozen
        c = self.net.ch
        widths = [c, 2 * c, 2 * c]  # (what the encoder leaves at 32, 16 and 8 pixels: mults (1, 2, 2))
        self.in_ = sum(widths) + 2 * c + (sum(widths) if up else 0)  # (up: means and stds of the decoder's blocks' last outputs)
        self.in_ = self.in_ * 2 if up else self.in_
        self.head = torch.nn.Sequential(torch.nn.Linear(self.in_, 256), torch.nn.SiLU(), torch.nn.Dropout(0.1),
                                        torch.nn.Linear(256, 1))
        zero_init(self.head[-1])

    def forward(self, tau, x):
        n = self.net
        with torch.set_grad_enabled(not self.frozen and torch.is_grad_enabled()):
            e = n.temb(sinusoid(tau * 1000, n.ch))
            h = n.inp(x)
            hs = [h]
            for blk in n.down:
                h = blk(h, e)
                hs.append(h)
            mid = n.mid2(n.mida(n.mid1(h, e)), e)
            at = {}
            for f in hs:
                at[f.shape[-1]] = f.mean((2, 3))  # (the last feature at each resolution: 32, 16, 8)
            if self.up:
                def both(f):
                    return torch.cat([f.mean((2, 3)), f.std((2, 3))], 1)

                at = {}
                for f in hs:
                    at[f.shape[-1]] = both(f)
                up_at, h = {}, mid
                for blk in n.up:
                    h = blk(torch.cat([h, hs.pop()], 1), e) if isinstance(blk, Level) else blk(h, e)
                    up_at[h.shape[-1]] = both(h)
                feats = torch.cat([at[k] for k in sorted(at, reverse=True)] + [both(mid)]
                                  + [up_at[k] for k in sorted(up_at, reverse=True)], 1)
            else:
                feats = torch.cat([at[k] for k in sorted(at, reverse=True)] + [mid.mean((2, 3))], 1)
        return self.head(feats.float())[:, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--held", type=int, default=5120)
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--n-samples", type=int, default=40960)
    p.add_argument("--fake-held", type=int, default=4096)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--check", type=int, default=500)
    p.add_argument("--settings", default=",".join(SETTINGS))
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== probe_rounds_disc.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    torch.manual_seed(0)
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    all_u8 = torch.cat([load_images("cifar10", "train", args.data_root), load_images("cifar10", "val", args.data_root)])
    perm = torch.randperm(len(all_u8), generator=torch.Generator().manual_seed(0))
    used_u8, held_u8 = all_u8[perm[:args.n]].to(device), all_u8[perm[args.n:args.n + args.held]]
    fresh_u8 = all_u8[perm[args.n + args.held:]].to(device)
    held_real = held_u8.to(device).float() / 127.5 - 1
    held_z = torch.randn(held_real.shape, device=device, generator=torch.Generator(device).manual_seed(12345))
    gen = torch.Generator(device).manual_seed(1)
    LEVELS = [i / 16 for i in range(2, 16)]
    KT = torch.tensor(LEVELS, device=device)
    NL = len(LEVELS)

    def real_batch(src, n):
        x = src[torch.randint(0, len(src), (n,), device=device, generator=gen)].float() / 127.5 - 1
        flip = torch.rand(n, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    v0 = UNet(args.ch).to(device)
    v0.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["ema"])
    v0.eval()
    net = torch.compile(v0) if args.compile else v0
    points = torch.empty((NL, args.n_samples, 3, 32, 32), dtype=torch.float16, device=device)
    t0, last = time.time(), time.time()
    with torch.no_grad():
        for s in range(0, args.n_samples, args.chunk):
            m = min(args.chunk, args.n_samples - s)
            x = torch.randn(m, 3, 32, 32, device=device, generator=gen)
            for i in range(32):
                t, u = 1 - i / 32, 1 - (i + 1) / 32
                if u < LEVELS[0] - 1e-6:
                    break
                with amp():
                    a = net(torch.full((m,), t, device=device), x).float()
                xe = x + (t - u) * a
                with amp():
                    b = net(torch.full((m,), u, device=device), xe).float()
                x = x + (t - u) * 0.5 * (a + b)
                for j, k in enumerate(LEVELS):
                    if abs(u - k) < 1e-6:
                        points[j, s:s + m] = x.half()
            if time.time() - last > 30:
                log.detail(f"    sampling {s + m} of {args.n_samples} trajectories")
                last = time.time()
    log(f"{args.n_samples} trajectories in {time.time() - t0:.0f}s")
    held_ids = torch.arange(args.fake_held, device=device)
    results: dict = {}

    def evaluate(disc):
        """Per level: held-out loss, accuracy, ESS (the smaller of the fakes' and 1 / E_real[w])."""
        disc.eval()
        loss, acc, ess, mean_w = [], [], [], []
        with torch.no_grad():
            for j in range(NL):
                lr_, lf = [], []
                for s in range(0, args.held, 1024):
                    x0, z = held_real[s:s + 1024], held_z[s:s + 1024]
                    with amp():
                        lr_.append(disc(KT[j].expand(len(x0)), noised(x0, KT[j].expand(len(x0)), z)).float())
                for s in range(0, args.fake_held, 1024):
                    x = points[j, held_ids[s:s + 1024]].float()
                    with amp():
                        lf.append(disc(KT[j].expand(len(x)), x).float())
                r, f = torch.cat(lr_), torch.cat(lf)
                loss.append(0.5 * (F.softplus(-r).mean() + F.softplus(f).mean()).item())
                acc.append(50 * ((r > 0).float().mean() + (f < 0).float().mean()).item())
                m = torch.logsumexp(f, 0) - math.log(len(f))
                e_f = torch.exp(2 * torch.logsumexp(f, 0) - torch.logsumexp(2 * f, 0)).item() / len(f)
                e_r = torch.exp(-(torch.logsumexp(r, 0) - math.log(len(r)))).item()
                ess.append(min(e_f, e_r))
                mean_w.append(m.item())
        return loss, acc, ess, mean_w

    def shift(x):
        """x moved by up to 3 pixels either way, per image, and flipped for half (the same for reals and fakes; noise
        is iid, so moving a noised image is the same as noising a moved one)."""
        m, size = len(x), 32
        dx, dy = (torch.randint(-3, 4, (m,), device=device, generator=gen) for _ in range(2))
        pad = F.pad(x, (3, 3, 3, 3), mode="reflect")
        ys = (torch.arange(size, device=device)[None] + 3 + dy[:, None])
        xs = (torch.arange(size, device=device)[None] + 3 + dx[:, None])
        x = pad[torch.arange(m, device=device)[:, None, None], :, ys[:, :, None], xs[:, None, :]].permute(0, 3, 1, 2)
        flip = torch.rand(m, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    for name in args.settings.split(","):
        reals, (kind, ch), lr, B, aug = SETTINGS[name]
        src = used_u8 if reals == "shared" else fresh_u8
        torch.manual_seed(1)
        disc = (TauDisc(ch) if kind == "tau" else UNetDisc(v0, str(ch).endswith("frozen"), str(ch).startswith("up"))).to(device)
        dnet = torch.compile(disc) if args.compile else disc
        head_lr = 1e-3 if kind == "unet" else lr
        groups = [dict(params=[q for n, q in disc.named_parameters() if q.requires_grad and not n.startswith("head")], lr=lr),
                  dict(params=[q for n, q in disc.named_parameters() if q.requires_grad and n.startswith("head")], lr=head_lr)]
        opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
        curve: list = []
        best, best_sd, t1, acc_t = float("inf"), None, time.time(), []
        y = torch.cat([torch.zeros(B), torch.ones(B)]).to(device)
        for s in range(1, args.steps + 1):
            disc.train()
            lev = torch.randint(0, NL, (B,), device=device, generator=gen)
            idx = torch.randint(args.fake_held, args.n_samples, (B,), device=device, generator=gen)
            with torch.no_grad():
                xf = points[lev, idx].float()
                xr = noised(real_batch(src, B), KT[lev], torch.randn_like(xf))
                if aug:
                    xf, xr = shift(xf), shift(xr)
            with amp():
                lg = dnet(torch.cat([KT[lev], KT[lev]]), torch.cat([xf, xr])).float()
            loss = F.binary_cross_entropy_with_logits(lg, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            acc_t.append(loss.detach())
            if s % args.check == 0 or s == args.steps:
                hl, ac, es, mw = evaluate(dnet)
                tl = torch.stack(acc_t).mean().item()
                acc_t = []
                curve.append(dict(step=s, train=tl, held=hl, acc=ac, ess=es, log_mean_w=mw))
                mean = sum(hl) / NL
                star = mean < best
                if star:
                    best, best_sd = mean, copy.deepcopy(disc.state_dict())
                log.detail(f"    {name} step {s} of {args.steps} ({time.time() - t1:.0f}s): training loss {tl:.4f}, held-out {mean:.4f}{' *' if star else ''}; by level "
                           f"{[round(v, 3) for v in hl]}")
        torch.save(dict(disc=best_sd, setting=SETTINGS[name], best=best), os.path.join(out, f"disc_{name}.pt"))
        assert best_sd is not None
        disc.load_state_dict(best_sd)
        hl, ac, es, mw = evaluate(disc)
        results[name] = dict(curve=curve, loss=hl, acc=ac, ess=es, log_mean_w=mw, levels=LEVELS)
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(results, f)
        log(f"{name}: best held-out {best:.4f} (chance 0.6931) after {args.steps} steps, {time.time() - t1:.0f}s; by level "
            f"accuracy {dict(zip([round(k, 3) for k in LEVELS], [round(a, 1) for a in ac]))}; ESS {[round(e, 2) for e in es]}; log mean w {[round(m, 2) for m in mw]}")
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for nm, res in results.items():
            xs = [c["step"] for c in res["curve"]]
            ax[0].plot(xs, [sum(c["held"]) / NL for c in res["curve"]], label=nm)
            ax[1].plot(LEVELS, res["acc"], "o-", markersize=3, label=nm)
        for a, (ti, xl, yl) in zip(ax, (("held-out discriminator loss (chance 0.693)", "step", "loss"),
                                        ("held-out accuracy by noise level k", "k", "percent"))):
            a.legend(frameon=False, fontsize=8)
            _style(a, ti, xl, yl)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "run.png"), dpi=80)
        plt.close(fig)
    log(f"done in {(time.time() - t0) / 3600:.2f} h; {out}")


if __name__ == "__main__":
    main()
