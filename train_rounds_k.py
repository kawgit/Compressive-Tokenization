"""Discriminator-reweighted flow matching in rounds, on few CIFAR images (the user, 11-30: weights measured at noise
level k train only the levels above k, from x_k alone). Follows train_discloop.py, whose continuous loop collapsed.

A flow-matching checkpoint v0 (--init: an fm_best.pt, held by train_discloop.py) starts it. Each round:
  1. the frozen generator v draws --n-samples trajectories from t = 1 (Heun, --sample-steps in t) down to the lowest
     of the levels in --levels, its points at each level kept;
  2. the discriminator D(k, x) trains on reals noised to k against those points, over all levels, early-stopped on
     held-out reals and held-out trajectories (--held-frac), and the best of its checks is kept;
  3. weights w = exp(D(k, x_k)), each level's divided by its mean over the trajectories it trains on. A level counts
     only if its ESS (the smaller of its fakes' 1 / E[w^2] and 1 / E_held-out-reals[w]) is at least --min-ess and its
     held-out fakes' mean weight is within e^[-1, 1] (a saturated discriminator's is ~0);
  4. for each t, k(t) minimises the measured mean of w^2 |v - T|^2 over held-out trajectories, T the target below;
  5. the denoiser trains --denoiser-steps steps from t ~ logit-normal above the lowest t with a usable level: a
     trajectory's x_k is noised to t with fresh noise and the target is T = (t z / s - x) / (1 - t), a = (1 - t) /
     (1 - k), s^2 = t^2 - (a k)^2, x = a x_k + s z; the loss |v - T|^2 (v here is x1 - x0, so the network, which
     predicts x0 - x1, is compared with -T) is weighted by w and by min(1, --vcap / (the measured second moment of
     the weighted residual at t)), so a noisy level does not take all of the gradient;
  6. below that lowest t the generator uses v0.

--weights none: every weight 1 (control). --disc-reals: shared (v0's images), fresh (images it never saw: an upper
bound on the method with a discriminator that cannot memorise) or both.

The same images as train_discloop.py: --n of the 50k, --held others; FID (Inception, judging only) against the test
images, from each round's own trajectories carried on to t = 0 by v0. The yardstick is the held-out flow-matching
loss of v in fixed t bins, against v0's on the same noise, above the lowest trained t.

Kept (artifacts/<job>/): run.log (+ run.full.log), run.png, samples.png, best.pt (the round with the lowest held-out
loss over the trained t's against v0's), gen_rXX.pt every --keep-every rounds, state.pt (resume: --resume),
history.json.

Run from the repo: python train_rounds_k.py --init artifacts/966b-discloop-shared-l40s/fm_best.pt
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
import torchvision  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import INK, MUTED, _style  # noqa: E402
from probe_rounds_disc import UNetDisc  # noqa: E402
from train_discflow import TauDisc, UNet, noised  # noqa: E402

BINS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97]  # t's of the held-out loss and of the search for k(t)


def frozen_copy(net):
    c = copy.deepcopy(net).eval()
    for p in c.parameters():
        p.requires_grad_(False)
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="an fm_best.pt")
    p.add_argument("--hours", type=float, default=11.0)
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--held", type=int, default=5120)
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--disc", choices=("tau", "unet", "unet-up", "unet-up-head"), default="tau", help="unet: the generator's own encoder, v0's weights")
    p.add_argument("--disc-aug", action="store_true", help="shift both sides by up to 3 pixels, and flip, when training D")
    p.add_argument("--residual", type=float, default=0.0, help="eta > 0: train toward v_old + eta (w - b)(T - v_old), v_old the "
                   "round's starting generator, b = exp D(t, x): no change at w = 1")
    p.add_argument("--crossfit", action="store_true", help="the denoiser trains on trajectories the discriminator never saw (it "
                   "trains on one half, the denoiser on the other)")
    p.add_argument("--restore", choices=("w", "one"), default="w", help="--residual: the pull-back's coefficient, w or 1")
    p.add_argument("--anchor", type=float, default=0.0, help="rho: with --residual, pull toward (1 - rho) v_old + rho v0")
    p.add_argument("--unet-lr", type=float, default=2e-5)
    p.add_argument("--disc-reals", choices=("shared", "fresh", "both"), default="shared")
    p.add_argument("--weights", choices=("disc", "none", "shuffle"), default="disc")
    p.add_argument("--source", choices=("samples", "reals"), default="samples", help="what the denoiser trains on: the "
                   "trajectories, or v0's own images noised to the levels (weights 1): a control for the optimizer's share of any drift")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--ema", type=float, default=0.998, help="the generator: an EMA of the denoiser within and across rounds")
    p.add_argument("--disc-lr", type=float, default=2e-4)
    p.add_argument("--disc-steps", type=int, default=800, help="a round's cap")
    p.add_argument("--disc-first", type=int, default=3000, help="round 1's cap")
    p.add_argument("--disc-check", type=int, default=100)
    p.add_argument("--disc-patience", type=int, default=5)
    p.add_argument("--n-samples", type=int, default=20480)
    p.add_argument("--held-frac", type=float, default=0.125, help="trajectories held out of the discriminator")
    p.add_argument("--levels", type=str, default="2-15", help="stored levels, as multiples of 1/16: low-high")
    p.add_argument("--sample-steps", type=int, default=32)
    p.add_argument("--denoiser-steps", type=int, default=800)
    p.add_argument("--min-ess", type=float, default=0.05)
    p.add_argument("--min-signal", type=float, default=0.0, help="a level counts only if the discriminator's held-out loss "
                   "there is below log 2 by this much (0: no test)")
    p.add_argument("--vcap", type=float, default=0.3)
    p.add_argument("--k-samples", type=int, default=512, help="held-out trajectories a pair (k, t) is measured on")
    p.add_argument("--keep-every", type=int, default=10)
    p.add_argument("--fid-n", type=int, default=10000)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", default=None)
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_rounds_k.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}}}")
    began = time.time()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8
    B = args.batch

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    # data, split exactly as train_discloop.py's
    all_u8 = torch.cat([load_images("cifar10", "train", args.data_root), load_images("cifar10", "val", args.data_root)])
    perm = torch.randperm(len(all_u8), generator=torch.Generator().manual_seed(0))
    used_u8 = all_u8[perm[:args.n]].to(device)
    held_u8 = all_u8[perm[args.n:args.n + args.held]]
    fresh_u8 = all_u8[perm[args.n + args.held:]].to(device)
    test_u8 = load_images("cifar10", "test", args.data_root)
    disc_src = {"shared": used_u8, "fresh": fresh_u8, "both": torch.cat([used_u8, fresh_u8])}[args.disc_reals]
    gen = torch.Generator(device).manual_seed(args.seed + 1)

    def to_float(u8):
        return u8.to(device).float() / 127.5 - 1

    def real_batch(src, n):
        x = to_float(src[torch.randint(0, len(src), (n,), device=device, generator=gen)])
        flip = torch.rand(n, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    held_real = to_float(held_u8)
    hg = torch.Generator(device).manual_seed(12345)
    held_z = torch.randn(held_real.shape, device=device, generator=hg)
    lo, hi = (int(x) for x in args.levels.split("-"))
    LEVELS = [i / 16 for i in range(lo, hi + 1)]
    KT = torch.tensor(LEVELS, device=device)
    NL = len(LEVELS)
    n_held = int(args.held_frac * args.n_samples)
    half = n_held + (args.n_samples - n_held) // 2
    tr = slice(half, None) if args.crossfit else slice(n_held, None)  # (trajectories the denoiser trains on)
    v_lo = half if args.crossfit else n_held

    # networks
    v0 = UNet(args.ch).to(device)
    init = torch.load(args.init, map_location=device, weights_only=False)
    v0.load_state_dict(init["ema"])
    v0 = frozen_copy(v0)  # (the starting network, and what --anchor pulls toward)
    low_path = init.get("v0", args.init)  # (an earlier round's generator: below its tlo it still uses the network it came from)
    v_low = UNet(args.ch).to(device)
    v_low.load_state_dict(torch.load(low_path, map_location=device, weights_only=False)["ema"])
    v_low = frozen_copy(v_low)
    denoiser = copy.deepcopy(v0)
    for q in denoiser.parameters():
        q.requires_grad_(True)
    cur = frozen_copy(denoiser)
    disc = (TauDisc(args.disc_channels) if args.disc == "tau" else UNetDisc(v0, args.disc == "unet-up-head", args.disc.startswith("unet-up"))).to(device)
    if args.disc == "tau":
        dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    else:
        heads = [q for n, q in disc.named_parameters() if n.startswith("head")]
        body = [q for n, q in disc.named_parameters() if not n.startswith("head") and q.requires_grad]
        dopt = torch.optim.AdamW([dict(params=body, lr=args.unet_lr)] * bool(body) + [dict(params=heads, lr=1e-3)], weight_decay=0.01)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    dscaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    tc = torch.compile(denoiser) if args.compile else denoiser
    c0 = torch.compile(v0) if args.compile else v0
    c_low = torch.compile(v_low) if args.compile else v_low
    cc = torch.compile(cur) if args.compile else cur
    dnet = torch.compile(disc) if args.compile else disc

    state: dict = dict(round=0, best=float("inf"), best_round=-1, hours=0.0)
    hist: list = []
    tlo = float(init.get("tlo", 1.0)) if "v0" in init else 1.0
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        for name, net in (("denoiser", denoiser), ("cur", cur), ("disc", disc), ("opt", opt), ("dopt", dopt),
                          ("scaler", scaler), ("dscaler", dscaler)):
            net.load_state_dict(saved[name])
        state, hist, tlo = saved["state"], saved["hist"], saved["tlo"]
        gen.manual_seed(args.seed + 1 + state["round"])
        log(f"resumed from {args.resume}: {state['round']} rounds done, {state['hours']:.2f} h")
    hours0 = state["hours"]

    def hours():
        return hours0 + (time.time() - began) / 3600

    def follow():
        with torch.no_grad():
            for a, b in zip(cur.parameters(), denoiser.parameters()):
                a.lerp_(b, 1 - args.ema)

    def shift(x):
        """x moved by up to 3 pixels either way, per image, and flipped for half (noise is iid: no need to redraw it)."""
        m = len(x)
        dx, dy = (torch.randint(-3, 4, (m,), device=device, generator=gen) for _ in range(2))
        pad = F.pad(x, (3, 3, 3, 3), mode="reflect")
        rng = torch.arange(32, device=device)[None] + 3
        x = pad[torch.arange(m, device=device)[:, None, None], :, (rng + dy[:, None])[:, :, None], (rng + dx[:, None])[:, None, :]]
        x = x.permute(0, 3, 1, 2)
        flip = torch.rand(m, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    def bv(t):
        return t[:, None, None, None]

    def net_v(tv, x, t):
        """x0 - x1 from the generator at t (a float): v0 below the lowest trained t, else the current net."""
        return (cc if t >= tlo else c_low)(tv, x).float()

    @torch.no_grad()
    def trajectories(n, down_to_zero=False):
        """(x_k [levels, n, 3, 32, 32] as fp16, and x_0 clamped, from t = 1 by Heun)."""
        points = torch.empty((NL, n, 3, 32, 32), dtype=torch.float16, device=device)
        ends = torch.empty((n, 3, 32, 32), device=device) if down_to_zero else None
        steps = args.sample_steps
        t_all = [1 - i / steps for i in range(steps + 1)]
        low = min(LEVELS)
        last = time.time()
        for s in range(0, n, args.chunk):
            m = min(args.chunk, n - s)
            x = torch.randn(m, 3, 32, 32, device=device, generator=gen)
            for i in range(steps):
                t, u = t_all[i], t_all[i + 1]
                if not down_to_zero and u < low - 1e-6:
                    break
                h = t - u
                with amp():
                    a = net_v(torch.full((m,), t, device=device), x, t)
                xe = x + h * a
                with amp():
                    b = net_v(torch.full((m,), u, device=device), xe, u)
                x = x + h * 0.5 * (a + b)
                for j, k in enumerate(LEVELS):
                    if abs(u - k) < 1e-6:
                        points[j, s:s + m] = x.half()
            if ends is not None:
                ends[s:s + m] = x.clamp(-1, 1)
            if time.time() - last > 30:
                log.detail(f"    sampling {s + m} of {n} trajectories")
                last = time.time()
        return points, ends

    def target(x_k, k, t):
        """(x, the network's target x0 - x1) for x_k [m, ...] at levels k [m] noised to t [m]."""
        a = (1 - t) / (1 - k)
        s = (t * t - (a * k) ** 2).clamp(min=1e-8).sqrt()
        z = torch.randn_like(x_k)
        x = bv(a) * x_k + bv(s) * z
        return x, -(bv(t / s) * z - x) / bv(1 - t)

    @torch.no_grad()
    def logits(points, idx, j, n=1024):
        """The (evaluation-mode) discriminator's logits for trajectories idx at level j."""
        disc.eval()
        ls = []
        for s in range(0, len(idx), n):
            x = points[j, idx[s:s + n]].float()
            with amp():
                ls.append(dnet(KT[j].expand(len(x)), x).float())
        return torch.cat(ls)

    @torch.no_grad()
    def real_logits(j, n=1024):
        disc.eval()
        ls = []
        for s in range(0, args.held, n):
            x0, z = held_real[s:s + n], held_z[s:s + n]
            with amp():
                ls.append(dnet(KT[j].expand(len(x0)), noised(x0, KT[j].expand(len(x0)), z)).float())
        return torch.cat(ls)

    @torch.no_grad()
    def held_bins(net, n=512):
        """Per t of BINS: mean held-out flow-matching loss of net, on the same images and noise each time."""
        outs = []
        for t in BINS:
            tot = 0.0
            for s in range(0, args.held, n):
                x0, z = held_real[s:s + n], held_z[s:s + n]
                tv = torch.full((len(x0),), t, device=device)
                with amp():
                    e = net(tv, noised(x0, tv, z))
                tot += (e.float() - (x0 - z)).square().mean((1, 2, 3)).sum().item()
            outs.append(tot / args.held)
        return outs

    # judging (Inception)
    inception, ref_feats = None, None
    if args.fid_n:
        inception = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
        setattr(inception, "fc", torch.nn.Identity())
        inception = inception.to(device).eval()
    imean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    istd = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.no_grad()
    def features(x01):
        assert inception is not None
        outs = []
        for s in range(0, len(x01), 500):
            x = F.interpolate(x01[s:s + 500].to(device).float(), size=(299, 299), mode="bilinear", align_corners=False)
            with amp():
                outs.append(inception((x - imean) / istd).float().double().cpu())
        return torch.cat(outs)

    def fid(a, b):
        s1, s2 = torch.cov(a.T), torch.cov(b.T)
        tr = torch.linalg.eigvals(s1 @ s2).sqrt().real.sum()
        return ((a.mean(0) - b.mean(0)).square().sum() + s1.trace() + s2.trace() - 2 * tr).item()

    if inception is not None:
        ref_feats = features(test_u8.float() / 255)
    base_bins = held_bins(v0)
    log(f"denoiser from {args.init}; discriminator's reals {len(disc_src)} ({args.disc_reals}); levels {LEVELS}; "
        f"{args.n_samples} trajectories a round ({n_held} held out); {'bf16' if bf16 else 'fp16' if cuda else 'fp32'}; "
        f"v0's held-out loss by t {dict(zip(BINS, [round(b, 4) for b in base_bins]))}; {time.time() - began:.0f}s so far")

    def save():
        state["hours"] = hours()
        tmp = os.path.join(out, "state.pt.tmp")
        torch.save(dict(denoiser=denoiser.state_dict(), cur=cur.state_dict(), disc=disc.state_dict(),
                        opt=opt.state_dict(), dopt=dopt.state_dict(), scaler=scaler.state_dict(),
                        dscaler=dscaler.state_dict(), state=state, hist=hist, tlo=tlo, args=vars(args)), tmp)
        os.replace(tmp, os.path.join(out, "state.pt"))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(dict(hist=hist, state=state, args=vars(args), base_bins=base_bins), f)

    while state["round"] < args.rounds and hours() < args.hours:
        r = state["round"] + 1
        rec: dict = dict(round=r, hours=hours(), tlo_sampled=tlo)
        # 1. trajectories of the frozen generator (carried on to t = 0 for the FID of the generator that made them)
        t0 = time.time()
        points, ends = trajectories(args.n_samples, down_to_zero=True)
        rec["sample_s"] = time.time() - t0
        assert ends is not None
        if inception is not None and ref_feats is not None:
            rec["fid"] = fid(ref_feats, features((ends[:args.fid_n].float() + 1) / 2))
        torchvision.utils.save_image((ends[:64].float() + 1) / 2, os.path.join(out, "samples.png"), nrow=8)
        shown = ((ends[:64].float() + 1) / 2).cpu()
        del ends
        log.detail(f"  round {r}: {args.n_samples} trajectories in {rec['sample_s']:.0f}s, FID of their generator {rec.get('fid', float('nan')):.2f}")

        # 2. the discriminator, on all levels
        if args.weights != "none":
            cap = args.disc_first if state["round"] == 0 else args.disc_steps
            hl = torch.full((NL,), float("nan"), device=device)
            best_loss, best_sd, bad, losses, stopped_at = float("inf"), None, 0, [], cap
            train_ids = torch.arange(n_held, half if args.crossfit else args.n_samples, device=device)
            held_ids = torch.arange(n_held, device=device)
            for s in range(1, cap + 1):
                disc.train()
                lev = torch.randint(0, NL, (B,), device=device, generator=gen)
                n_idx = train_ids[torch.randint(0, len(train_ids), (B,), device=device, generator=gen)]
                with torch.no_grad():
                    x_f = points[lev, n_idx].float()
                    x_r = noised(real_batch(disc_src, B), KT[lev], torch.randn_like(x_f))
                    if args.disc_aug:
                        x_f, x_r = shift(x_f), shift(x_r)
                with amp():
                    lg = dnet(torch.cat([KT[lev], KT[lev]]), torch.cat([x_f, x_r])).float()
                dl = F.binary_cross_entropy_with_logits(lg, torch.cat([torch.zeros(B), torch.ones(B)]).to(device))
                dopt.zero_grad(set_to_none=True)
                dscaler.scale(dl).backward()
                dscaler.unscale_(dopt)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                dscaler.step(dopt)
                dscaler.update()
                losses.append(dl.detach())
                if s % args.disc_check == 0 or s == cap:
                    hl = torch.stack([0.5 * (F.softplus(-real_logits(j)).mean() + F.softplus(logits(points, held_ids, j)).mean())
                                      for j in range(NL)])
                    h = hl.mean().item()
                    better = h < best_loss
                    log.detail(f"    discriminator step {s} of {cap}: training loss {torch.stack(losses[-args.disc_check:]).mean():.4f}, held-out {h:.4f}"
                               f"{' *' if better else f' (best {best_loss:.4f})'}; by level {[round(v, 3) for v in hl.tolist()]}")
                    if better:
                        best_loss, best_sd, bad = h, copy.deepcopy(disc.state_dict()), 0
                    else:
                        bad += 1
                        if bad >= args.disc_patience:
                            stopped_at = s
                            break
            assert best_sd is not None
            disc.load_state_dict(best_sd)
            disc.eval()
            rec.update(disc_held=best_loss, disc_steps=stopped_at)
            # 3. weights and which levels count
            logw_all, ess, mean_held, real_mean, ok = [], [], [], [], []
            for j in range(NL):
                lw = logits(points, torch.arange(args.n_samples, device=device), j)
                lw_tr, lw_he = lw[tr], lw[:n_held]
                lr_ = real_logits(j)
                m_tr = torch.logsumexp(lw_tr, 0) - math.log(len(lw_tr))  # log mean of w
                m_he = torch.logsumexp(lw_he, 0) - math.log(n_held)
                e_fake = torch.exp(2 * torch.logsumexp(lw_tr, 0) - torch.logsumexp(2 * lw_tr, 0)) / len(lw_tr)
                e_real = torch.exp(-(torch.logsumexp(lr_, 0) - math.log(len(lr_))))
                ess.append(min(e_fake.item(), e_real.item()))
                mean_held.append(m_he.item())
                real_mean.append(lr_.mean().item())
                signal = math.log(2) - 0.5 * (F.softplus(-lr_).mean() + F.softplus(lw_he).mean()).item()
                ok.append(ess[-1] >= args.min_ess and abs(m_he.item()) < 1.0 and signal >= args.min_signal)
                logw_all.append(lw - m_tr)
            rec.update(ess=ess, log_mean_w_held=mean_held, held_real_logit=real_mean, ok=ok,
                       disc_loss_by_level=hl.tolist())
            log.detail(f"    weights: ESS by level {[round(e, 3) for e in ess]}, log mean w on held-out samples "
                       f"{[round(m, 2) for m in mean_held]}, usable {[LEVELS[j] for j in range(NL) if ok[j]]}")
            if args.weights == "shuffle":  # (control: the same weights on the wrong samples: the noise of w without its information)
                perm_ = torch.randperm(args.n_samples - v_lo, device=device, generator=gen) + v_lo
                for j in range(NL):
                    logw_all[j] = logw_all[j].clone()
                    logw_all[j][v_lo:] = logw_all[j][perm_]
        else:
            logw_all = [torch.zeros(args.n_samples, device=device) for _ in range(NL)]
            ok, ess = [True] * NL, [1.0] * NL
            rec.update(ess=ess, ok=ok)

        # 4. k(t): the usable level below t with the least measured second moment, on held-out trajectories
        cc.eval()
        ks: dict = {}
        kv: dict = {}
        for t in BINS:
            best = None
            for j in range(NL):
                if not ok[j] or t - LEVELS[j] < 0.03:
                    continue
                m = min(args.k_samples, n_held)
                x_k = points[j, :m].float()
                tv, kvec = torch.full((m,), t, device=device), torch.full((m,), LEVELS[j], device=device)
                with torch.no_grad():
                    x, tg = target(x_k, kvec, tv)
                    with amp():
                        out_v = cc(tv, x)
                    res = (out_v.float() - tg).square().mean((1, 2, 3))
                w2 = torch.exp(2 * (logw_all[j][:m] - (torch.logsumexp(logw_all[j][:m], 0) - math.log(m))))
                val = (w2 * res).mean().item()
                if best is None or val < best[0]:
                    best = (val, j)
            if best is not None:
                ks[t], kv[t] = best[1], best[0]
        rec["k_of_t"] = {str(t): LEVELS[j] for t, j in ks.items()}
        rec["moment_of_t"] = {str(t): v for t, v in kv.items()}
        if not ks:
            log(f"round {r}: no usable level (ESS {[round(e, 3) for e in ess]}): nothing to train on, stopping")
            break
        tlo_new = min(ks)
        log.detail(f"    k(t): {rec['k_of_t']}; weighted second moment {({t: round(v, 3) for t, v in kv.items()})}; trained from t = {tlo_new}")

        # 5. the denoiser
        t1 = time.time()
        usable = sorted(ks)
        nearest = torch.zeros(1001, dtype=torch.long, device=device)
        lam = torch.ones(1001, device=device)
        for g in range(1001):
            tt = min(usable, key=lambda q: abs(q - g / 1000))
            nearest[g] = ks[tt]
            lam[g] = min(1.0, args.vcap / kv[tt])
        denoiser.train()
        losses, last = [], time.time()
        lw_stack = torch.stack(logw_all)
        old = copy.deepcopy(cur)
        old_c = torch.compile(old) if args.compile else old
        for s in range(args.denoiser_steps):
            # t ~ logit-normal above tlo_new (and t - k of at least 0.03)
            t = torch.sigmoid(torch.randn(4 * B, device=device, generator=gen))
            t = t[(t >= tlo_new) & (t < 0.99)][:B]
            while len(t) < B:
                more = torch.sigmoid(torch.randn(4 * B, device=device, generator=gen))
                t = torch.cat([t, more[(more >= tlo_new) & (more < 0.99)]])[:B]
            g = (t * 1000).round().long()
            j = nearest[g]
            t = torch.maximum(t, KT[j] + 0.03)
            i = torch.randint(v_lo, args.n_samples, (B,), device=device, generator=gen)
            if args.source == "reals":
                x_k = real_batch(used_u8, B)
                x_k = noised(x_k, KT[j], torch.randn_like(x_k))
            else:
                x_k = points[j, i].float()
            x, tg = target(x_k, KT[j], t)
            w = torch.exp(lw_stack[j, i]) * lam[g]
            with amp():
                pred = tc(t, x)
            if args.residual > 0:
                with torch.no_grad():
                    with amp():
                        base = old_c(t, x).float()
                        if args.anchor > 0:
                            base = (1 - args.anchor) * base + args.anchor * c0(t, x).float()
                        b_ = torch.exp(dnet(t, x).float()).clamp(max=20.0) if args.weights == "disc" else torch.ones_like(w)
                    b_ = b_ / b_.mean() * torch.exp(lw_stack[j, i]).mean()
                wk = torch.exp(lw_stack[j, i])
                each = 0.5 * (wk if args.restore == "w" else 1.0) * (pred.float() - base).square().mean((1, 2, 3)) \
                    - args.residual * (wk - b_) * (pred.float() * (tg - base)).mean((1, 2, 3))
                loss = (lam[g] * each).mean()
            else:
                loss = (w * (pred.float() - tg).square().mean((1, 2, 3))).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            follow()
            losses.append(loss.detach())
            if time.time() - last > 60:
                log.detail(f"    denoiser step {s + 1} of {args.denoiser_steps}: loss {torch.stack(losses[-200:]).mean():.4f}")
                last = time.time()
        rec["denoiser_s"] = time.time() - t1
        rec["denoiser_loss"] = torch.stack(losses).mean().item()
        # 6. the yardstick: v (its EMA) against v0 on held-out reals, t by t
        tlo = tlo_new
        bins = held_bins(cur)
        delta = [b - b0 for b, b0 in zip(bins, base_bins)]
        trained = [d for t, d in zip(BINS, delta) if t >= tlo_new]
        rec.update(bins=bins, delta=delta, tlo=tlo_new, gain=sum(trained) / len(trained))
        hist.append(rec)
        state["round"] = r
        if rec["gain"] < state["best"]:
            state["best"], state["best_round"] = rec["gain"], r
            torch.save(dict(ema=cur.state_dict(), v0=low_path, tlo=tlo, round=r, gain=rec["gain"]), os.path.join(out, "best.pt"))
        if r % args.keep_every == 0:
            torch.save(dict(ema=cur.state_dict(), v0=low_path, tlo=tlo, round=r, disc_held=rec.get("disc_held")), os.path.join(out, f"gen_r{r:03d}.pt"))
        log(f"round {r} done at {hours():.2f} h ({(hours() - rec['hours']) * 60:.1f} min): FID of the generator it started "
            f"from {rec.get('fid', float('nan')):.2f}; held-out loss against v0 over trained t's {rec['gain']:+.5f} "
            f"(by t {dict((t, round(d, 4)) for t, d in zip(BINS, delta))}); trained from t = {tlo_new}; usable levels "
            f"{[LEVELS[j] for j in range(NL) if ok[j]]}; discriminator held-out {rec.get('disc_held', float('nan')):.4f}")
        save()
        plot(hist, base_bins, shown, LEVELS, os.path.join(out, "run.png"))
        del points
        if cuda:
            torch.cuda.empty_cache()
    log(f"done in {(time.time() - began) / 3600:.2f} h ({hours():.2f} h in all), {state['round']} rounds; best held-out gain "
        f"{state['best']:+.5f} at round {state['best_round']}; {out}")


def plot(hist, base_bins, shown, levels, path):
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    xs = [h["round"] for h in hist]
    if any("fid" in h for h in hist):
        ax[0, 0].plot(xs, [h.get("fid", float("nan")) for h in hist], "o-", color="#3a7bd5", markersize=3)
        ax[0, 0].axhline(hist[0].get("fid", float("nan")), color=MUTED, linestyle=":", linewidth=1)
    _style(ax[0, 0], "FID of the generator each round started from (dotted: v0)", "round", "FID")
    for i in range(0, len(BINS)):
        c = plt.get_cmap("viridis")(i / len(BINS))
        ax[0, 1].plot(xs, [h["delta"][i] for h in hist], color=c, linewidth=1, label=f"t={BINS[i]}")
    ax[0, 1].axhline(0, color=MUTED, linewidth=0.8)
    ax[0, 1].legend(frameon=False, labelcolor=INK, fontsize=7, ncol=2)
    _style(ax[0, 1], "held-out loss minus v0's (below 0: better)", "round", "mse difference")
    for j in range(0, len(levels), 2):
        if "ess" in hist[0]:
            ax[0, 2].plot(xs, [h["ess"][j] for h in hist], color=plt.get_cmap("plasma")(j / len(levels)), linewidth=1,
                          label=f"k={levels[j]:.2f}")
    ax[0, 2].legend(frameon=False, labelcolor=INK, fontsize=7, ncol=2)
    ax[0, 2].set_ylim(0, 1.05)
    _style(ax[0, 2], "ESS by level (below --min-ess: not used)", "round", "ESS")
    if "log_mean_w_held" in hist[0]:
        for j in range(0, len(levels), 2):
            ax[1, 0].plot(xs, [h["log_mean_w_held"][j] for h in hist], color=plt.get_cmap("plasma")(j / len(levels)), linewidth=1)
        ax[1, 0].axhline(0, color=MUTED, linewidth=0.8)
    _style(ax[1, 0], "log mean weight on held-out samples (0 is calibrated)", "round", "log mean w")
    for t in (0.5, 0.7, 0.9):
        ax[1, 1].plot(xs, [h["k_of_t"].get(str(t), float("nan")) for h in hist], "o-", markersize=3, label=f"t={t}")
    ax[1, 1].legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax[1, 1], "level k chosen for t", "round", "k")
    g = torchvision.utils.make_grid(shown, nrow=8, padding=1)
    ax[1, 2].imshow(g.permute(1, 2, 0).numpy())
    ax[1, 2].set_title("samples of the generator the last round started from", color=INK, fontsize=10)
    ax[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
