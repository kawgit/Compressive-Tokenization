"""Discriminator-reweighted flow matching as one continuous loop, on few images (the user, 11-29: short rounds, the
discriminator trained only at the current noise level, shared samples, a rolling buffer). Follows train_discflow.py,
whose rounds were 11 times slower a denoiser step than plain flow matching and 78% sampling; 50k images did not overfit
the denoiser (so the discriminator had nothing to add), hence --n images (default 10k) of the 50k training images.

Phase 1 (every mode): plain flow matching on real images, early-stopped on the EMA's flow-matching loss on held-out
images; the best EMA goes on. Phase 2 (not --mode fm), from that EMA, with a rolling buffer of --buffer samples:
  each pass: the sampler (an EMA of the denoiser, --sampler-ema) draws --refresh fresh samples (--sample-steps Heun
    steps) over the buffer's oldest, then the buffer is walked once in random order, in batches of --batch, so each
    sample is used exactly buffer / refresh (16) times by each network;
  each step, on a batch of the buffer's samples:
    discriminator: the samples (0) vs as many reals (1), noised to tau x U[1 - jitter, 1 + jitter]
      (x_tau = tau eps + (1 - tau) x);
    denoiser: flow matching on the same samples, each loss weighted by w = exp(D(tau, the sample noised afresh)),
      not normalised (the user, 11-29: its mean is 1 when D is calibrated, and normalising hid saturation);
  every --tau-every steps tau moves toward the target ESS: logit(tau) += gain * log(target / ESS), clipped, with
    ESS = 1 / mean over held-out reals of exp(D(tau, .)). (For the exact ratio that is the fakes' effective sample
    size 1 / E_fake[w^2]; a saturated discriminator reads ~0, where the fakes' own (sum w)^2 / sum w^2 reads ~1.)
The weights are real / buffer, so old samples are no bias as long as the discriminator trains on that same buffer.
Before phase 2 the discriminator alone trains --disc-warmup steps (tau moving), so the denoiser never trains on weights
of 1 from an untrained discriminator.

--mode fm: phase 1 only, all --n images. --mode shared: all --n images for both phases. --mode split: half for flow
matching, the other half as the discriminator's reals (the user's staged spec).

Held-out images (--held of the unused 40k training images) choose the early stop and tau; they train nothing. FID and the
closest-training-image distance judge (pretrained Inception, never in training), against the 10k CIFAR test images, at
--sample-steps. The phases' common yardstick is the EMA's held-out flow-matching loss: phase 2 works if it goes below
phase 1's minimum.

Kept (artifacts/<job>/): run.log (+ run.full.log: progress each minute), run.png, samples.png, fm_best.pt (phase 1's
EMA), loop_best.pt (phase 2's EMA at the least held-out loss), state.pt (resume with --resume; the buffer is redrawn),
history.json.

Run from the repo: python train_discloop.py --mode shared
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
from torch.optim.swa_utils import get_ema_multi_avg_fn  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _style  # noqa: E402
from train_discflow import TauDisc, UNet, noised  # noqa: E402


def frozen_copy(net):
    c = copy.deepcopy(net).eval()
    for p in c.parameters():
        p.requires_grad_(False)
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("fm", "shared", "split"), required=True)
    p.add_argument("--hours", type=float, default=40.0, help="wall-clock budget, evaluation included")
    p.add_argument("--n", type=int, default=10000, help="real images in all, of the 50k")
    p.add_argument("--held", type=int, default=5120, help="held-out images, from the 50k's others")
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--disc-lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000, help="denoiser steps of linear warm-up at phase 2's start")
    p.add_argument("--ema", type=float, default=0.9999, help="the evaluation EMA, and phase 1's result")
    p.add_argument("--sampler-ema", type=float, default=0.999, help="phase 2's sampler")
    p.add_argument("--sample-steps", type=int, default=32, help="Heun steps a sample (8 gave FID ~42 where 32 gave ~9)")
    p.add_argument("--fm-steps", type=int, default=200000, help="phase 1's cap")
    p.add_argument("--fm-patience", type=int, default=20, help="checks (of --check steps) without a better held-out loss")
    p.add_argument("--loop-steps", type=int, default=300000, help="phase 2's cap")
    p.add_argument("--loop-patience", type=int, default=40, help="the same, phase 2")
    p.add_argument("--check", type=int, default=1000, help="steps between held-out flow-matching losses")
    p.add_argument("--buffer", type=int, default=20480)
    p.add_argument("--refresh", type=int, default=1280, help="fresh samples a pass over the buffer")
    p.add_argument("--disc-warmup", type=int, default=2000)
    p.add_argument("--tau-init", type=float, default=0.95)
    p.add_argument("--tau-every", type=int, default=50)
    p.add_argument("--tau-gain", type=float, default=0.1)
    p.add_argument("--tau-clip", type=float, default=0.25, help="largest change of logit(tau) at once")
    p.add_argument("--jitter", type=float, default=0.05)
    p.add_argument("--target-ess", type=float, default=0.5)
    p.add_argument("--eval-minutes", type=float, default=30.0)
    p.add_argument("--fid-n", type=int, default=10000, help="samples for FID (0: no Inception, e.g. a CPU test)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", default=None, help="a state.pt to carry on from")
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    assert args.buffer % args.batch == 0 and args.buffer % args.refresh == 0 and args.held % args.refresh == 0
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_discloop.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    began = time.time()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8  # (V100s have no bf16: fp16 and loss scaling)
    B = args.batch

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    # data: --n of the 50k training images (split mode: halves), --held others held out, the test images for FID only
    all_u8 = torch.cat([load_images("cifar10", "train", args.data_root), load_images("cifar10", "val", args.data_root)])
    perm = torch.randperm(len(all_u8), generator=torch.Generator().manual_seed(0))
    assert args.n + args.held <= len(perm)
    used_u8 = all_u8[perm[:args.n]].to(device)
    held_u8 = all_u8[perm[args.n:args.n + args.held]]
    fm_src = used_u8[:args.n // 2] if args.mode == "split" else used_u8
    disc_src = used_u8[args.n // 2:] if args.mode == "split" else used_u8
    test_u8 = load_images("cifar10", "test", args.data_root)
    gen = torch.Generator(device).manual_seed(args.seed + 1)

    def to_float(u8):
        return u8.to(device).float() / 127.5 - 1

    def real_batch(src, n):
        x = to_float(src[torch.randint(0, len(src), (n,), device=device, generator=gen)])
        flip = torch.rand(n, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    held_real = to_float(held_u8)
    hg = torch.Generator(device).manual_seed(12345)  # (held-out noise: the same every time)
    held_eps = torch.randn(held_real.shape, device=device, generator=hg)
    held_t = torch.sigmoid(torch.randn(args.held, device=device, generator=hg))
    held_z = torch.randn(held_real.shape, device=device, generator=hg)

    # networks
    denoiser = UNet(args.ch).to(device)
    ema, sampler = frozen_copy(denoiser), frozen_copy(denoiser)
    infer_mod = frozen_copy(denoiser)  # (what samples are drawn from: loaded with the sampler's or the EMA's weights)
    disc = TauDisc(args.disc_channels).to(device)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=0.0)
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    dscaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    train_net = torch.compile(denoiser) if args.compile else denoiser
    infer = torch.compile(infer_mod) if args.compile else infer_mod
    dnet = torch.compile(disc) if args.compile else disc
    log(f"denoiser {sum(q.numel() for q in denoiser.parameters()) / 1e6:.1f}M parameters, discriminator "
        f"{sum(q.numel() for q in disc.parameters()) / 1e6:.1f}M; {'bf16' if bf16 else 'fp16' if cuda else 'fp32'}; "
        f"flow matching on {len(fm_src)} images, the discriminator's reals {len(disc_src)}"
        f"{' others' if args.mode == 'split' else ' (the same)' if args.mode == 'shared' else ' (unused)'}; "
        f"{args.held} held out; each sample used {args.buffer // args.refresh} times")

    hist: dict = dict(evals=[], checks=[], fm=[], loop=[], loop_hours=None)
    state: dict = dict(phase="fm", fm_step=0, loop_step=0, warm_step=0, hours=0.0, u=math.log(args.tau_init / (1 - args.tau_init)),
                       best=float("inf"), best_step=0)
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        for name, net in (("denoiser", denoiser), ("ema", ema), ("sampler", sampler), ("disc", disc), ("opt", opt),
                          ("dopt", dopt), ("scaler", scaler), ("dscaler", dscaler)):
            net.load_state_dict(saved[name])
        hist, state = saved["hist"], saved["state"]
        gen.manual_seed(args.seed + 1 + state["fm_step"] + state["loop_step"] + state["warm_step"])
        log(f"resumed from {args.resume}: phase {state['phase']}, flow-matching step {state['fm_step']}, loop step "
            f"{state['loop_step']}, {state['hours']:.2f} h done")
    hours0 = state["hours"]

    def hours():
        return hours0 + (time.time() - began) / 3600

    def save():
        state["hours"] = hours()
        tmp = os.path.join(out, "state.pt.tmp")
        torch.save(dict(denoiser=denoiser.state_dict(), ema=ema.state_dict(), sampler=sampler.state_dict(),
                        disc=disc.state_dict(), opt=opt.state_dict(), dopt=dopt.state_dict(),
                        scaler=scaler.state_dict(), dscaler=dscaler.state_dict(), hist=hist, state=state,
                        args=vars(args)), tmp)
        os.replace(tmp, os.path.join(out, "state.pt"))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(dict(hist=hist, state=state, args=vars(args)), f)

    def follow(avg, rate):
        with torch.no_grad():
            get_ema_multi_avg_fn(rate)(list(avg.parameters()), list(denoiser.parameters()), 0)

    @torch.no_grad()
    def sample(n, net):
        """n samples [n, 3, 32, 32] (float32) from net's weights by Heun's method from t = 1 to 0, in --refresh chunks."""
        infer_mod.load_state_dict(net.state_dict())
        outs, k, steps = [], args.refresh, args.sample_steps
        ts = torch.linspace(1, 0, steps + 1, device=device)
        for s in range(0, n, k):
            x = torch.randn(k, 3, 32, 32, device=device, generator=gen)
            for i in range(steps):
                h = ts[i] - ts[i + 1]
                with amp():
                    v1 = infer(ts[i].expand(k), x).float()
                xe = x + h * v1
                with amp():
                    v2 = infer(ts[i + 1].expand(k), xe).float()
                x = x + h * 0.5 * (v1 + v2)
            outs.append(x[:min(k, n - s)])
        return torch.cat(outs)

    def fm_step(x0, w):
        """One flow-matching step on x0 [B], weighted by w [B] as given (None: 1)."""
        denoiser.train()
        z = torch.randn_like(x0)
        t = torch.sigmoid(torch.randn(len(x0), device=device, generator=gen))
        with amp():
            pred = train_net(t, noised(x0, t, z))
        each = (pred.float() - (x0 - z)).square().mean((1, 2, 3))
        loss = each.mean() if w is None else (w * each).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        k = state["fm_step"]  # (phase 1's EMA ramps up, or it would carry its random start for 4 / (1 - ema) steps)
        follow(ema, min(args.ema, (1 + k) / (10 + k)) if state["phase"] == "fm" else args.ema)
        return loss.detach()

    @torch.no_grad()
    def held_fm_loss(net):
        tot = 0.0
        for s in range(0, args.held, 640):
            x0, z, t = held_real[s:s + 640], held_z[s:s + 640], held_t[s:s + 640]
            with amp():
                pred = net(t, noised(x0, t, z))
            tot += (pred.float() - (x0 - z)).square().mean((1, 2, 3)).sum().item()
        return tot / args.held

    @torch.no_grad()
    def logits(x, eps, tau):
        """The discriminator's (evaluation-mode) logits for x [m * refresh] noised by eps to tau."""
        disc.eval()
        tv = torch.full((args.refresh,), tau, device=device)
        ls = []
        for s in range(0, len(x), args.refresh):
            with amp():
                ls.append(dnet(tv, noised(x[s:s + args.refresh], tv, eps[s:s + args.refresh])).float())
        return torch.cat(ls)

    def log_mean_exp(lg):
        return torch.logsumexp(lg, 0).item() - math.log(len(lg))

    # evaluation (Inception: judging only)
    inception, ref_feats = None, None
    if args.fid_n:
        inception = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
        setattr(inception, "fc", torch.nn.Identity())
        inception = inception.to(device).eval()
    imean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    istd = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.no_grad()
    def features(images01):
        assert inception is not None
        outs = []
        for s in range(0, len(images01), 500):
            x = F.interpolate(images01[s:s + 500].to(device).float(), size=(299, 299), mode="bilinear",
                              align_corners=False)
            with amp():
                outs.append(inception((x - imean) / istd).float().double().cpu())
        return torch.cat(outs)

    def fid(a, b):
        s1, s2 = torch.cov(a.T), torch.cov(b.T)
        tr = torch.linalg.eigvals(s1 @ s2).sqrt().real.sum()
        return ((a.mean(0) - b.mean(0)).square().sum() + s1.trace() + s2.trace() - 2 * tr).item()

    used01 = used_u8.float().flatten(1) / 255

    @torch.no_grad()
    def nn_dist(x01):
        """Median RMS distance ([0, 1] scale) from images x01 to their closest of the --n real images (or mirrors)."""
        best = torch.full((len(x01),), float("inf"), device=device)
        for q in (x01.flatten(1), x01.flip(3).flatten(1)):
            for s in range(0, len(used01), 10000):
                best = torch.minimum(best, torch.cdist(q, used01[s:s + 10000]).min(1).values)
        return (best / math.sqrt(used01.shape[1])).median().item()

    if inception is not None:
        t0 = time.time()
        ref_feats = features(test_u8.float() / 255)
        log(f"evaluation reference: the {len(test_u8)} CIFAR test images through Inception; {time.time() - t0:.0f}s")
    test_nn = nn_dist(test_u8[:500].to(device).float() / 255)
    grid: dict = {}
    last_eval = time.time()

    def redraw():
        plot(hist, grid, test_nn, args.target_ess, os.path.join(out, "run.png"))

    def evaluate(tag, keep=True):
        nonlocal last_eval
        t0 = time.time()
        loop = state["phase"] == "loop"
        rec: dict = dict(hours=hours(), phase=state["phase"], step=state["fm_step"] + state["loop_step"], tag=tag)
        for name, net in (("ema", ema), ("sampler", sampler)) if loop else (("ema", ema),):
            x01 = (sample(max(args.fid_n, 500), net).clamp(-1, 1) + 1) / 2
            grid[name] = x01[:64].cpu()
            rec[f"nn_{name}"] = nn_dist(x01[:500])
            rec[f"held_{name}"] = held_fm_loss(net)
            if inception is not None and ref_feats is not None:
                rec[f"fid_{name}"] = fid(ref_feats, features(x01))
        rec["secs"] = time.time() - t0
        hist["evals"].append(rec)
        nan = float("nan")
        log(f"eval at {rec['hours']:.2f} h ({tag}): FID at {args.sample_steps} Heun steps EMA {rec.get('fid_ema', nan):.2f}"
            + (f", sampler {rec.get('fid_sampler', nan):.2f}" if loop else "")
            + f"; held-out flow-matching loss EMA {rec['held_ema']:.4f}"
            + (f", sampler {rec['held_sampler']:.4f}" if loop else "")
            + f"; closest-training-image distance EMA {rec['nn_ema']:.4f} (test images' {test_nn:.4f}); {rec['secs']:.0f}s")
        torchvision.utils.save_image(torch.cat([grid[k] for k in grid]), os.path.join(out, "samples.png"), nrow=16)
        redraw()
        if keep:
            save()
        last_eval = time.time()

    def held_check(phase, step, cap, best_path, patience):
        """The EMA's held-out flow-matching loss, kept if its phase's least; True when the phase should stop."""
        loss = held_fm_loss(ema)
        better = loss < state["best"]
        if better:
            state["best"], state["best_step"] = loss, step
            torch.save(dict(ema=ema.state_dict(), step=step, held=loss), best_path)
        bad = (step - state["best_step"]) // args.check
        hist["checks"].append(dict(hours=hours(), phase=phase, step=step, held=loss))
        log.detail(f"    {phase} step {step} of {cap}: held-out flow-matching loss (EMA) {loss:.5f}"
                   f"{' *' if better else f'   (best {state['best']:.5f} at {state['best_step']}, {bad} of {patience} checks ago)'}")
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(dict(hist=hist, state=state, args=vars(args)), f)
        redraw()  # (at every check, not only the evaluations: the loop's panels would stay empty for half an hour)
        return bad >= patience

    fm_path, loop_path = os.path.join(out, "fm_best.pt"), os.path.join(out, "loop_best.pt")

    # ---- phase 1: flow matching on the reals ----
    if state["phase"] == "fm":
        t_log, n_log, losses = time.time(), state["fm_step"], []
        while state["fm_step"] < args.fm_steps and hours() < args.hours:
            losses.append(fm_step(real_batch(fm_src, B), None))
            state["fm_step"] += 1
            k = state["fm_step"]
            if time.time() - t_log > 60:
                tl = torch.stack(losses).mean().item()
                hist["fm"].append(dict(hours=hours(), step=k, loss=tl))
                log.detail(f"    flow matching step {k} of {args.fm_steps} ({hours():.2f} h): training loss {tl:.4f}, "
                           f"{(time.time() - t_log) * 1000 / (k - n_log):.0f} ms a step")
                t_log, n_log, losses = time.time(), k, []
            if k % args.check == 0 and held_check("flow matching", k, args.fm_steps, fm_path, args.fm_patience):
                break
            if time.time() - last_eval > args.eval_minutes * 60:
                evaluate(f"flow matching step {k} of {args.fm_steps}")
                t_log, n_log, losses = time.time(), k, []
        evaluate(f"flow matching at its end, step {state['fm_step']}")
        torch.save(dict(ema=ema.state_dict(), step=state["fm_step"]), os.path.join(out, "fm_last.pt"))
        log(f"flow matching done at {hours():.2f} h, step {state['fm_step']} of {args.fm_steps}: best held-out loss "
            f"{state['best']:.5f} at step {state['best_step']}; from its EMA on")
        if os.path.exists(fm_path):
            best = torch.load(fm_path, map_location=device, weights_only=False)["ema"]
            for net in (denoiser, ema, sampler):
                net.load_state_dict(best)
        hist["fm_best"] = dict(step=state["best_step"], held=state["best"])
        evaluate(f"flow matching's best, step {state['best_step']}")
        hist["fm_best"]["fid"] = hist["evals"][-1].get("fid_ema")
        if args.mode != "fm":
            state.update(phase="loop", best=float("inf"), best_step=0)
            hist["loop_hours"] = hours()
            opt = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=0.0)  # (its moments were the raw weights')
        save()

    # ---- phase 2: the loop ----
    if state["phase"] == "loop":
        t0 = time.time()
        buf = sample(args.buffer, sampler)
        age = torch.arange(args.buffer, device=device)  # (the order samples came in: the smallest are evicted)
        log(f"buffer filled with {args.buffer} samples; {time.time() - t0:.0f}s")
        yb = torch.cat([torch.zeros(B), torch.ones(B)]).to(device)
        per_pass = args.buffer // B
        total = args.disc_warmup + args.loop_steps

        def tau_now():
            return 1 / (1 + math.exp(-state["u"]))

        def new_tally():
            return dict(dl=[], fl=[], wm=[], wx=[], ess=[], fresh=[], old=[], ss=0.0, n=0, t=time.time())

        tally: dict = new_tally()
        stop = False
        while not stop and state["warm_step"] + state["loop_step"] < total and hours() < args.hours:
            # a pass: fresh samples over the oldest (their logits before any training on them, beside the old ones'),
            # then every sample once
            t0 = time.time()
            fresh = sample(args.refresh, sampler)
            if cuda:
                torch.cuda.synchronize()
            tally["ss"] += time.time() - t0
            oldest = age.argsort()[:args.refresh]
            buf[oldest] = fresh
            age[oldest] = age.max() + 1
            rest = (age < age.max()).nonzero()[:, 0]
            some = rest[torch.randperm(len(rest), device=device, generator=gen)[:args.refresh]]
            for key, x in (("fresh", fresh), ("old", buf[some] if len(some) == args.refresh else fresh)):
                tally[key].append(logits(x, torch.randn_like(x), tau_now()))
            order = torch.randperm(args.buffer, device=device, generator=gen)
            for i in range(per_pass):
                warm = state["warm_step"] < args.disc_warmup
                tau = tau_now()
                x0 = buf[order[i * B:(i + 1) * B]]
                # discriminator
                with torch.no_grad():
                    x = torch.cat([x0, real_batch(disc_src, B)])
                    jit = 1 + args.jitter * (2 * torch.rand(2 * B, device=device, generator=gen) - 1)
                    tv = (tau * jit).clamp(max=1.0)
                    x = noised(x, tv, torch.randn_like(x))
                disc.train()
                with amp():
                    lg = dnet(tv, x).float()
                dl = F.binary_cross_entropy_with_logits(lg, yb)
                dopt.zero_grad(set_to_none=True)
                dscaler.scale(dl).backward()
                dscaler.step(dopt)
                dscaler.update()
                tally["dl"].append(dl.detach())
                # denoiser
                if warm:
                    state["warm_step"] += 1
                else:
                    with torch.no_grad():
                        disc.eval()
                        tv = torch.full((B,), tau, device=device)
                        with amp():
                            lw = dnet(tv, noised(x0, tv, torch.randn_like(x0))).float()
                        w = lw.exp()
                    for g in opt.param_groups:
                        g["lr"] = args.lr * min(1.0, (state["loop_step"] + 1) / max(1, args.warmup))
                    tally["fl"].append(fm_step(x0, w))
                    follow(sampler, args.sampler_ema)
                    tally["wm"].append(w.mean())
                    tally["wx"].append(w.max())
                    state["loop_step"] += 1
                tally["n"] += 1
                done = state["warm_step"] + state["loop_step"]
                # tau toward the target ESS
                if done % args.tau_every == 0:
                    lme = log_mean_exp(logits(held_real, held_eps, tau))
                    tally["ess"].append(math.exp(-max(lme, -50.0)))
                    move = args.tau_gain * (math.log(args.target_ess) + lme)
                    state["u"] = min(max(state["u"] + min(max(move, -args.tau_clip), args.tau_clip), -4.0), 6.0)
                if time.time() - tally["t"] > 60 or done >= total:
                    record(hist, log, state, args, tally, tau_now(), hours(), held_stats=dict(
                        held=logits(held_real[:args.refresh], held_eps[:args.refresh], tau_now()),
                        train=logits(to_float(disc_src[torch.randint(0, len(disc_src), (args.refresh,), device=device)]),
                                     torch.randn_like(held_real[:args.refresh]), tau_now())))
                    tally = new_tally()
                if not warm and state["loop_step"] % args.check == 0:
                    stop = held_check("loop", state["loop_step"], args.loop_steps, loop_path, args.loop_patience)
                if time.time() - last_eval > args.eval_minutes * 60:
                    evaluate(f"loop step {state['loop_step']} of {args.loop_steps}")
                    tally = new_tally()
                if stop or done >= total or hours() >= args.hours:
                    break
        log(f"loop done at {hours():.2f} h, step {state['loop_step']} of {args.loop_steps}: best held-out loss "
            f"{state['best']:.5f} at step {state['best_step']} (flow matching's best "
            f"{hist['fm_best']['held']:.5f})")
        evaluate(f"loop at its end, step {state['loop_step']}")
        if os.path.exists(loop_path):
            ema.load_state_dict(torch.load(loop_path, map_location=device, weights_only=False)["ema"])
            sampler.load_state_dict(ema.state_dict())
            evaluate(f"loop's best, step {state['best_step']}", keep=False)  # (state.pt keeps the loop's end)
            with open(os.path.join(out, "history.json"), "w") as f:
                json.dump(dict(hist=hist, state=state, args=vars(args)), f)
    log(f"done in {(time.time() - began) / 3600:.2f} h ({hours():.2f} h in all); {out}")


def record(hist, log, state, args, tally, tau, hours, held_stats):
    """One progress line of the loop, and its point in the history."""
    def mean(xs):
        return torch.stack(xs).mean().item() if xs else float("nan")

    def seen(key):
        return torch.cat(tally[key]) if tally[key] else held_stats["held"] * float("nan")

    n = max(1, tally["n"])
    secs = time.time() - tally["t"]
    fresh, old = seen("fresh"), seen("old")
    rec = dict(hours=hours, step=state["loop_step"], warm=state["warm_step"], tau=tau,
               ess=tally["ess"][-1] if tally["ess"] else float("nan"), disc_loss=mean(tally["dl"]), fm_loss=mean(tally["fl"]),
               w_mean=mean(tally["wm"]), w_max=mean(tally["wx"]), w_peak=max((x.item() for x in tally["wx"]), default=float("nan")),
               w_fresh=fresh.exp().mean().item(), w_old=old.exp().mean().item(),
               l_fresh=fresh.mean().item(), l_old=old.mean().item(),
               l_held=held_stats["held"].mean().item(), l_train=held_stats["train"].mean().item(),
               acc=50 * ((held_stats["held"] > 0).float().mean() + (fresh < 0).float().mean()).item(),
               ms=secs * 1000 / n, sampling=tally["ss"] / max(secs, 1e-9))
    hist["loop"].append(rec)
    log.detail(f"    discriminator step {state['warm_step'] + state['loop_step']} of {args.disc_warmup + args.loop_steps}, "
               f"denoiser step {state['loop_step']} of {args.loop_steps} ({hours:.2f} h): tau {tau:.4f}, ESS {rec['ess']:.3g} "
               f"(target {args.target_ess}); discriminator loss {rec['disc_loss']:.4f}, accuracy on held-out reals and "
               f"unseen samples {rec['acc']:.1f}%; mean logit held-out reals {rec['l_held']:.2f}, training reals "
               f"{rec['l_train']:.2f}, unseen samples {rec['l_fresh']:.2f}, old {rec['l_old']:.2f}; mean weight batches "
               f"{rec['w_mean']:.3f}, unseen {rec['w_fresh']:.3f}, old {rec['w_old']:.3f}, batch max {rec['w_max']:.2f} "
               f"(peak {rec['w_peak']:.1f}); denoiser loss {rec['fm_loss']:.4f}; {rec['ms']:.0f} ms a step, sampling "
               f"{rec['sampling'] * 100:.0f}%")


def plot(hist, grid, test_nn, target_ess, path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ev, lp = hist["evals"], hist["loop"]
    blue, orange, third = COMPONENT_COLORS["train"], COMPONENT_COLORS["val"], COMPONENT_COLORS["test"]
    ax = axes[0, 0]
    # a phase's line joins only evaluations of its training as it went; the kept (early-stopped) weights' are stars
    for phase, name, color, lab in (("fm", "ema", third, "flow matching, EMA"), ("loop", "ema", orange, "loop, EMA"),
                                    ("loop", "sampler", blue, "loop, sampler")):
        pts = [(e["hours"], e[f"fid_{name}"]) for e in ev if f"fid_{name}" in e and e["phase"] == phase
               and "'s best" not in e["tag"]]
        if pts:
            ax.plot(*zip(*pts), "o-", color=color, markersize=3, label=lab)
    for phase, color, lab in (("fm", third, "flow matching's kept weights"), ("loop", orange, "loop's kept weights")):
        pts = [(e["hours"], e["fid_ema"]) for e in ev if "fid_ema" in e and e["phase"] == phase and "'s best" in e["tag"]]
        if pts:
            ax.plot(*zip(*pts), "*", color=color, markersize=10, label=lab)
    if hist.get("loop_hours"):
        ax.axvline(hist["loop_hours"], color=MUTED, linestyle="--", linewidth=0.8, label="the loop starts")
    if hist.get("fm_best", {}).get("fid"):
        ax.axhline(hist["fm_best"]["fid"], color=MUTED, linewidth=0.8, linestyle=":", label="where the loop starts")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "FID against the CIFAR test images", "hours", "FID")
    ax = axes[0, 1]
    for phase, color in (("flow matching", blue), ("loop", orange)):
        pts = [(c["hours"], c["held"]) for c in hist["checks"] if c["phase"] == phase]
        if pts:
            ax.plot(*zip(*pts), color=color, linewidth=1, label=f"held-out (EMA), {phase}")
    if hist["fm"]:
        ax.plot([f["hours"] for f in hist["fm"]], [f["loss"] for f in hist["fm"]], color=third, linewidth=1,
                label="training, flow matching")
    if hist.get("fm_best"):
        ax.axhline(hist["fm_best"]["held"], color=MUTED, linewidth=0.8)
    if hist["checks"]:
        low = min(c["held"] for c in hist["checks"])
        ax.set_ylim(low - 0.015, low + 0.03)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "flow-matching loss (line: flow matching's best)", "hours", "mse")
    xs = [r["hours"] for r in lp]
    ax = axes[0, 2]
    if lp:
        ax.plot(xs, [r["tau"] for r in lp], color=blue, linewidth=1, label="tau")
        ax.plot(xs, [r["ess"] for r in lp], color=orange, linewidth=1, label="ESS (held-out reals)")
        ax.axhline(target_ess, color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_ylim(0, 1.2)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "noise level and effective sample size", "hours", "")
    ax = axes[1, 0]
    if lp:
        for key, color, lab in (("l_train", blue, "training reals"), ("l_held", third, "held-out reals"),
                                ("l_fresh", orange, "unseen samples"), ("l_old", INK, "old samples")):
            ax.plot(xs, [r[key] for r in lp], color=color, linewidth=1, label=lab)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "discriminator's mean logit at tau (gaps: memorising)", "hours", "logit")
    ax = axes[1, 1]
    if lp:
        for key, color, lab in (("w_mean", blue, "training batches"), ("w_fresh", orange, "unseen samples"),
                                ("w_old", INK, "old samples"), ("w_max", third, "batch max (mean)")):
            ax.plot(xs, [r[key] for r in lp], color=color, linewidth=1, label=lab)
        ax.axhline(1, color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_yscale("log")
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "mean weight exp(D): 1 is calibrated, ~0 saturated", "hours", "w")
    ax = axes[1, 2]
    if "ema" in grid:
        rows = [grid["ema"][:32]] + ([grid["sampler"][:32]] if "sampler" in grid else [])
        g = torchvision.utils.make_grid(torch.cat(rows), nrow=8, padding=1)
        ax.imshow(g.permute(1, 2, 0).numpy())
        ax.set_title(f"latest samples: EMA{' (top 4 rows), sampler' if len(rows) > 1 else ''}\nclosest-training distance "
                     f"EMA {ev[-1]['nn_ema']:.3f} (test {test_nn:.3f})", color=INK, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
