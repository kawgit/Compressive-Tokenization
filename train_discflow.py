"""Discriminator-reweighted flow matching on CIFAR-10 pixels (the user's spec, 11-29), with its two baselines.

--mode rounds (the user's loop): a denoiser (a v-predicting U-Net, random init) and a noise-level-conditioned
discriminator (random init), then, each round:
  sampler = a frozen copy of the denoiser;
  the discriminator learns real (1) vs sampled (0) images, both noised to a tau drawn per image
    (tau ~ U[0, 1], the user 11-29: log(tau / (1 - tau)) ~ U[log 0.01, log 10] left the discriminator 90% right at
    its noisiest; x_tau = tau eps + (1 - tau) x), each batch --batch fresh samples
    (an ODE solve of the sampler) against --real-mult times as many reals weighted 1 / --real-mult, until its
    held-out loss (5k CIFAR test reals vs 5k held-out samples, noise fixed) stagnates; it carries over to the next
    round from its best state;
  tau_star: the least noise at which the discriminator's weights w = exp(logit) on --ess-size fresh samples keep an
    effective sample size (sum w)^2 / sum w^2 / n of at least --target-ess (bisection on tau in [0, 1],
    one eps for every tau tried);
  the denoiser trains --fm-images fresh samples (never seen by the discriminator) by flow matching, each sample's
    loss weighted by w = exp(D(tau_star, tau_star eps + (1 - tau_star) x0)), normalised to mean 1 per batch.
  The fixed point is the data (w = 1 there); each round tilts the sampler by the discriminator's density ratio at
  noise tau_star, so the ESS target sets the step size.
--mode fm: the baseline, plain flow matching on the real images.
--mode staged: the second baseline: plain flow matching on the first half of the images for --stage1-frac of the
  time budget, then rounds (as above) with the other half's images as the reals, from stage one's final denoiser.

Flow matching (all modes): x_t = t z + (1 - t) x0, the denoiser predicts v = x0 - z at t ~ logit-normal(0, 1); the
ODE runs from t = 1 (noise) to 0 by Heun's method in --sample-steps steps. Reals are the 50k training images (the
fixed 45k train + 5k val splits; halves in staged mode), mirrored at random. An EMA of the denoiser (--ema) is kept
for evaluation only: the rounds' sampler is the denoiser itself (the spec).

Evaluation (pretrained Inception, judging only, never training: the user, 11-20): every --eval-minutes, FID of
--fid-n samples (raw denoiser and EMA) against the 10k CIFAR test images, and the median RMS distance from 500
samples to their closest training image (against the test images' own distance, to flag copying).

Kept (artifacts/<job>/): run.log (+ run.full.log: progress each minute, GPU use), run.png (FID against hours, the
rounds' tau_star, discriminator held-out accuracy and time split, losses, samples), samples.png, state.pt (resume
with --resume; also the downstream denoiser, EMA and discriminator), history.json.

Run from the repo: python train_discflow.py --mode rounds --hours 40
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device, load_images  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _style  # noqa: E402
from train_seqgan import FiLMResBlock  # noqa: E402

TAU_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)  # held-out accuracy is logged by these ranges of tau
ESS_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # the ESS is logged at these tau each round


def sinusoid(x, dim):
    """x [B] -> [B, dim] sines and cosines at frequencies 1 down to 1e-4."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    a = x.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


def zero_init(m):
    """A layer's weight and bias set to zero (it starts as the identity's residual, or says 0)."""
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


class ResBlock(nn.Module):
    """GN, SiLU, conv; a scale and shift from t's embedding; GN, SiLU, dropout, conv (zero at first); plus a skip."""

    def __init__(self, cin, cout, e, dropout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(e, 2 * cout)
        self.n2, self.drop, self.c2 = nn.GroupNorm(32, cout), nn.Dropout(dropout), nn.Conv2d(cout, cout, 3, padding=1)
        zero_init(self.c2)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(e)[:, :, None, None].chunk(2, 1)
        return self.skip(x) + self.c2(self.drop(F.silu(self.n2(h) * (1 + s) + b)))


class Attn(nn.Module):
    """Self-attention over positions, residual, output projection zero at first."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.h = heads
        self.n, self.qkv, self.o = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        zero_init(self.o)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).view(B, 3, self.h, C // self.h, H * W).transpose(-1, -2).unbind(1)
        a = F.scaled_dot_product_attention(q, k, v)  # [B, heads, HW, C / heads]
        return x + self.o(a.transpose(-1, -2).reshape(B, C, H, W))


class Level(nn.Module):
    """A residual block, then attention if asked: one step of the U-Net's way down or up."""

    def __init__(self, cin, cout, e, dropout, attn):
        super().__init__()
        self.res = ResBlock(cin, cout, e, dropout)
        self.attn = Attn(cout) if attn else nn.Identity()

    def forward(self, x, e):
        return self.attn(self.res(x, e))


class Resample(nn.Module):
    """Halve (a strided convolution) or double (nearest, then a convolution) the resolution."""

    def __init__(self, c, down):
        super().__init__()
        self.down = down
        self.conv = nn.Conv2d(c, c, 3, stride=2 if down else 1, padding=1)

    def forward(self, x, e):
        return self.conv(x if self.down else F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    """v(t, x_t) for 32 x 32 images: DDPM's CIFAR U-Net shape at widths ch, 2ch, 2ch (resolutions 32, 16, 8), nres
    residual blocks a level, attention at 16 x 16 and in the middle; output zero at first (an untrained sampler
    returns its noise)."""

    def __init__(self, ch=96, mults=(1, 2, 2), nres=2, attn_res=(16,), dropout=0.1):
        super().__init__()
        e = 4 * ch
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, e), nn.SiLU(), nn.Linear(e, e))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, c, res = [ch], ch, 32
        for i, m in enumerate(mults):
            for _ in range(nres):
                self.down.append(Level(c, ch * m, e, dropout, res in attn_res))
                c = ch * m
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(Resample(c, True))
                chans.append(c)
                res //= 2
        self.mid1, self.mida, self.mid2 = ResBlock(c, c, e, dropout), Attn(c), ResBlock(c, c, e, dropout)
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(nres + 1):
                self.up.append(Level(c + chans.pop(), ch * m, e, dropout, res in attn_res))
                c = ch * m
            if i > 0:
                self.up.append(Resample(c, False))
                res *= 2
        self.out_norm, self.out_conv = nn.GroupNorm(32, c), nn.Conv2d(c, 3, 3, padding=1)
        zero_init(self.out_conv)

    def forward(self, t, x):
        e = self.temb(sinusoid(t * 1000, self.ch))
        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            h = blk(h, e)
            hs.append(h)
        h = self.mid2(self.mida(self.mid1(h, e)), e)
        for blk in self.up:
            h = blk(torch.cat([h, hs.pop()], 1), e) if isinstance(blk, Level) else blk(h, e)
        return self.out_conv(F.silu(self.out_norm(h)))


class TauDisc(nn.Module):
    """Real-or-sampled logit [B] for images noised to tau [B]: train_seqgan.py's DepthResDisc (a stem convolution,
    residual blocks with GroupNorm and FiLM at widths c, 2c, 4c with two halvings, a pooled linear head, zero at
    first), conditioned on tau (in [0, 1]) through an MLP instead of a depth's embedding."""

    def __init__(self, channels=64, dropout=0.1):
        super().__init__()
        c = channels
        self.emb = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(3, c, 3, padding=1)
        self.b1, self.b2, self.b3 = FiLMResBlock(c), FiLMResBlock(2 * c), FiLMResBlock(4 * c)
        self.d1 = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1)
        self.d2 = nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1)
        self.norm, self.drop, self.head = nn.GroupNorm(8, 4 * c), nn.Dropout(dropout), nn.Linear(4 * c, 1)
        zero_init(self.head)

    def forward(self, tau, x):
        e = self.emb(sinusoid(tau * 1000, 64))
        h = self.b1(self.stem(x), e)
        h = self.b2(self.d1(h), e)
        h = self.b3(self.d2(h), e)
        return self.head(self.drop(F.silu(self.norm(h)).mean((2, 3))))[:, 0]


def noised(x, tau, eps):
    return tau[:, None, None, None] * eps + (1 - tau)[:, None, None, None] * x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("rounds", "fm", "staged"), required=True)
    p.add_argument("--hours", type=float, default=40.0, help="wall-clock budget, evaluation included")
    p.add_argument("--stage1-frac", type=float, default=0.5, help="staged: the budget's share for plain flow matching")
    p.add_argument("--ch", type=int, default=96, help="the U-Net's base width")
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--batch", type=int, default=128, help="samples a discriminator batch, images a denoiser batch")
    p.add_argument("--real-mult", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--disc-lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--sample-steps", type=int, default=8, help="Heun steps a sample (2 network calls each): the "
                   "rounds' sampler and the main FID (the user, 11-29: 16 halved for cost; the rounds train against the "
                   "discretised sampler, so they can correct its error)")
    p.add_argument("--ref-steps", type=int, default=32, help="Heun steps for the reference FID at each evaluation "
                   "(0: none): how much of the gap to a fine solve the few-step sampler has closed")
    p.add_argument("--sample-chunk", type=int, default=1024, help="samples drawn at once")
    p.add_argument("--disc-check", type=int, default=100, help="discriminator batches between held-out checks")
    p.add_argument("--disc-patience", type=int, default=4, help="checks without a better held-out loss")
    p.add_argument("--disc-max-batches", type=int, default=700, help="discriminator batches a round at most, early "
                   "stopping kept (the user, 11-29: ~10 min rounds on a V100, split about evenly; 956's first round "
                   "was still improving after 3,800 batches)")
    p.add_argument("--held", type=int, default=5000, help="held-out reals (CIFAR test) and samples a round")
    p.add_argument("--ess-size", type=int, default=20000)
    p.add_argument("--target-ess", type=float, default=0.5)
    p.add_argument("--fm-images", type=int, default=76800, help="rounds: fresh samples the denoiser trains on a round "
                   "(600 steps: ~5 min on a V100 at 8 Heun steps)")
    p.add_argument("--eval-minutes", type=float, default=60.0)
    p.add_argument("--fid-n", type=int, default=10000, help="samples for FID (0: no Inception, e.g. a CPU test)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", default=None, help="a state.pt to carry on from")
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_discflow.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    began = time.time()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8  # (V100s have no bf16: fp16 and loss scaling)

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    # data: the 50k training images (train + val splits) as uint8 on the device; the first 5k test images held out
    train_u8 = torch.cat([load_images("cifar10", "train", args.data_root), load_images("cifar10", "val", args.data_root)])
    half = torch.randperm(len(train_u8), generator=torch.Generator().manual_seed(0))
    halves = (train_u8[half[:len(half) // 2]], train_u8[half[len(half) // 2:]])
    test_u8 = load_images("cifar10", "test", args.data_root)
    gen = torch.Generator(device).manual_seed(args.seed + 1)

    def to_float(u8):
        return u8.to(device).float() / 127.5 - 1

    def reals_of(stage):
        """The real images a phase trains on (uint8, on the device): all 50k, or staged mode's halves."""
        if args.mode != "staged":
            return train_u8.to(device)
        return halves[0 if stage == 1 else 1].to(device)

    def real_batch(src, n):
        x = to_float(src[torch.randint(0, len(src), (n,), device=device, generator=gen)])
        flip = torch.rand(n, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    held_real = to_float(test_u8[:args.held])
    hg = torch.Generator(device).manual_seed(12345)  # (held-out noise: the same every round)
    held_tau = (torch.arange(args.held, device=device) + 0.5) / args.held
    held_eps_r = torch.randn(args.held, 3, 32, 32, device=device, generator=hg)
    held_eps_f = torch.randn(args.held, 3, 32, 32, device=device, generator=hg)
    held_t = torch.sigmoid(torch.randn(args.held, device=device, generator=hg))
    held_z = torch.randn(args.held, 3, 32, 32, device=device, generator=hg)

    # networks
    denoiser = UNet(args.ch).to(device)
    ema = copy.deepcopy(denoiser).eval()
    for q_ in ema.parameters():
        q_.requires_grad_(False)
    infer_mod = copy.deepcopy(denoiser).eval()  # (the frozen sampler of a round, and the net evaluation samples from)
    for q_ in infer_mod.parameters():
        q_.requires_grad_(False)
    disc = TauDisc(args.disc_channels).to(device)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=0.0)
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    dscaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    train_step = torch.compile(denoiser) if args.compile else denoiser
    infer = torch.compile(infer_mod) if args.compile else infer_mod
    dnet = torch.compile(disc) if args.compile else disc
    log(f"denoiser {sum(q_.numel() for q_ in denoiser.parameters()) / 1e6:.1f}M parameters, discriminator "
        f"{sum(q_.numel() for q_ in disc.parameters()) / 1e6:.1f}M; {'bf16' if bf16 else 'fp16' if cuda else 'fp32'}; "
        f"reals: {len(train_u8) if args.mode != 'staged' else len(halves[0])} images"
        + (f" a stage (stage 1 the first half, stage 2 the other)" if args.mode == "staged" else ""))

    hist: dict = dict(rounds=[], evals=[], fm=[], stage2_hours=None)
    state: dict = dict(phase="rounds" if args.mode == "rounds" else "fm", round=0, step=0, hours=0.0)
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        denoiser.load_state_dict(saved["denoiser"])
        ema.load_state_dict(saved["ema"])
        disc.load_state_dict(saved["disc"])
        opt.load_state_dict(saved["opt"])
        dopt.load_state_dict(saved["dopt"])
        scaler.load_state_dict(saved["scaler"])
        dscaler.load_state_dict(saved["dscaler"])
        hist, state = saved["hist"], saved["state"]
        gen.manual_seed(args.seed + 1 + 1000 * (state["round"] + state["step"] // 1000 + 1))
        log(f"resumed from {args.resume}: phase {state['phase']}, round {state['round']}, step {state['step']}, "
            f"{state['hours']:.2f} h done")
    hours0 = state["hours"]

    def hours():
        return hours0 + (time.time() - began) / 3600

    def save():
        state["hours"] = hours()
        torch.save(dict(denoiser=denoiser.state_dict(), ema=ema.state_dict(), disc=disc.state_dict(),
                        opt=opt.state_dict(), dopt=dopt.state_dict(), scaler=scaler.state_dict(),
                        dscaler=dscaler.state_dict(), hist=hist, state=state, args=vars(args)),
                   os.path.join(out, "state.pt.tmp"))
        os.replace(os.path.join(out, "state.pt.tmp"), os.path.join(out, "state.pt"))
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(dict(hist=hist, state=state, args=vars(args)), f)

    @torch.no_grad()
    def sample(n, steps=None):
        """n samples [n, 3, 32, 32] (float32) from infer by Heun's method from t = 1 to 0 in steps (default
        --sample-steps) steps, in fixed-size chunks."""
        steps = steps or args.sample_steps
        outs = []
        ts = torch.linspace(1, 0, steps + 1, device=device)
        k = args.sample_chunk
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

    class Stream:
        """Fresh samples from infer, handed out once each."""

        def __init__(self):
            self.buf = torch.empty(0, 3, 32, 32, device=device)
            self.drawn = 0
            self.secs = 0.0

        def take(self, n):
            if len(self.buf) < n:
                t0 = time.time()
                self.buf = torch.cat([self.buf, sample(args.sample_chunk)])
                self.drawn += args.sample_chunk
                self.secs += time.time() - t0
            x, self.buf = self.buf[:n], self.buf[n:]
            return x

    def fm_step(x0, w):
        """One flow-matching step on x0 [B] with per-sample weights w [B] (mean 1); the EMA follows."""
        denoiser.train()
        B = len(x0)
        z = torch.randn_like(x0)
        t = torch.sigmoid(torch.randn(B, device=device, generator=gen))
        xt = t[:, None, None, None] * z + (1 - t)[:, None, None, None] * x0
        with amp():
            pred = train_step(t, xt)
        loss = (w * (pred.float() - (x0 - z)).square().mean((1, 2, 3))).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            for pe, pd in zip(ema.parameters(), denoiser.parameters()):
                pe.lerp_(pd, 1 - args.ema)
        return loss.detach()

    @torch.no_grad()
    def held_fm_loss(net):
        net.eval()
        tot = 0.0
        for s in range(0, args.held, 500):
            x0, z, t = held_real[s:s + 500], held_z[s:s + 500], held_t[s:s + 500]
            xt = t[:, None, None, None] * z + (1 - t)[:, None, None, None] * x0
            with amp():
                tot += (net(t, xt).float() - (x0 - z)).square().mean((1, 2, 3)).sum().item()
        return tot / args.held

    # evaluation (Inception: judging only)
    inception = None
    ref_feats = None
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

    train01 = train_u8.to(device).float().flatten(1) / 255

    @torch.no_grad()
    def nn_dist(x01):
        """Median RMS distance [0, 1] scale from images x01 [n, 3, 32, 32] to their closest training image."""
        q = x01.flatten(1)
        best = torch.full((len(q),), float("inf"), device=device)
        for s in range(0, len(train01), 10000):
            best = torch.minimum(best, torch.cdist(q, train01[s:s + 10000]).min(1).values)
        return (best / math.sqrt(q.shape[1])).median().item()

    if inception is not None:
        t0 = time.time()
        ref_feats = features(test_u8.float() / 255)
        log(f"evaluation reference: the {len(test_u8)} CIFAR test images through Inception; {time.time() - t0:.0f}s")
    test_nn = nn_dist(test_u8[:500].to(device).float() / 255)
    grid: dict = {}

    def evaluate(tag):
        t0 = time.time()
        rec: dict = dict(hours=hours(), round=state["round"], step=state["step"], phase=state["phase"], tag=tag)
        for name, net in (("raw", denoiser), ("ema", ema)):
            infer_mod.load_state_dict(net.state_dict())
            n = max(args.fid_n, 500)
            x01 = (sample(n).clamp(-1, 1) + 1) / 2
            grid[name] = x01[:64].cpu()
            rec[f"nn_{name}"] = nn_dist(x01[:500])
            if inception is not None and ref_feats is not None:
                rec[f"fid_{name}"] = fid(ref_feats, features(x01))
                if args.ref_steps:
                    rec[f"fid_{name}_ref"] = fid(ref_feats, features((sample(n, args.ref_steps).clamp(-1, 1) + 1) / 2))
        rec["held_fm_ema"] = held_fm_loss(ema)
        rec["secs"] = time.time() - t0
        hist["evals"].append(rec)
        log(f"eval at {rec['hours']:.2f} h ({tag}): FID ({args.sample_steps} Heun steps) raw "
            f"{rec.get('fid_raw', float('nan')):.2f}, EMA {rec.get('fid_ema', float('nan')):.2f}; at {args.ref_steps} "
            f"steps raw {rec.get('fid_raw_ref', float('nan')):.2f}, EMA {rec.get('fid_ema_ref', float('nan')):.2f}; closest-training-image distance raw {rec['nn_raw']:.4f}, EMA "
            f"{rec['nn_ema']:.4f} (test images' {test_nn:.4f}); held-out flow-matching loss (EMA) "
            f"{rec['held_fm_ema']:.4f}; {rec['secs']:.0f}s")
        torchvision.utils.save_image(torch.cat([grid["raw"], grid["ema"]]), os.path.join(out, "samples.png"), nrow=16)
        plot(hist, grid, test_nn, os.path.join(out, "run.png"))

    # ---- phases ----
    last_eval = time.time() if hist["evals"] else 0.0
    budget = args.hours
    stage1_end = args.hours * args.stage1_frac

    def fm_phase(end_hours):
        """Plain flow matching on the phase's reals until end_hours of the budget."""
        nonlocal last_eval
        src = reals_of(1)
        t_log, losses = time.time(), []
        while hours() < end_hours:
            losses.append(fm_step(real_batch(src, args.batch), torch.ones(args.batch, device=device)))
            state["step"] += 1
            if time.time() - t_log > 60:
                tl = torch.stack(losses).mean().item()
                hist["fm"].append(dict(hours=hours(), step=state["step"], loss=tl))
                log.detail(f"    flow matching step {state['step']} ({hours():.2f} of {end_hours:.1f} h): training loss "
                           f"{tl:.4f}")
                t_log, losses = time.time(), []
            if time.time() - last_eval > args.eval_minutes * 60:
                evaluate(f"flow matching step {state['step']}")
                save()
                last_eval = time.time()
        evaluate(f"flow matching done, step {state['step']}")
        save()
        last_eval = time.time()

    def round_once():
        """One of the user's rounds; False when the budget ran out before it could finish."""
        nonlocal last_eval
        r = state["round"] + 1
        t_round = time.time()
        src = reals_of(2)
        infer_mod.load_state_dict(denoiser.state_dict())  # sampler = a frozen copy of the denoiser
        secs = dict(held_sampling=0.0, disc_sampling=0.0, disc_train=0.0, ess=0.0, fm_sampling=0.0, fm_train=0.0)
        t0 = time.time()
        held_fake = sample(args.held)
        secs["held_sampling"] = time.time() - t0

        @torch.no_grad()
        def held_eval():
            disc.eval()
            lr_, lf_ = [], []
            for s in range(0, args.held, 1000):
                sl = slice(s, s + 1000)
                with amp():
                    lr_.append(dnet(held_tau[sl], noised(held_real[sl], held_tau[sl], held_eps_r[sl])).float())
                    lf_.append(dnet(held_tau[sl], noised(held_fake[sl], held_tau[sl], held_eps_f[sl])).float())
            lr, lf = torch.cat(lr_), torch.cat(lf_)
            loss = 0.5 * (F.softplus(-lr).mean() + F.softplus(lf).mean()).item()
            right = torch.cat([(lr > 0).float() + 0.5 * (lr == 0).float(), (lf < 0).float() + 0.5 * (lf == 0).float()])
            u = held_tau.repeat(2)
            bins = [right[(u >= a) & (u < b)].mean().item() for a, b in zip(TAU_BINS[:-1], TAU_BINS[1:])]
            return loss, right.mean().item(), bins

        # update the discriminator
        stream = Stream()
        best = (*held_eval(), 0, copy.deepcopy(disc.state_dict()))
        log.detail(f"    round {r}: discriminator before training: held-out loss {best[0]:.4f}, accuracy "
                   f"{best[1] * 100:.1f}%")
        y = torch.cat([torch.zeros(args.batch), torch.ones(args.batch * args.real_mult)]).to(device)
        wts = torch.cat([torch.ones(args.batch), torch.full((args.batch * args.real_mult,), 1 / args.real_mult)]).to(device)
        batches, t_log, dl = 0, time.time(), []
        check = 0
        while batches < args.disc_max_batches:
            check += 1
            for _ in range(min(args.disc_check, args.disc_max_batches - batches)):
                with torch.no_grad():
                    imgs = torch.cat([stream.take(args.batch), real_batch(src, args.batch * args.real_mult)])
                    tau = torch.rand(len(imgs), device=device, generator=gen)
                    imgs = noised(imgs, tau, torch.randn_like(imgs))
                disc.train()
                with amp():
                    logits = dnet(tau, imgs).float()
                loss = (wts * F.binary_cross_entropy_with_logits(logits, y, reduction="none")).sum() / wts.sum()
                dopt.zero_grad(set_to_none=True)
                dscaler.scale(loss).backward()
                dscaler.step(dopt)
                dscaler.update()
                dl.append(loss.detach())
                batches += 1
                if time.time() - t_log > 60:
                    log.detail(f"    round {r} discriminator batch {batches} of {args.disc_max_batches}: training loss "
                               f"{torch.stack(dl[-50:]).mean().item():.4f}; {stream.drawn} samples drawn")
                    t_log = time.time()
            hl, ha, hb = held_eval()
            better = hl < best[0]
            if better:
                best = (hl, ha, hb, check, copy.deepcopy(disc.state_dict()))
            log.detail(f"    round {r} discriminator check {check} (batch {batches} of {args.disc_max_batches}): training loss "
                       f"{torch.stack(dl[-args.disc_check:]).mean().item():.4f}, held-out {hl:.4f}"
                       f"{' *' if better else '  '} accuracy {ha * 100:.1f}% (by tau in fifths, low to high: "
                       + " / ".join(f"{b * 100:.1f}%" for b in hb) + ")")
            if check - best[3] >= args.disc_patience or hours() >= budget:
                break
        disc.load_state_dict(best[4])
        disc.eval()
        secs["disc_sampling"] = stream.secs
        secs["disc_train"] = time.time() - t0 - secs["held_sampling"] - stream.secs

        # pick the discriminator's noise level
        t0 = time.time()
        with torch.no_grad():
            fakes = sample(args.ess_size)
            eps = torch.randn_like(fakes)

            def logits_at(tau_):
                ls = []
                tv = torch.full((1000,), tau_, device=device)
                for s in range(0, args.ess_size, 1000):
                    with amp():
                        ls.append(dnet(tv[:len(fakes[s:s + 1000])],
                                       noised(fakes[s:s + 1000], tv[:len(fakes[s:s + 1000])], eps[s:s + 1000])).float())
                return torch.cat(ls)

            def ess_of(lg):
                return math.exp(2 * torch.logsumexp(lg, 0).item() - torch.logsumexp(2 * lg, 0).item()) / len(lg)

            lo, hi = 0.0, 1.0
            for _ in range(10):
                mid = (lo + hi) / 2
                if ess_of(logits_at(mid)) >= args.target_ess:
                    hi = mid
                else:
                    lo = mid
            tau_star = hi
            lg_star = logits_at(tau_star)
            ess_star = ess_of(lg_star)
            ess_clean = ess_of(logits_at(0.0))
            ess_grid = [ess_of(logits_at(g)) for g in ESS_GRID]  # (to see whether the ESS falls steadily with tau)
        secs["ess"] = time.time() - t0

        # update the denoiser
        t0 = time.time()
        stream = Stream()
        tv = torch.full((args.batch,), tau_star, device=device)
        steps = args.fm_images // args.batch
        losses, wmax = [], []
        t_log = time.time()
        for i in range(steps):
            with torch.no_grad():
                x0 = stream.take(args.batch)
                with amp():
                    lw = dnet(tv, noised(x0, tv, torch.randn_like(x0))).float()
                w = torch.softmax(lw, 0) * args.batch
            losses.append(fm_step(x0, w))
            wmax.append(w.max())
            state["step"] += 1
            if time.time() - t_log > 60:
                log.detail(f"    round {r} denoiser step {i + 1} of {steps}: weighted loss "
                           f"{torch.stack(losses[-100:]).mean().item():.4f}")
                t_log = time.time()
            if hours() >= budget:
                return False
        secs["fm_sampling"] = stream.secs
        secs["fm_train"] = time.time() - t0 - stream.secs
        state["round"] = r
        rec = dict(round=r, hours=hours(), tau_star=tau_star, ess=ess_star, ess_clean=ess_clean, ess_grid=ess_grid,
                   disc_loss=best[0], disc_acc=best[1], disc_bins=best[2], disc_checks=best[3], disc_batches=batches,
                   fm_loss=torch.stack(losses).mean().item(), w_max=torch.stack(wmax).mean().item(), secs=secs,
                   minutes=(time.time() - t_round) / 60)
        hist["rounds"].append(rec)
        log(f"round {r} done in {rec['minutes']:.1f} min: discriminator held-out loss {best[0]:.4f}, accuracy "
            f"{best[1] * 100:.1f}% (by tau in fifths, low to high: " + " / ".join(f"{b * 100:.1f}%" for b in best[2])
            + f"; best check {best[3]}, {batches} of {args.disc_max_batches} batches); denoiser {steps} of {steps} steps; tau* {tau_star:.4f}, ESS "
            f"{ess_star:.3f} there, {ess_clean:.4f} at tau 0, at tau 0.1..0.9: "
            + " ".join(f"{e_:.3f}" for e_ in ess_grid) + f"; denoiser weighted loss {rec['fm_loss']:.4f}, "
            f"mean batch max weight {rec['w_max']:.2f}; time: " + ", ".join(f"{k} {v / 60:.1f}" for k, v in secs.items())
            + " min")
        save()
        if time.time() - last_eval > args.eval_minutes * 60:
            evaluate(f"round {r}")
            last_eval = time.time()
        plot(hist, grid, test_nn, os.path.join(out, "run.png"))
        return True

    if state["phase"] == "fm":
        fm_phase(stage1_end if args.mode == "staged" else budget)
        if args.mode == "staged":
            state["phase"] = "rounds"
            hist["stage2_hours"] = hours()
            log(f"stage 1 done at {hours():.2f} h ({state['step']} steps): rounds from here on, the other half's "
                f"images as the reals, from stage 1's final denoiser")
            save()
    if state["phase"] == "rounds":
        if not hist["evals"]:
            evaluate("start")
            last_eval = time.time()
        while hours() < budget and round_once():
            pass
        evaluate(f"done, round {state['round']}")
        save()
    log(f"done in {(time.time() - began) / 3600:.2f} h ({hours():.2f} h in all); {out}")


def plot(hist, grid, test_nn, path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ev, rd = hist["evals"], hist["rounds"]
    ax = axes[0, 0]
    for name, color in (("raw", COMPONENT_COLORS["train"]), ("ema", COMPONENT_COLORS["val"])):
        pts = [(e["hours"], e[f"fid_{name}"]) for e in ev if f"fid_{name}" in e]
        if pts:
            ax.plot(*zip(*pts), "o-", color=color, markersize=3, label=f"{name} denoiser")
        pts = [(e["hours"], e[f"fid_{name}_ref"]) for e in ev if f"fid_{name}_ref" in e]
        if pts:
            ax.plot(*zip(*pts), "o--", color=color, markersize=2, linewidth=0.8, label=f"{name}, reference steps")
    if hist.get("stage2_hours"):
        ax.axvline(hist["stage2_hours"], color=MUTED, linestyle="--", linewidth=0.8)
    if any("fid_raw" in e for e in ev):
        ax.set_yscale("log")
        ax.legend(frameon=False, labelcolor=INK)
    _style(ax, "FID against the CIFAR test images (vertical: stage 2 starts)", "hours", "FID")
    ax = axes[0, 1]
    if rd:
        ax.plot([r["round"] for r in rd], [r["tau_star"] for r in rd], "o-", color=COMPONENT_COLORS["val"],
                markersize=3)
        ax.set_ylim(0, 1)
    _style(ax, "tau*: the least noise at the target ESS", "round", "tau")
    ax = axes[0, 2]
    if rd:
        xs = [r["round"] for r in rd]
        ax.plot(xs, [r["disc_acc"] * 100 for r in rd], "o-", color=INK, markersize=3, label="all")
        cm = plt.get_cmap("viridis")
        for k in range(len(TAU_BINS) - 1):
            ax.plot(xs, [r["disc_bins"][k] * 100 for r in rd], "-", color=cm(k / (len(TAU_BINS) - 2)), linewidth=1,
                    label=f"tau {TAU_BINS[k]:.1f}-{min(TAU_BINS[k + 1], 1.0):.1f}")
        ax.axhline(50, color=MUTED, linestyle="--", linewidth=0.8)
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "discriminator held-out accuracy (its best check)", "round", "%")
    ax = axes[1, 0]
    if hist["fm"]:
        ax.plot([f["hours"] for f in hist["fm"]], [f["loss"] for f in hist["fm"]], color=COMPONENT_COLORS["train"],
                linewidth=1, label="training (stage 1 / fm)")
    pts = [(e["hours"], e["held_fm_ema"]) for e in ev if "held_fm_ema" in e]
    if pts:
        ax.plot(*zip(*pts), "o-", color=COMPONENT_COLORS["val"], markersize=3, label="held-out reals (EMA)")
    if rd:
        ax.plot([r["hours"] for r in rd], [r["fm_loss"] for r in rd], "s", color=COMPONENT_COLORS["test"],
                markersize=3, label="rounds: weighted, on samples")
    ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "flow-matching loss", "hours", "mse")
    ax = axes[1, 1]
    if rd:
        xs = [r["round"] for r in rd]
        bottom = [0.0] * len(rd)
        cmap = plt.get_cmap("tab10")
        for k, key in enumerate(rd[0]["secs"]):
            ys = [r["secs"][key] / 60 for r in rd]
            ax.bar(xs, ys, bottom=bottom, color=cmap(k), label=key)
            bottom = [b + y for b, y in zip(bottom, ys)]
        ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax, "time a round by part", "round", "minutes")
    ax = axes[1, 2]
    if "ema" in grid:
        g = torchvision.utils.make_grid(torch.cat([grid["raw"][:32], grid["ema"][:32]]), nrow=8, padding=1)
        ax.imshow(g.permute(1, 2, 0).numpy())
        nn_ = [e for e in ev if "nn_ema" in e]
        sub = (f"closest-training distance EMA {nn_[-1]['nn_ema']:.3f} (test {test_nn:.3f})" if nn_ else "")
        ax.set_title(f"latest samples: raw (top 4 rows), EMA (bottom 4)\n{sub}", color=INK, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
