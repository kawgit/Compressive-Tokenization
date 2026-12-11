"""The whole-code GAN of train_seqgan.py (the user's spec of 11-18) with a prior step that can learn: a frozen
likelihood-trained RemPrior (--init) as the base, a small zero-initialised residual logit head on top of it trained
by PPO against a pixel-space discriminator of the codes' prefixes.

Why (11-19): train_seqgan.py's REINFORCE on the whole RemPrior (846c, 846e) did not move the discriminator's verdict
in 10 epochs (mean logit on fresh samples -2.92 -> -2.91; the next step's discriminator 85.9% against 86.2%): with
one scalar reward per 512-token code, 500 codes an update, used once, through 2.7M parameters and 16 Monte Carlo
draws per node, the gradient was mostly noise (KL(q || p) 0.12 nats a code at no gain, where the exp(l) p tilt at
that KL would gain about a nat of logit).

The prior here: q(token | node) = softmax(b + h(node)) with b the base RemPrior's calibrated log probabilities
(computed once when a code is sampled, --sample-draws draws, and stored: exact and fixed thereafter) and h a per-child
head (dvae/remprior.py's RemDisc: each child's mean and last deltas through a small FiLM conv net conditioned on the
depth; its output starts at zero, so q starts as the base). Only h trains (--train-base is not offered: the base's
Gaussian parametrisation collapsed without a likelihood anchor in 844b).

for each step (up to --steps):
  1. The discriminator (DepthPixelDisc, carried from step to step): --disc-fakes codes sampled from the prior (and
     --disc-held more, held out) against the tree's codes of the training images (val's held out), each example at
     a random checkpoint (every --prefix-every depths and the full code), decoded to pixels (centred, mirrored at
     random with --flip); binary cross-entropy, at least --min-disc-epochs, then early-stopped on the held-out loss.
  2. The prior: p = the step's starting prior. Buffers of --buffer codes are sampled from the current q; each code's
     reward is train_seqgan.py's: R_c = softplus(r_c) + sigmoid(r_c), r_c = log q(x_<c) - log p(x_<c) - l_c(x) at
     each checkpoint c (the spec's -log trust', trust' = a / (a + q), a = exp(l) p), and token d's cost is R at the
     full code (or, --lam < 1, mixed with its next checkpoint's) less R at the last checkpoint at or before d; costs
     are centred per depth over the buffer and scaled to unit spread (advantages A = -cost). PPO: --ppo-epochs passes
     over the buffer in minibatches of --minibatch codes, loss -mean min(rho A, clip(rho, 1 - eps, 1 + eps) A) over
     tokens, rho = q(x_d) / q_old(x_d) per token. Buffers continue until KL(q || p) (exact: summed over each code's
     nodes of KL between the two token distributions, on the latest buffer) passes --kl-max nats a code, or
     --max-buffers.
  Steps stop once --step-patience steps have not lowered the discriminator's held-out accuracy on full codes, or past
  --hours.

run.log: a line per discriminator epoch, per buffer (rewards, the discriminator's mean logit on the buffer, KL, PPO's
clip fraction and ratio spread, seconds by phase), per step (accuracy by checkpoint, val bits). run.png from the
start, refreshed every 30 s or so. Kept: head.pt and steps/sNN/head.pt (the head; the base is --init), disc.pt,
samples.pt (real val codes and each step's held-out samples, float16: rejudge.py).

Run from the repo: python train_seqppo.py --init artifacts/<remprior run>/prior.pt --bf16
"""

import argparse
import copy
import json
import math
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
import torch.nn as nn  # noqa: E402

from dvae.remprior import FiLMBlock, RemDisc, RemPrior  # noqa: E402
from dvae.vprior import CandStore, CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import load_prior  # noqa: E402
from train_guide import augment  # noqa: E402
from train_seqgan import DepthPixelDisc  # noqa: E402

LN2 = math.log(2)


class TiltHead(nn.Module):
    """A residual logit per child [B, V]: a small conv net reads the node once (its mean and last deltas, as RemPrior
    does, conditioned on the depth by FiLM) and gives a direction u [B, D] in the latents; child v's logit is u . c_v,
    c_v the child's candidate step in units of the depth's rms remainder: a learned tilt of the next step toward some
    children. Its last convolution starts at zero (no tilt)."""

    scale: torch.Tensor

    def __init__(self, depths, V=8, shape=(2, 16, 16), channels=32, blocks=3, history=16):
        super().__init__()
        shape = tuple(shape)
        self.config = dict(kind="tilt_head", depths=depths, V=V, shape=shape, channels=channels, blocks=blocks,
                           history=history)
        self.V, self.shape, self.window = V, shape, history
        C = shape[0]
        self.register_buffer("scale", torch.ones(depths + 1))
        self.depth = nn.Embedding(depths + 1, 64)
        self.stem = nn.Conv2d((1 + history) * C, channels, 3, padding=1)
        self.blocks = nn.ModuleList(FiLMBlock(channels, 64) for _ in range(blocks))
        self.out_norm = nn.GroupNorm(8, channels)
        self.out = nn.Conv2d(channels, C, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        assert self.out.bias is not None
        nn.init.zeros_(self.out.bias)

    def set_scales(self, rms):
        self.scale[:len(rms)] = rms.to(self.scale)

    def forward(self, x):
        B = len(x.d)
        C, H, W = self.shape
        s = self.scale[x.d]
        recent = (x.win.float() / s[:, None, None]).flatten(1)
        h = self.stem(torch.cat([x.mean.float(), recent], 1).view(B, (1 + self.window) * C, H, W))
        e = self.depth(x.d)
        for blk in self.blocks:
            h = blk(h, e)
        u = self.out(F.silu(self.out_norm(h))).float().flatten(1)  # [B, D]
        return torch.einsum("bd,bvd->bv", u, x.cands.float() / self.scale[(x.d + 1).clamp_max(len(self.scale) - 1),
                                                                          None, None])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="the base prior: a train_remprior.py prior.pt (frozen)")
    p.add_argument("--depths", type=int, default=None, help="the codes' depths (default: the prior's run's)")
    p.add_argument("--head", choices=("tilt", "children"), default="tilt", help="tilt: TiltHead (one small net per "
                   "node, a tilt of the next step); children: RemDisc (a small net per child; 847a: costly)")
    p.add_argument("--head-channels", type=int, default=32)
    p.add_argument("--head-blocks", type=int, default=3)
    p.add_argument("--prefix-every", type=int, default=8, help="the discriminator's checkpoints: every this many "
                   "depths, and the full code (0: the full code alone)")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--step-patience", type=int, default=3)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--disc-fakes", type=int, default=10000)
    p.add_argument("--compile", action="store_true", help="the base's trunk through torch.compile (sampling's cost is "
                   "~80%% the base's trunk)")
    p.add_argument("--reuse-buffers", type=int, default=0, help="the last this many buffers of a step are the next "
                   "step's discriminator's training fakes (the rest of --disc-fakes sampled afresh; its held-out ones "
                   "always are)")
    p.add_argument("--disc-held", type=int, default=2000)
    p.add_argument("--train", type=int, default=None)
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--disc-batch", type=int, default=256)
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shift", type=int, default=0)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--online-disc", type=int, default=0, help="after each buffer, the discriminator takes this many "
                   "epochs on the latest buffers' samples (--reuse-buffers of them, at least the one) against real codes: "
                   "it follows the prior instead of standing still for a whole step")
    p.add_argument("--cap", type=float, default=None, help="the rewards' logits capped at each checkpoint at this "
                   "quantile of real val codes' logits (the discriminator has adversarial regions far above any real "
                   "image: 849)")
    p.add_argument("--r1", type=float, default=0.0, help="R1 penalty: gamma / 2 E ||d logit / d image||^2 on real "
                   "images (a smoother discriminator: its input gradient is credit path's signal)")
    p.add_argument("--min-disc-epochs", type=int, default=50)
    p.add_argument("--max-disc-epochs", type=int, default=300)
    p.add_argument("--disc-init", default=None, help="a disc.pt to start the discriminator from (same checkpoints)")
    p.add_argument("--credit", choices=("ppo", "path"), default="ppo", help="ppo: PPO on each code's reward (847b/c); "
                   "path: every child's first-order credit g . c_v, g the discriminator's gradient (realness) with "
                   "respect to the code's latents, c_v the child's step; the head fit to softmax(log q + eta g . c_v) "
                   "per node, eta set so that a buffer moves --path-kl nats a code")
    p.add_argument("--path-kl", type=float, default=0.3, help="nats a code a buffer's target moves (credit path)")
    p.add_argument("--path-prefix", type=float, default=0.0, help="credit path: plus this times the gradient at the "
                   "token's next checkpoint (the prefix discriminators')")
    p.add_argument("--path-full", type=float, default=1.0, help="credit path: the full code's gradient's weight (0: the "
                   "next checkpoint's alone, --path-prefix)")
    p.add_argument("--path-epochs", type=int, default=2)
    p.add_argument("--buffer", type=int, default=2000, help="codes sampled per buffer")
    p.add_argument("--minibatch", type=int, default=250, help="codes per PPO update")
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.5, help="nats a code: a buffer's PPO epochs stop once the head "
                   "has moved this far from the policy that sampled it (estimated on its tokens)")
    p.add_argument("--max-buffers", type=int, default=10, help="per step")
    p.add_argument("--kl-max", type=float, default=2.0, help="nats a code: the step's trust region around p")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--sample-draws", type=int, default=64, help="the base's draws per node when sampling")
    p.add_argument("--node-batch", type=int, default=8192, help="nodes through the head at once, no gradient")
    p.add_argument("--grad-batch", type=int, default=4096, help="nodes through the head at once with a gradient")
    p.add_argument("--chunk", type=int, default=1000, help="codes sampled at once")
    p.add_argument("--val-bits", type=int, default=500)
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_seqppo.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    loaded, pargs = load_prior(args.init, device)
    assert isinstance(loaded, RemPrior), "--init: a RemPrior"
    base: RemPrior = loaded
    base.samples = args.sample_draws
    torch.backends.cudnn.benchmark = True
    if args.compile:
        base.dist = torch.compile(base.dist, dynamic=True)
    for q_ in base.parameters():
        q_.requires_grad_(False)
    tree = VTree(pargs["tree"], device, args.depths or pargs.get("depths"), node_batch=pargs.get("node_batch", 2048))
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    C, H, W = shape = tuple(lat["shape"])
    D = C * H * W
    every = args.prefix_every
    cks = sorted(set(list(range(every, K + 1, every)) if every > 0 else []) | {K})
    J = len(cks)
    cpos = {c: j for j, c in enumerate(cks)}
    blk = torch.tensor([sum(c <= d for c in cks) for d in range(K)], device=device)
    ck_idx = torch.tensor(cks, device=device) - 1

    @torch.no_grad()
    def decode(z):
        mean = lat["mean"].to(device)[None, :, None, None]
        std = lat["std"].to(device)[None, :, None, None]
        qa.model.decoder.eval()
        outs = [qa.model.decoder(z[i:i + 1000].float().view(-1, C, H, W) / lat["scale"] * std + mean).clamp(0, 1)
                for i in range(0, len(z), 1000)]
        return torch.cat(outs).half()

    @torch.no_grad()
    def prefixes(X):
        outs = []
        for i in range(0, len(X), 1000):
            _, shots = tree.code(X[i:i + 1000], K, snapshots=set(cks))
            outs.append(torch.stack([shots[c] for c in cks], 1).to(device))
        return torch.cat(outs)

    t0 = time.time()
    Xtr = lat["train"].flatten(1)[:args.train].float().to(device)
    Xva = lat["val"].flatten(1).float().to(device)
    real_tr = prefixes(Xtr)
    real_va = prefixes(Xva[:args.disc_held])
    # (val codes for the prior's val bits: their nodes, the base's log probabilities there, once)
    nv = args.val_bits
    vstore = CandStore(nv, K, V, D, device, tree.mean, parts=True)
    for s in range(0, nv, args.chunk):
        rows = torch.arange(s, min(s + args.chunk, nv), device=device)
        tree.code(Xva[rows], K, visit=vstore.writer(rows))
    vbase = torch.zeros(nv, K, V, dtype=torch.float16, device=device)
    with torch.no_grad():
        for i, d in pieces(nv, K, 2048, device):
            with amp():
                vbase[i, d] = base(vstore.inputs(i, d, base.window)).half()
    # (each depth's rms remainder, the head's input scale: from the val codes)
    rms = torch.stack([(Xva[:nv] - (tree.mean + vstore.cum[:, d].float())).square().mean().sqrt() for d in range(K + 1)])
    log(f"real: {len(real_tr)} training and {len(real_va)} val images coded to {J} checkpoints, {nv} val codes "
        f"and the base's log probabilities on them; {time.time() - t0:.0f}s")

    head: nn.Module = (TiltHead(K, V, shape, args.head_channels, args.head_blocks, base.window) if args.head == "tilt"
                       else RemDisc(K, V, shape, args.head_channels, args.head_blocks, base.window)).to(device)
    head.set_scales(rms)
    disc = DepthPixelDisc(J, args.disc_channels).to(device)
    if args.disc_init:
        disc.load_state_dict(torch.load(args.disc_init, map_location=device)["state_dict"])
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    log(f"base {args.init} (frozen, {sum(q.numel() for q in base.parameters()):,} parameters); head "
        f"{sum(q.numel() for q in head.parameters()):,} parameters; discriminator "
        f"{sum(q.numel() for q in disc.parameters()):,}; tree {pargs['tree']}, {K} depths, V = {V}; {J} checkpoints")
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    hgen = torch.Generator(device).manual_seed(args.seed + 2)
    held_jr = torch.randint(0, J, (len(real_va),), device=device, generator=hgen)
    held_jf = torch.randint(0, J, (args.disc_held,), device=device, generator=hgen)

    def head_logits(net, store, i, d):
        with amp():
            return net(store.inputs(i, d, base.window)).float()

    @torch.no_grad()
    def sample(net, n: int, keep: bool = True):
        """n codes from softmax(base + net): a store of their nodes and the base's log probabilities [n, K, V] at
        them (keep), and their reconstructions at every checkpoint [n, J, D] (float16)."""
        kept = CandStore(n, K, V, D, device, tree.mean, parts=False) if keep else None
        bases = torch.zeros(n, K, V, dtype=torch.float16, device=device) if keep else None
        pre = torch.zeros(n, J, D, dtype=torch.float16, device=device)
        net.eval()
        base.eval()
        times = [0.0, 0.0, time.time()]  # (the first chunk's seconds in the base and in the head, and its start)
        for s in range(0, n, args.chunk):
            m = min(args.chunk, n - s)
            store = kept if kept is not None else CandStore(m, K, V, D, device, tree.mean, parts=False)
            rows = torch.arange(s, s + m, device=device) if kept is not None else torch.arange(m, device=device)
            put = store.writer(rows)
            running = tree.mean.float().expand(m, -1).clone()
            ar = torch.arange(m, device=device)

            def choose(d, cands, shares, parts, rows=rows, put=put, m=m, store=store, running=running, ar=ar, s=s):
                dd = torch.full((m,), d, dtype=torch.long, device=device)
                x = store.inputs(rows, dd, base.window, cands.float(), parts.float())
                timing = s == 0 and n >= args.chunk
                if timing:
                    sync()
                    ta = time.time()
                with amp():
                    b = base(x).float()
                    if timing:
                        sync()
                        times[0] += time.time() - ta
                        ta = time.time()
                    lg = b + net(x).float()
                    if timing:
                        sync()
                        times[1] += time.time() - ta
                token = torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]
                put(d, cands, token, shares, parts)
                if bases is not None:
                    bases[s:s + m, d] = b.half()
                running.add_(cands.float()[ar, token])
                if d + 1 in cpos:
                    pre[s:s + m, cpos[d + 1]] = running.half()
                return token
            tree.sample(m, choose, K)
            if s == 0 and n >= args.chunk:
                sync()
                log.detail(f"    sampling: a chunk of {m} codes in {time.time() - times[2]:.1f}s, {times[0]:.1f}s of it "
                           f"in the base, {times[1]:.1f}s in the head (the rest: the tree)")
        return kept, bases, pre

    @torch.no_grad()
    def token_logprobs(net, store, bases, n):
        """[n, K]: the sampled tokens' log probabilities under softmax(bases + net), and [n, K, V] all of them."""
        net.eval()
        full = torch.zeros(n, K, V, device=device)
        for i, d in pieces(n, K, args.node_batch, device):
            full[i, d] = (bases[i, d].float() + head_logits(net, store, i, d)).log_softmax(-1)
        tok = store.tok[:n].long()
        return full.gather(-1, tok[..., None])[..., 0], full

    @torch.no_grad()
    def disc_logit(pre, j):
        disc.eval()
        return torch.cat([disc(decode(pre[i:i + 1000]).float() * 2 - 1, j[i:i + 1000])
                          for i in range(0, len(pre), 1000)])

    @torch.no_grad()
    def all_logits(pre):
        n = len(pre)
        js = torch.arange(J, device=device).repeat(n)
        return disc_logit(pre.reshape(n * J, D), js).view(n, J)

    @torch.no_grad()
    def val_bits(net):
        tot = 0.0
        tok = vstore.tok.long()
        for i, d in pieces(nv, K, args.node_batch, device):
            lg = (vbase[i, d].float() + head_logits(net, vstore, i, d)).log_softmax(-1)
            tot -= lg.gather(-1, tok[i, d][:, None]).sum().item()
        return tot / nv / LN2

    records: dict = dict(args=vars(args), K=K, V=V, checkpoints=cks, steps=[], disc_steps=[], disc_epochs=[],
                         buffers=[])
    shown: dict = {}
    last_plot = [0.0]

    def refresh(force=False):
        if force or time.time() - last_plot[0] >= 30:
            last_plot[0] = time.time()
            with open(os.path.join(out, "records.json.tmp"), "w") as f:
                json.dump(records, f)
            os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
            plot(records, shown, os.path.join(out, "run.png"))

    bits0 = val_bits(head)
    records["bits0"] = bits0
    refresh(force=True)
    log(f"start: val bits per image of real codes' tokens under the prior {bits0:.2f}")
    def disc_epoch(fk):
        """One pass of the discriminator over fakes fk [n, J, D] (each at a random checkpoint) against as many real
        training codes: its summed loss and batches."""
        disc.train()
        order = torch.randperm(len(fk), device=device)
        tl, nb = 0.0, 0
        for s in range(0, len(order), args.disc_batch):
            fi = order[s:s + args.disc_batch]
            ri = torch.randint(0, len(real_tr), (len(fi),), device=device)
            jr = torch.randint(0, J, (len(ri),), device=device)
            jf = torch.randint(0, J, (len(fi),), device=device)
            x = augment(decode(torch.cat([real_tr[ri, jr], fk[fi, jf]])).float() * 2 - 1, args.flip, args.shift)
            y = torch.cat([torch.ones(len(ri)), torch.zeros(len(fi))]).to(device)
            if args.r1 > 0:
                x.requires_grad_(True)
            logits = disc(x, torch.cat([jr, jf]))
            loss = F.binary_cross_entropy_with_logits(logits, y) * 2
            if args.r1 > 0:
                (gx,) = torch.autograd.grad(logits[:len(ri)].sum(), x, create_graph=True)
                loss = loss + args.r1 / 2 * gx[:len(ri)].square().sum((1, 2, 3)).mean()
            dopt.zero_grad(set_to_none=True)
            loss.backward()
            dopt.step()
            tl, nb = tl + loss.item(), nb + 1
        disc.eval()
        return tl / max(1, nb) * nb, nb

    def latent_grads(pre, r, js):
        """[n, len(js), D]: the realness gradient sigmoid(r_j) d l_j / d z at checkpoints js of reconstructions pre
        [n, J, D] (r [n, J]: the spec's r at each checkpoint; d softplus(r) / d l = -sigmoid(r))."""
        disc.eval()
        qa.model.decoder.eval()
        mean = lat["mean"].to(device)[None, :, None, None]
        std = lat["std"].to(device)[None, :, None, None]
        out_ = torch.zeros(len(pre), len(js), D, device=device)
        for k, j in enumerate(js):
            for s0 in range(0, len(pre), 500):
                z = pre[s0:s0 + 500, j].float().requires_grad_(True)
                img = qa.model.decoder(z.view(-1, C, H, W) / lat["scale"] * std + mean).clamp(0, 1) * 2 - 1
                ell_ = disc(img, torch.full((len(z),), j, dtype=torch.long, device=device))
                w_ = torch.sigmoid(r[s0:s0 + 500, j]).detach()
                (g,) = torch.autograd.grad((w_ * ell_).sum(), z)
                out_[s0:s0 + 500, k] = g
        return out_

    def path_fit(net, opt, store, bases, pre, r, fq, n):
        """Credit path: each node's children scored by g . c_v; net fit to softmax(fq + eta score) per node."""
        js = list(range(J)) if args.path_prefix > 0 and J > 1 else [J - 1]
        assert args.path_full > 0 or len(js) > 1, "credit path needs --path-full > 0 or --path-prefix > 0 with checkpoints"
        G = latent_grads(pre, r, js)
        S = torch.zeros(n, K, V, device=device)
        for i, d in pieces(n, K, args.node_batch, device):
            g_ = (args.path_full * G[i, -1] if len(js) == 1 else
                  args.path_full * G[i, J - 1] + args.path_prefix * G[i, blk[d].clamp_max(J - 1)])
            cands = store.cand[i, d].float() * store.scale[i, d][:, None, None]
            S[i, d] = torch.einsum("bvd,bd->bv", cands, g_)
        del G

        def moved(eta):
            t_ = (fq + eta * S).log_softmax(-1)
            return (t_.exp() * (t_ - fq)).sum(-1).sum(1).mean().item()
        lo, hi = 0.0, 1.0
        while moved(hi) < args.path_kl and hi < 1e8:
            hi *= 4
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if moved(mid) < args.path_kl else (lo, mid)
        eta = (lo + hi) / 2
        target = (fq + eta * S).log_softmax(-1)  # [n, K, V]
        credit_sd = (S - S.mean(-1, keepdim=True)).std().item()
        del S

        def ce_pass(train):
            tot_ = 0.0
            order = torch.randperm(n * K, device=device)
            for f0 in range(0, n * K, args.grad_batch):
                f = order[f0:f0 + args.grad_batch]
                i, d = f // K, f % K
                with torch.set_grad_enabled(train):
                    lg = (bases[i, d].float() + head_logits(net, store, i, d)).log_softmax(-1)
                    loss = -(target[i, d].exp() * lg).sum(-1).mean()
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                tot_ += loss.item() * len(f)
            return tot_ / (n * K)
        net.eval()
        ce0 = ce_pass(False)
        net.train()
        for _ in range(args.path_epochs):
            ce_pass(True)
        net.eval()
        ce = ce_pass(False)
        _, fq2 = token_logprobs(net, store, bases, n)
        moved_ = (fq2.exp() * (fq2 - fq)).sum(-1).sum(1).mean().item()
        return dict(eta=eta, ce0=ce0, ce=ce, moved=moved_, credit_sd=credit_sd)

    best_acc, best_step = float("inf"), -1
    recent: list[torch.Tensor] = []  # (the latest buffers' reconstructions, for --reuse-buffers)
    caps = torch.full((J,), float("inf"), device=device)  # (--cap: each checkpoint's, from the latest discriminator)
    for step in range(args.steps):
        ts = time.time()
        # 1. the discriminator
        reused = torch.cat(recent)[:args.disc_fakes] if recent else None
        fresh = args.disc_fakes - (0 if reused is None else len(reused))
        _, _, fpre = sample(head, fresh + args.disc_held, keep=False)
        fk, fh = fpre[:fresh], fpre[fresh:]
        if reused is not None:
            fk = torch.cat([reused, fk])
        recent.clear()
        t_sample = time.time() - ts
        near, _ = qa.nearest(fh[:args.qa_n, J - 1].float())
        shown.update(step=step, images=decode(fh[:args.qa_n, J - 1]).float().cpu(), nearest=near)
        refresh(force=True)

        @torch.no_grad()
        def held_out():
            lr_ = disc_logit(real_va[torch.arange(len(real_va), device=device), held_jr], held_jr)
            lf_ = disc_logit(fh[torch.arange(len(fh), device=device), held_jf], held_jf)
            loss = (F.softplus(-lr_).mean() + F.softplus(lf_).mean()).item()
            acc = 0.5 * ((lr_ > 0).float().mean() + (lf_ < 0).float().mean()).item()
            return dict(loss=loss, acc=acc, logit_fake=lf_.mean().item(), logit_real=lr_.mean().item())

        @torch.no_grad()
        def by_checkpoint():
            lr_, lf_ = all_logits(real_va), all_logits(fh)
            if args.cap is not None:
                caps[:] = torch.quantile(lr_.float(), args.cap, dim=0)
            return (0.5 * ((lr_ > 0).float().mean(0) + (lf_ < 0).float().mean(0))).tolist(), lf_[:, -1].mean().item()

        h0 = held_out()
        acc0, fake_logit0 = by_checkpoint()
        dbest = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)
        records["disc_epochs"].append(dict(step=step, e=0, train=None, **h0))
        log(f"step {step}: {len(fpre)} codes sampled in {t_sample:.0f}s ({len(fk) - fresh} of the training fakes from "
            f"the last buffers); the last discriminator on them: held-out "
            f"accuracy {h0['acc'] * 100:.1f}%, full codes {acc0[-1] * 100:.1f}%, mean full-code logit on the samples "
            f"{fake_logit0:.3f}")
        e = 0
        for e in range(1, args.max_disc_epochs + 1):
            te = time.time()
            tl, nb = disc_epoch(fk)
            h = held_out()
            better = h["loss"] < dbest[0]
            if better:
                dbest = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
            records["disc_epochs"].append(dict(step=step, e=e, train=tl / nb, **h))
            log(f"  step {step} discriminator epoch {e}: train loss {tl / nb:.4f}, held-out {h['loss']:.4f}"
                f"{' *' if better else '  '} accuracy {h['acc'] * 100:.1f}% ({time.time() - te:.1f}s)")
            refresh()
            if e - dbest[1] >= args.patience and e >= args.min_disc_epochs:
                break
        disc.load_state_dict(dbest[2])
        dh = dbest[3]
        acc, fake_logit = by_checkpoint()
        records["disc_steps"].append(dict(step=step, acc=acc, acc0=acc0, fake_logit=fake_logit,
                                          fake_logit0=fake_logit0))
        refresh(force=True)
        show = [j for j in range(J) if cks[j] % max(1, K // 8) == 0 or j == J - 1]
        log(f"step {step}: discriminator held-out accuracy {h0['acc'] * 100:.1f}% -> {dh['acc'] * 100:.1f}% (epoch "
            f"{dbest[1]} of {e}); by checkpoint " + ", ".join(f"{cks[j]}: {acc[j] * 100:.1f}%" for j in show))
        torch.save(dict(state_dict=disc.state_dict(), checkpoints=cks, args=vars(args)), os.path.join(out, "disc.pt"))
        os.makedirs(os.path.join(out, "steps", f"s{step:02d}"), exist_ok=True)
        torch.save(dict(state_dict=disc.state_dict(), checkpoints=cks, args=vars(args)),
                   os.path.join(out, "steps", f"s{step:02d}", "disc.pt"))  # (against step's prior: smc_sample.py)
        if acc[-1] < best_acc - 1e-3:
            best_acc, best_step = acc[-1], step
        saved = torch.load(os.path.join(out, "samples.pt")) if os.path.exists(os.path.join(out, "samples.pt")) else {}
        saved.update(shape=list(shape), real=real_va[:, J - 1].cpu(), **{f"s{step}": fh[:, J - 1].cpu()})
        torch.save(saved, os.path.join(out, "samples.pt"))
        if step - best_step >= args.step_patience:
            log(f"step {step}: {args.step_patience} steps without a lower full-code accuracy than step {best_step}'s "
                f"{best_acc * 100:.1f}%: done")
            break

        # 2. the prior: PPO on the head against this discriminator, within KL(q || p) <= --kl-max of p
        ref = copy.deepcopy(head)
        ref.eval()
        hopt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
        kl = 0.0
        b = 0
        for b in range(1, args.max_buffers + 1):
            t1 = time.time()
            store, bases, pre = sample(head, args.buffer)
            if args.reuse_buffers > 0:
                recent.append(pre)
                del recent[:-args.reuse_buffers]
            assert store is not None and bases is not None
            sync()
            t2 = time.time()
            n = args.buffer
            ell = all_logits(pre).clamp_max(caps)  # [n, J]
            lq, fq = token_logprobs(head, store, bases, n)
            lp, fp = token_logprobs(ref, store, bases, n)
            kl_nodes = (fq.exp() * (fq - fp)).sum(-1)  # [n, K] exact KL per node
            kl = kl_nodes.sum(1).mean().item()
            del fp
            r = lq.cumsum(1)[:, ck_idx] - lp.cumsum(1)[:, ck_idx] - ell
            R = F.softplus(r) + torch.sigmoid(r)
            Rb = torch.cat([torch.full_like(R[:, :1], LN2 + 0.5), R], 1)
            cost = args.lam * R[:, -1:] + (1 - args.lam) * R[:, blk.clamp_max(J - 1)] - Rb[:, blk]
            cost = cost - cost.mean(0)
            adv = -cost / cost.std().clamp_min(1.0)  # [n, K] (in nats, or unit spread when wider: noise never amplified)
            sync()
            t3 = time.time()
            head.train()
            clipped = tot = 0.0
            ratios = []
            approx_kl, pe = 0.0, 0
            path: dict = {}
            if args.credit == "path":
                path = path_fit(head, hopt, store, bases, pre, r, fq, n)
            for pe in range(1, (args.ppo_epochs if args.credit == "ppo" else 0) + 1):
                order = torch.randperm(n, device=device)
                drift = 0.0  # (sum over this epoch's tokens of log q_old - log q: KL(q_old || q), per code below)
                for s in range(0, n, args.minibatch):
                    rows = order[s:s + args.minibatch]
                    m = len(rows)
                    hopt.zero_grad(set_to_none=True)
                    flat = torch.arange(m * K, device=device)
                    for f0 in range(0, m * K, args.grad_batch):
                        f = flat[f0:f0 + args.grad_batch]
                        i, d = rows[f // K], f % K
                        lg = (bases[i, d].float() + head_logits(head, store, i, d)).log_softmax(-1)
                        new = lg.gather(-1, store.tok[i, d].long()[:, None])[:, 0]
                        rho = (new - lq[i, d]).exp()
                        a = adv[i, d]
                        obj = torch.minimum(rho * a, rho.clamp(1 - args.clip, 1 + args.clip) * a)
                        (-obj.sum() / (m * K)).backward()
                        with torch.no_grad():
                            drift += (lq[i, d] - new).sum().item()
                            clipped += ((rho - 1).abs() > args.clip).float().sum().item()
                            tot += len(rho)
                            ratios.append((rho - 1).abs().mean().item())
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    hopt.step()
                approx_kl = drift / n
                if approx_kl > args.target_kl:
                    break
            sync()
            t4 = time.time()
            del fq
            rec = dict(step=step, b=b, loss=F.softplus(r[:, -1]).mean().item(), logit=ell[:, -1].mean().item(), **path,
                       logit_by_ck=ell.mean(0).tolist(), kl=kl, reward_sd=R[:, -1].std().item(),
                       clip_frac=clipped / max(1, tot), ratio_dev=sum(ratios) / max(1, len(ratios)), ppo_epochs=pe,
                       approx_kl=approx_kl,
                       sample=t2 - t1, score=t3 - t2, grad=t4 - t3)
            records["buffers"].append(rec)
            log(f"  step {step} buffer {b}: loss E_q[softplus(r)] {rec['loss']:.4f}, discriminator's mean full-code "
                f"logit on the buffer {rec['logit']:.3f}, KL(q || p) {kl:.3f} nats a code, rewards' sd "
                f"{rec['reward_sd']:.3f}; PPO clipped {rec['clip_frac'] * 100:.1f}% of tokens, mean |ratio - 1| "
                f"{rec['ratio_dev']:.4f}, {pe} epochs (drift {approx_kl:.3f} nats a code); "
                + (f"path credit: eta {path['eta']:.3g}, target CE {path['ce0']:.4f} -> {path['ce']:.4f}, moved "
                   f"{path['moved']:.3f} nats a code (target {args.path_kl:g}), credit sd {path['credit_sd']:.3g}; "
                   if path else "") + f"{t2 - t1:.0f}s sampling, {t3 - t2:.0f}s scoring, {t4 - t3:.0f}s PPO")
            if args.online_disc > 0:
                pool = torch.cat(recent) if recent else pre
                for _ in range(args.online_disc):
                    disc_epoch(pool)
                ho = held_out()
                rec.update(online_acc=ho["acc"], online_loss=ho["loss"])
                log(f"  step {step} buffer {b}: discriminator {args.online_disc} epochs on the latest {len(pool)} "
                    f"samples: held-out accuracy {ho['acc'] * 100:.1f}%, loss {ho['loss']:.4f}")
                if args.cap is not None:
                    with torch.no_grad():
                        caps[:] = torch.quantile(all_logits(real_va).float(), args.cap, dim=0)
            refresh()
            del store, bases
            if kl > args.kl_max:
                break
        bits = val_bits(head)
        torch.save(dict(state_dict=head.state_dict(), config=head.config, base=args.init, args=vars(args)),
                   os.path.join(out, "head.pt"))
        os.makedirs(os.path.join(out, "steps", f"s{step:02d}"), exist_ok=True)
        torch.save(dict(state_dict=head.state_dict(), config=head.config, base=args.init, args=vars(args)),
                   os.path.join(out, "steps", f"s{step:02d}", "head.pt"))
        records["steps"].append(dict(step=step, disc=dh, disc0=h0, acc=acc, acc0=acc0, buffers=b, kl=kl, bits=bits,
                                     seconds=time.time() - ts, hours=(time.time() - began) / 3600))
        log(f"step {step}: prior {b} buffers, KL(q || p) {kl:.3f}; val bits per image {bits:.2f} (start {bits0:.2f}); "
            f"{(time.time() - ts) / 60:.1f} min")
        refresh(force=True)
        if args.hours is not None and time.time() - began > args.hours * 3600:
            log(f"stopping after step {step}: past --hours {args.hours:g}")
            break
    refresh(force=True)
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def pieces(n, K, size, device):
    """The (code, depth) pairs of n codes in batches of size: (codes [B], depths [B]) each."""
    flat = torch.arange(n * K, device=device)
    for s in range(0, n * K, size):
        f = flat[s:s + size]
        yield f // K, f % K


def plot(records: dict, shown: dict, path: str):
    fig = plt.figure(figsize=(16, 17))
    grid = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, 0.8))
    ax_d, ax_a = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_p, ax_k = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    ax_c, ax_l = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    cks = records["checkpoints"]
    de = records["disc_epochs"]
    if de:
        x = list(range(len(de)))
        ax_d.plot(x, [math.nan if r["train"] is None else r["train"] for r in de], color=COMPONENT_COLORS["train"],
                  linewidth=1.0, label="training")
        ax_d.plot(x, [r["loss"] for r in de], color=COMPONENT_COLORS["val"], linewidth=1.0,
                  label="held-out (mixed checkpoints)")
        for j, r in enumerate(de):
            if r["e"] == 0 and j:
                ax_d.axvline(j - 0.5, color=MUTED, linestyle=":", linewidth=0.8)
        ax_d.axhline(2 * LN2, color=MUTED, linestyle="--", linewidth=0.8, label="2 ln 2 (can't tell)")
        ax_d.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_d, "Discriminator loss by epoch (dotted: a new step)", "epoch", "loss")
    ds = records["disc_steps"]
    if ds:
        s = [r["step"] for r in ds]
        ax_a.plot(s, [r["acc0"][-1] for r in ds], color=COMPONENT_COLORS["test"], marker="o", markersize=3,
                  linewidth=1.0, label="full codes: the last step's discriminator on this step's prior")
        ax_a.plot(s, [r["acc"][-1] for r in ds], color=COMPONENT_COLORS["val"], marker="o", markersize=3,
                  linewidth=1.0, label="full codes: retrained")
        ax_a.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="can't tell")
        ax_a.legend(frameon=False, labelcolor=INK, fontsize=8, loc="lower left")
        st = records["steps"]
        if st:
            ax_b = ax_a.twinx()
            ax_b.plot([r["step"] for r in st], [r["bits"] for r in st], color=COMPONENT_COLORS["train"], marker="s",
                      markersize=3, linewidth=0.8)
            ax_b.set_ylabel("val bits per image (orange)", color=MUTED, fontsize=8)
        cmap = plt.get_cmap("viridis")
        for k, r in enumerate(ds):
            ax_c.plot(cks, r["acc"], color=cmap(k / max(1, len(ds) - 1)), linewidth=1.0,
                      label=f"step {r['step']}" if k in (0, len(ds) - 1) else None)
        ax_c.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8)
        ax_c.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_a, "Discriminator's held-out accuracy against each step's prior", "step", "")
    _style(ax_c, "Held-out accuracy by checkpoint (retrained discriminator)", "depth", "")
    bs = records["buffers"]
    if bs:
        x = list(range(len(bs)))
        ax_p.plot(x, [-r["logit"] for r in bs], color=COMPONENT_COLORS["test"], marker=".", linewidth=1.0,
                  label="-(discriminator's mean full-code logit on the buffer)")
        ax_p.plot(x, [r["loss"] for r in bs], color=COMPONENT_COLORS["val"], marker=".", linewidth=1.0,
                  label="E_q[softplus(r)] (the loss)")
        ax_k.plot(x, [r["kl"] for r in bs], color=COMPONENT_COLORS["train"], marker=".", linewidth=1.0,
                  label="KL(q || p), nats a code")
        ax_k.plot(x, [r["clip_frac"] * 10 for r in bs], color=COMPONENT_COLORS["val"], marker=".", linewidth=1.0,
                  label="PPO clip fraction x 10")
        for ax in (ax_p, ax_k):
            for j, r in enumerate(bs):
                if r["b"] == 1 and j:
                    ax.axvline(j - 0.5, color=MUTED, linestyle=":", linewidth=0.8)
            ax.legend(frameon=False, labelcolor=INK, fontsize=8)
        ax_l.plot(cks, bs[0]["logit_by_ck"], color=COMPONENT_COLORS["test"], linewidth=1.0, label="first buffer")
        ax_l.plot(cks, bs[-1]["logit_by_ck"], color=COMPONENT_COLORS["val"], linewidth=1.0, label="latest buffer")
        ax_l.axhline(0, color=MUTED, linestyle="--", linewidth=0.8)
        ax_l.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_p, "Prior's buffers (dotted: a new step)", "buffer", "nats")
    _style(ax_k, "Prior's distance from the step's start, and PPO clipping", "buffer", "")
    _style(ax_l, "Discriminator's mean logit on the prior's samples by checkpoint", "depth", "logit")
    ax = fig.add_subplot(grid[3, :])
    if "images" in shown:
        rows = [shown["images"].numpy(), shown["nearest"].numpy()]
        ax.imshow(_rows_grid(rows), interpolation="nearest")
        Hh = rows[0].shape[2]
        ax.set_yticks([r * (Hh + 4) + Hh / 2 for r in range(2)])
        ax.set_yticklabels(["samples, latest prior", "closest training image"], color=INK, fontsize=9)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"The prior's samples at step {shown.get('step', '?')}", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
