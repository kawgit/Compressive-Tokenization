"""A prior over a V-way tree's full codes trained as a GAN on whole codes (the user's spec of 11-18): every depth at
once, by REINFORCE, against a discriminator on the decoded images of the codes' prefixes (11-19: each token credited
by how its depth's prefixes changed in realness, not by the whole code's alone).

prior, discriminator = a train_remprior.py prior (--init; a likelihood-trained start: from a random one the
discriminator tells every sample apart and the rewards carry nothing), a fresh pixel-space discriminator conditioned on
depth (DepthPixelDisc: judge_prior.py's LatentDisc with each layer scaled and shifted by the depth's embedding), reading
the outer decoder's image of a code's reconstruction after its first c tokens, at checkpoints c = --prefix-every,
2 --prefix-every, ..., K (--prefix-every 0: the full code alone, as in 846c)

for each step (up to --steps):
  1. The discriminator (carried from step to step): --disc-fakes codes sampled from the prior (and --disc-held more,
     held out) against the tree's codes of the training images (val's held out), each example at a checkpoint drawn
     at random; binary cross-entropy, early-stopped on the held-out loss (--patience), its best epoch kept. Then its
     held-out accuracy at every checkpoint: where in the code the samples become tellable.
  2. The prior: next_prior, a copy, takes REINFORCE updates on codes x it samples itself (--update-codes an update,
     --updates an epoch). With p the frozen prior, l_c the discriminator's logit at checkpoint c (log p_data / p of
     the prefix, at an optimal discriminator), a = exp(l) p and trust' = a / (a + q) the optimal discriminator against
     next_prior's q, the loss is E_q[-log trust'(x)] = E_q[softplus(r_K)], r_c = log q(x_<c) - log p(x_<c) - l_c(x),
     whose gradient is E_q[sum_d (R_K - b_d) grad log q(x_d | x_<d)] with R_c = softplus(r_c) + sigmoid(r_c) (the
     spec's loss multiplied by q(x) as well: over V tokens that was the exact expectation; over whole codes the
     expectation is the sampling, and q(x) ~ e^-950 would leave no gradient). Token d's baseline is R at the last
     checkpoint c <= d (a function of the tokens before d: unbiased) and the batch's mean, so a deep token answers only
     for the realness its own stretch of the code gained or lost; --lam < 1 also mixes in the next checkpoint's R in
     place of R_K (lam R_K + (1 - lam) R_next: less variance, biased toward the greedy depth-by-depth signal).
     log q is the sum of the prior's token log probabilities, the soft assignment's draws shared by q and p (common
     random numbers, so that r is not noise at q = p). Epochs stop once KL(q || p) = E_q[log q - log p] passes
     --kl-max nats a code (p * D / (1 - D) is only the data's distribution near p, where the discriminator learned
     it) or after --max-prior-epochs. prior = next_prior.
  Steps stop once --step-patience steps have not lowered the discriminator's held-out accuracy on full codes, or past
  --hours.

run.log: a line per epoch of either network (the discriminator's training and held-out loss and accuracy; the
prior's loss E_q[softplus(r_K)], the discriminator's mean logit on its samples, KL(q || p), the rewards' spread, the
gradient norm, seconds by phase) and per step (accuracy by checkpoint, val bits of real codes' tokens under the prior,
the step's seconds). run.png (from the start, refreshed every 30 s or so): the discriminator's curves by epoch and the
prior's by update, accuracy and val bits by step, accuracy by checkpoint for each step, and the latest prior's samples
decoded above their closest training images. Kept: prior.pt (each step's, train_remprior.py's format: judge_prior.py
--prior), steps/sNN/prior.pt, disc.pt, samples.pt (real val codes and the held-out samples, float16: rejudge.py).

Run from the repo: python train_seqgan.py --init artifacts/<remprior run>/prior.pt --bf16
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
from dvae.remprior import RemPrior  # noqa: E402
from dvae.vprior import CandStore, CodeQA, NodeInputs  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import load_prior  # noqa: E402
from train_guide import augment  # noqa: E402

LN2 = math.log(2)


class DepthPixelDisc(nn.Module):
    """Real-or-sampled logit [B] for images [B, 3, h, w] of codes' prefixes at checkpoints j [B] (long): judge_prior.py's
    LatentDisc (3x3 convolutions, two halvings, a pooled linear head), each convolution's output scaled and shifted by
    the checkpoint's embedding (at first the identity)."""

    def __init__(self, J, channels=64, dropout=0.1, in_channels=3):
        super().__init__()
        c = channels
        shapes = [(in_channels, c, 1), (c, c, 1), (c, 2 * c, 2), (2 * c, 2 * c, 1), (2 * c, 4 * c, 2)]
        self.convs = nn.ModuleList(nn.Conv2d(i, o, 3, stride=s, padding=1) for i, o, s in shapes)
        self.emb = nn.Embedding(J, 64)
        films = [nn.Linear(64, 2 * o) for _, o, _ in shapes]
        for f in films:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)
        self.films = nn.ModuleList(films)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(4 * c, 1))

    def forward(self, x, j):
        e = self.emb(j)
        h = x
        for conv, film in zip(self.convs, self.films):
            scale, shift = film(e)[:, :, None, None].chunk(2, 1)
            h = F.silu(conv(h) * (1 + scale) + shift)
        return self.head(h)[:, 0]


class FiLMResBlock(nn.Module):
    """x + conv(SiLU(FiLM(GN(conv(SiLU(FiLM(GN(x)))))))): GroupNorm then a scale and shift from the depth's embedding
    (zero at first: the identity), as probe_plateau.py's resnet with depth conditioning."""

    def __init__(self, c, e=64):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        self.f1, self.f2 = nn.Linear(e, 2 * c), nn.Linear(e, 2 * c)
        for f in (self.f1, self.f2):
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)

    def forward(self, x, e):
        s1, b1 = self.f1(e)[:, :, None, None].chunk(2, 1)
        s2, b2 = self.f2(e)[:, :, None, None].chunk(2, 1)
        h = self.c1(F.silu(self.n1(x) * (1 + s1) + b1))
        return x + self.c2(F.silu(self.n2(h) * (1 + s2) + b2))


class DepthResDisc(nn.Module):
    """Real-or-sampled logit [B] for images [B, in_channels, h, w] at depths (or checkpoints) j [B] (long): a stem
    convolution, three residual blocks with GroupNorm (each conditioned on j's embedding) at widths c, 2c, 4c with two
    halvings between, then GroupNorm, a pooled linear head (zero at first: an untrained net says 0). 914: without
    normalisation every pixel discriminator sat near chance for a long while (the plateau); with it, it learns at once."""

    arch = "res"

    def __init__(self, J, channels=64, dropout=0.1, in_channels=3):
        super().__init__()
        c = channels
        self.emb = nn.Embedding(J, 64)
        self.stem = nn.Conv2d(in_channels, c, 3, padding=1)
        self.b1, self.b2, self.b3 = FiLMResBlock(c), FiLMResBlock(2 * c), FiLMResBlock(4 * c)
        self.d1 = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1)
        self.d2 = nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1)
        self.norm = nn.GroupNorm(8, 4 * c)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * c, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, j):
        e = self.emb(j)
        h = self.b1(self.stem(x), e)
        h = self.b2(self.d1(h), e)
        h = self.b3(self.d2(h), e)
        return self.head(self.drop(F.silu(self.norm(h)).mean((2, 3))))[:, 0]


class SiblingDisc(nn.Module):
    """A logit per child for a node's V children's images [n V, 3, h, w] (node-major) at depths j [n V]: each child
    seen beside its difference from its siblings' mean, scaled to unit rms per node (the V siblings decode to nearly
    the same image, so a net scoring each alone barely sees what tells them apart: 926/927's compaction students and
    912's pixel prior sat at their start). Only differences between siblings matter to a tilt over them."""

    arch = "sib"

    def __init__(self, J, channels=64, V=8):
        super().__init__()
        self.V = V
        self.net = DepthResDisc(J, channels, in_channels=6)

    def forward(self, x, j):
        g = x.view(-1, self.V, *x.shape[1:])
        diff = g - g.mean(1, keepdim=True)
        diff = diff / diff.square().mean((1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)
        return self.net(torch.cat([g, diff], 2).flatten(0, 1), j)


def make_disc(J, channels=64, arch="res", in_channels=3) -> nn.Module:
    """A discriminator by architecture name: res (DepthResDisc: every new run since 11-20), sib (SiblingDisc: scores a
    node's children together; inputs must come node-major, V at a time) or plain (DepthPixelDisc: the discriminators
    saved before, which carry no arch key)."""
    if arch == "sib":
        return SiblingDisc(J, channels)
    if arch == "res":
        return DepthResDisc(J, channels, in_channels=in_channels)
    assert arch == "plain", arch
    return DepthPixelDisc(J, channels, in_channels=in_channels)


def token_lp(net: RemPrior, x: NodeInputs, tok: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """The prior's calibrated log probability [B] of tokens tok [B] at nodes x, its soft assignment over the given
    draws eps [B, S, D] (standard normal) of the predicted Gaussian (rank 0); differentiable."""
    assert net.rank == 0 and x.parts is not None
    mu, logvar, _ = net.dist(x)
    with torch.autocast(mu.device.type, enabled=False):  # (squared distances: float32)
        Rs = mu.float()[:, None] + (0.5 * logvar.float()).exp()[:, None] * eps
        q = x.parts.float()
        d2 = q.square().sum(-1)[:, None] - 2 * torch.einsum("bsd,bvd->bsv", Rs, q)
        tau = (net.tau0[x.d] * net.log_tau[x.d].exp())[:, None, None]
        raw = (-d2 / tau).log_softmax(-1).logsumexp(1) - math.log(eps.shape[1])
        return net.calibrate(raw, x.d).gather(-1, tok[:, None])[:, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="the starting prior: a train_remprior.py prior.pt")
    p.add_argument("--depths", type=int, default=None, help="the codes' depths (default: the prior's run's)")
    p.add_argument("--prefix-every", type=int, default=8, help="the discriminator's checkpoints: every this many "
                   "depths, and the full code (0: the full code alone)")
    p.add_argument("--lam", type=float, default=1.0, help="1: each token's reward is the full code's, less the last "
                   "checkpoint's before it (unbiased); below 1, the next checkpoint's mixed in")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--step-patience", type=int, default=3)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--disc-fakes", type=int, default=10000, help="sampled codes the discriminator trains on, a step")
    p.add_argument("--disc-held", type=int, default=2000, help="more, held out (and val images as many)")
    p.add_argument("--train", type=int, default=None, help="real training images (default: all)")
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--disc-batch", type=int, default=256)
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--flip", action="store_true", help="the discriminator's images mirrored at random")
    p.add_argument("--shift", type=int, default=0, help="and shifted by up to this many pixels")
    p.add_argument("--patience", type=int, default=20, help="discriminator epochs without a better held-out loss")
    p.add_argument("--max-disc-epochs", type=int, default=300)
    p.add_argument("--min-disc-epochs", type=int, default=50, help="before patience applies (a fresh discriminator "
                   "sits at chance for a while before it breaks away: 846d's stopped there at epoch 26)")
    p.add_argument("--update-codes", type=int, default=500, help="codes sampled for each prior update")
    p.add_argument("--updates", type=int, default=4, help="prior updates an epoch")
    p.add_argument("--max-prior-epochs", type=int, default=10)
    p.add_argument("--kl-max", type=float, default=1.0, help="nats a code: next_prior's trust region around prior")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--draws", type=int, default=16, help="soft-assignment draws per node for log q and log p")
    p.add_argument("--sample-draws", type=int, default=64, help="draws per node for the token probabilities codes "
                   "are sampled with")
    p.add_argument("--node-batch", type=int, default=2048, help="nodes scored at once with a gradient")
    p.add_argument("--score-batch", type=int, default=8192, help="nodes scored at once without one")
    p.add_argument("--chunk", type=int, default=500, help="codes sampled at once")
    p.add_argument("--val-bits", type=int, default=500, help="val images whose tokens' bits under the prior are logged")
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
    log(f"=== train_seqgan.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    loaded, pargs = load_prior(args.init, device)
    assert isinstance(loaded, RemPrior) and loaded.soft, "--init: a soft RemPrior (train_remprior.py --token-weight)"
    prior: RemPrior = loaded
    tree = VTree(pargs["tree"], device, args.depths or pargs.get("depths"), node_batch=pargs.get("node_batch", 2048))
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    C, H, W = shape = tuple(lat["shape"])
    D = C * H * W
    every = args.prefix_every
    cks = sorted(set(list(range(every, K + 1, every)) if every > 0 else []) | {K})  # (the checkpoints, K last)
    J = len(cks)
    cpos = {c: j for j, c in enumerate(cks)}
    # (token d's block: the checkpoints at or before d, i.e. its baseline's index + 1; its next checkpoint's index)
    blk = torch.tensor([sum(c <= d for c in cks) for d in range(K)], device=device)
    log(f"prior {args.init} ({sum(q.numel() for q in prior.parameters()):,} parameters); tree {pargs['tree']}, {K} "
        f"depths, V = {V}; latents {shape}; {J} checkpoints ({cks[:3]} ... {cks[-1]}), lam {args.lam:g}")

    @torch.no_grad()
    def decode(z):
        """Codes' latents [n, D] -> images [n, 3, h, w] in [0, 1] (float16, on the device)."""
        mean = lat["mean"].to(device)[None, :, None, None]
        std = lat["std"].to(device)[None, :, None, None]
        qa.model.decoder.eval()
        outs = [qa.model.decoder(z[i:i + 1000].float().view(-1, C, H, W) / lat["scale"] * std + mean).clamp(0, 1)
                for i in range(0, len(z), 1000)]
        return torch.cat(outs).half()

    @torch.no_grad()
    def prefixes(X):
        """Images' latents [n, D] -> their codes' reconstructions at every checkpoint [n, J, D] (float16)."""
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
    vstore = CandStore(args.val_bits, K, V, D, device, tree.mean, parts=True)
    for s in range(0, args.val_bits, args.chunk):
        rows = torch.arange(s, min(s + args.chunk, args.val_bits), device=device)
        tree.code(Xva[rows], K, visit=vstore.writer(rows))
    log(f"real: {len(real_tr)} training and {len(real_va)} val images coded to {J} checkpoints "
        f"({(real_tr.numel() + real_va.numel()) * 2 / 2**30:.1f} GiB), {args.val_bits} val images' codes stored; "
        f"{time.time() - t0:.0f}s")

    disc = DepthPixelDisc(J, args.disc_channels).to(device)
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    hgen = torch.Generator(device).manual_seed(args.seed + 2)
    held_jr = torch.randint(0, J, (len(real_va),), device=device, generator=hgen)  # (the held-out examples' checkpoints)
    held_jf = torch.randint(0, J, (args.disc_held,), device=device, generator=hgen)

    @torch.no_grad()
    def sample(net: RemPrior, n: int, keep: bool = True) -> tuple[CandStore | None, torch.Tensor]:
        """n codes sampled from net, a token at a time: a store of all their nodes (for scoring; keep, else each
        chunk's own while it is sampled: about 4.7 MB a code) and their reconstructions at every checkpoint [n, J, D]
        (float16; the running sum of the cells' predicted means taken, as the tree's own codes are)."""
        kept = CandStore(n, K, V, D, device, tree.mean, parts=True) if keep else None
        pre = torch.zeros(n, J, D, dtype=torch.float16, device=device)
        saved = net.samples
        net.samples = args.sample_draws
        net.eval()
        for s in range(0, n, args.chunk):
            m = min(args.chunk, n - s)
            store = kept if kept is not None else CandStore(m, K, V, D, device, tree.mean, parts=True)
            rows = torch.arange(s, s + m, device=device) if kept is not None else torch.arange(m, device=device)
            put = store.writer(rows)
            running = tree.mean.float().expand(m, -1).clone()
            ar = torch.arange(m, device=device)

            def choose(d, cands, shares, parts, rows=rows, put=put, m=m, store=store, running=running, ar=ar, s=s):
                dd = torch.full((m,), d, dtype=torch.long, device=device)
                with amp():
                    lp = net(store.inputs(rows, dd, net.window, cands.float(), parts.float())).float()
                token = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
                put(d, cands, token, shares, parts)
                running.add_(cands.float()[ar, token])
                if d + 1 in cpos:
                    pre[s:s + m, cpos[d + 1]] = running.half()
                return token
            _, z = tree.sample(m, choose, K)
            gap = (z - pre[s:s + m, J - 1].float()).abs().max().item()
            if s == 0:
                log.detail(f"    sampled codes' running sums off the tree's codes by {gap:.3g} at most")
            assert gap < 0.1, f"the running sum strayed from the tree's sampled code by {gap:.3g}"
        net.samples = saved
        return kept, pre

    def pieces(n, size):
        """The (code, depth) pairs of n codes in node batches of size: (codes [B], depths [B]) each."""
        flat = torch.arange(n * K, device=device)
        for s in range(0, n * K, size):
            f = flat[s:s + size]
            yield f // K, f % K

    def token_lps(nets: list[RemPrior], store: CandStore, n: int, seed: int, weights: torch.Tensor | None = None):
        """Each code's token log probabilities [n, K] under each of nets (no gradient), or with weights [n, K] the
        gradient of sum weights * log q into nets[0]; each node batch's draws from a generator seeded by seed and its
        index, so that every net (and a second pass) sees the same draws (each node's drawn from its own generator
        state: one per node batch of the gradient's size, so that both batch sizes draw alike)."""
        mats = [torch.zeros(n, K, device=device) for _ in nets]
        size = args.node_batch if weights is not None else args.score_batch
        size = max(args.node_batch, size // args.node_batch * args.node_batch)
        for i, d in pieces(n, size):
            parts_ = []
            for j in range(0, len(i), args.node_batch):
                g = torch.Generator(device).manual_seed(seed * 1_000_003 + (i[0].item() * K + d[0].item() + j)
                                                        // args.node_batch)
                parts_.append(torch.randn(min(args.node_batch, len(i) - j), args.draws, D, device=device, generator=g))
            eps = torch.cat(parts_)
            x = store.inputs(i, d, prior.window)
            tok = store.tok[i, d].long()
            for k, net in enumerate(nets):
                if weights is None:
                    with torch.no_grad(), amp():
                        lq = token_lp(net, x, tok, eps)
                    mats[k][i, d] = lq.float()
                else:
                    with amp():
                        lq = token_lp(net, x, tok, eps)
                    (weights[i, d] * lq.float()).sum().backward()
                    mats[k][i, d] = lq.detach().float()
        return mats

    @torch.no_grad()
    def disc_logit(pre, j):
        """The discriminator's logits [n] for reconstructions pre [n, D] at checkpoints j [n]."""
        disc.eval()
        return torch.cat([disc(decode(pre[i:i + 1000]).float(), j[i:i + 1000]) for i in range(0, len(pre), 1000)])

    @torch.no_grad()
    def all_logits(pre):
        """[n, J]: every checkpoint's logit for reconstructions pre [n, J, D]."""
        n = len(pre)
        js = torch.arange(J, device=device).repeat(n)
        return disc_logit(pre.reshape(n * J, D), js).view(n, J)

    @torch.no_grad()
    def val_bits(net):
        return -token_lps([net], vstore, args.val_bits, 999)[0].sum(1).mean().item() / LN2

    records: dict = dict(args=vars(args), K=K, V=V, checkpoints=cks, steps=[], disc_steps=[], disc_epochs=[],
                         prior_epochs=[], prior_updates=[])
    shown: dict = {}
    last_plot = [0.0]

    def refresh(force=False):
        """records.json and run.png, at most every 30 s unless forced."""
        if force or time.time() - last_plot[0] >= 30:
            last_plot[0] = time.time()
            save()

    def save():
        with open(os.path.join(out, "records.json.tmp"), "w") as f:
            json.dump(records, f)
        os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
        plot(records, shown, os.path.join(out, "run.png"))

    def save_prior(net, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(config=net.config, state_dict=net.state_dict(), args=pargs, seqgan=vars(args)), path)

    bits0 = val_bits(prior)
    records["bits0"] = bits0
    refresh(force=True)
    log(f"start: val bits per image of real codes' tokens under the prior {bits0:.2f}")
    best_acc, best_step = float("inf"), -1
    for step in range(args.steps):
        ts = time.time()
        # 1. the discriminator against the prior's samples
        _, fpre = sample(prior, args.disc_fakes + args.disc_held, keep=False)
        fk, fh = fpre[:args.disc_fakes], fpre[args.disc_fakes:]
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
            """Held-out accuracy at every checkpoint [J] (all held-out examples at each)."""
            lr_, lf_ = all_logits(real_va), all_logits(fh)
            return (0.5 * ((lr_ > 0).float().mean(0) + (lf_ < 0).float().mean(0))).tolist()

        h0 = held_out()
        acc0 = by_checkpoint()
        dbest = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)
        records["disc_epochs"].append(dict(step=step, e=0, train=None, **h0))
        log(f"step {step}: {len(fpre)} codes sampled from the prior in {t_sample:.0f}s; the discriminator before "
            f"training: held-out loss {h0['loss']:.4f}, accuracy {h0['acc'] * 100:.1f}% (full codes "
            f"{acc0[-1] * 100:.1f}%)")
        e = 0
        for e in range(1, args.max_disc_epochs + 1):
            te = time.time()
            disc.train()
            order = torch.randperm(len(fk), device=device)
            tl, nb = 0.0, 0
            for s in range(0, len(order), args.disc_batch):
                fi = order[s:s + args.disc_batch]
                ri = torch.randint(0, len(real_tr), (len(fi),), device=device)
                jr = torch.randint(0, J, (len(ri),), device=device)
                jf = torch.randint(0, J, (len(fi),), device=device)
                x = augment(decode(torch.cat([real_tr[ri, jr], fk[fi, jf]])).float(), args.flip, args.shift)
                y = torch.cat([torch.ones(len(ri)), torch.zeros(len(fi))]).to(device)
                loss = F.binary_cross_entropy_with_logits(disc(x, torch.cat([jr, jf])), y) * 2
                dopt.zero_grad(set_to_none=True)
                loss.backward()
                dopt.step()
                tl, nb = tl + loss.item(), nb + 1
            h = held_out()
            better = h["loss"] < dbest[0]
            if better:
                dbest = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
            records["disc_epochs"].append(dict(step=step, e=e, train=tl / nb, **h))
            log(f"  step {step} discriminator epoch {e}: train loss {tl / nb:.4f}, held-out {h['loss']:.4f}"
                f"{' *' if better else '  '} accuracy {h['acc'] * 100:.1f}%, mean logit real {h['logit_real']:.2f} "
                f"fake {h['logit_fake']:.2f} ({time.time() - te:.1f}s)")
            refresh()
            if e - dbest[1] >= args.patience and e >= args.min_disc_epochs:
                break
        disc.load_state_dict(dbest[2])
        dh = dbest[3]
        acc = by_checkpoint()
        dh = dict(dh, full_acc=acc[-1])
        show = [j for j in range(J) if cks[j] % max(1, K // 8) == 0 or j == J - 1]
        log(f"step {step}: discriminator held-out loss {h0['loss']:.4f} -> {dh['loss']:.4f} (2 ln 2 = {2 * LN2:.4f}), "
            f"accuracy {h0['acc'] * 100:.1f}% -> {dh['acc'] * 100:.1f}% (epoch {dbest[1]} of {e}); by checkpoint "
            + ", ".join(f"{cks[j]}: {acc[j] * 100:.1f}%" for j in show))
        records["disc_steps"].append(dict(step=step, acc=acc, acc0=acc0))
        refresh(force=True)
        if acc[-1] < best_acc - 1e-3:
            best_acc, best_step = acc[-1], step
        # the prior's step's samples (held out from the discriminator), for rejudge.py and the plot
        torch.save(dict(shape=list(shape), real=real_va[:, J - 1].cpu(), **{f"s{step}": fh[:, J - 1].cpu()}),
                   os.path.join(out, "samples.pt"))
        if step - best_step >= args.step_patience:
            log(f"step {step}: {args.step_patience} steps without a lower full-code accuracy than step "
                f"{best_step}'s {best_acc * 100:.1f}%: done")
            records["steps"].append(dict(step=step, disc=dh, disc0=h0, acc=acc, acc0=acc0, bits=val_bits(prior),
                                         done=True))
            save()
            break

        # 2. the prior by REINFORCE against this discriminator
        nxt = copy.deepcopy(prior)
        nxt.train()
        popt = torch.optim.AdamW(nxt.parameters(), lr=args.lr, weight_decay=0.0)
        kl = 0.0
        e = 0
        for e in range(1, args.max_prior_epochs + 1):
            te = time.time()
            stats: dict = dict(loss=0.0, logit=0.0, kl=0.0, reward=0.0, reward_sd=0.0, gnorm=0.0, sample=0.0,
                               score=0.0, grad=0.0)
            for u in range(args.updates):
                t1 = time.time()
                store, pre = sample(nxt, args.update_codes)
                assert store is not None
                sync()
                t2 = time.time()
                ell = all_logits(pre)  # [n, J]
                seed = (step * 1000 + e) * 100 + u
                lq, lp = token_lps([nxt, prior], store, args.update_codes, seed)
                ck = torch.tensor(cks, device=device) - 1
                r = lq.cumsum(1)[:, ck] - lp.cumsum(1)[:, ck] - ell  # [n, J]
                R = F.softplus(r) + torch.sigmoid(r)
                Rb = torch.cat([torch.full_like(R[:, :1], LN2 + 0.5), R], 1)  # (R before any token: r = 0)
                cost = args.lam * R[:, -1:] + (1 - args.lam) * R[:, blk.clamp_max(J - 1)] - Rb[:, blk]  # [n, K]
                w = (cost - cost.mean(0)) / args.update_codes
                sync()
                t3 = time.time()
                popt.zero_grad(set_to_none=True)
                lq2 = token_lps([nxt], store, args.update_codes, seed, weights=w)[0]
                gn = torch.nn.utils.clip_grad_norm_(nxt.parameters(), 1.0)
                popt.step()
                sync()
                t4 = time.time()
                loss = F.softplus(r[:, -1]).mean()
                klu = (lq.sum(1) - lp.sum(1)).mean()
                for k, v in (("loss", loss), ("logit", ell[:, -1].mean()), ("kl", klu), ("reward", R[:, -1].mean()),
                             ("reward_sd", R[:, -1].std()), ("gnorm", gn)):
                    stats[k] += v.item() / args.updates
                stats["sample"] += t2 - t1
                stats["score"] += t3 - t2
                stats["grad"] += t4 - t3
                records["prior_updates"].append(dict(
                    step=step, e=e, u=u, loss=loss.item(), logit=ell[:, -1].mean().item(), kl=klu.item(),
                    reward_sd=R[:, -1].std().item(), credit_sd=(cost - cost.mean(0)).std().item(), gnorm=gn.item(),
                    logit_by_ck=ell.mean(0).tolist()))
                refresh()
                log.detail(f"    step {step} prior epoch {e} update {u}: loss {loss.item():.4f}, KL {klu.item():.3f}, "
                           f"grad norm {gn.item():.3g}; full-code rewards' sd {R[:, -1].std().item():.3f}, tokens' "
                           f"credits' sd {(cost - cost.mean(0)).std().item():.3f}; the gradient pass's log q off the "
                           f"scoring pass's by {(lq2 - lq).abs().max().item():.3g} at most (the same draws)")
            kl = stats["kl"]
            records["prior_epochs"].append(dict(step=step, e=e, **stats))
            log(f"  step {step} prior epoch {e}: loss E_q[softplus(r)] {stats['loss']:.4f}, discriminator's mean logit "
                f"on its samples {stats['logit']:.3f}, KL(q || p) {kl:.3f} nats a code, reward {stats['reward']:.3f} "
                f"(sd {stats['reward_sd']:.3f}), grad norm {stats['gnorm']:.3g}; {stats['sample']:.0f}s sampling, "
                f"{stats['score']:.0f}s scoring, {stats['grad']:.0f}s gradients ({time.time() - te:.0f}s)")
            if kl > args.kl_max:
                break
        prior = nxt
        prior.eval()
        bits = val_bits(prior)
        save_prior(prior, os.path.join(out, "prior.pt"))
        save_prior(prior, os.path.join(out, "steps", f"s{step:02d}", "prior.pt"))
        torch.save(dict(state_dict=disc.state_dict(), checkpoints=cks, args=vars(args)), os.path.join(out, "disc.pt"))
        records["steps"].append(dict(step=step, disc=dh, disc0=h0, acc=acc, acc0=acc0, disc_epochs=(dbest[1], e),
                                     prior_epochs=e, kl=kl, bits=bits, seconds=time.time() - ts,
                                     hours=(time.time() - began) / 3600))
        log(f"step {step}: prior {e} epochs, KL(q || p) {kl:.3f}; val bits per image {bits:.2f} (start {bits0:.2f}); "
            f"{(time.time() - ts) / 60:.1f} min")
        save()
        if args.hours is not None and time.time() - began > args.hours * 3600:
            log(f"stopping after step {step}: past --hours {args.hours:g}")
            break
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def plot(records: dict, shown: dict, path: str):
    fig = plt.figure(figsize=(16, 17))
    grid = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, 0.8))
    ax_d, ax_a = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_p, ax_k = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    ax_c, ax_l = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    cks = records.get("checkpoints", [records["K"]])
    de = records["disc_epochs"]
    if de:
        x = list(range(len(de)))
        ax_d.plot(x, [math.nan if r["train"] is None else r["train"] for r in de], color=COMPONENT_COLORS["train"],
                  linewidth=1.0, marker=".", markersize=3, label="training")
        ax_d.plot(x, [r["loss"] for r in de], color=COMPONENT_COLORS["val"], linewidth=1.0, marker=".", markersize=3,
                  label="held-out (mixed checkpoints)")
        for j, r in enumerate(de):
            if r["e"] == 0 and j:
                ax_d.axvline(j - 0.5, color=MUTED, linestyle=":", linewidth=0.8)
        ax_d.axhline(2 * LN2, color=MUTED, linestyle="--", linewidth=0.8, label="2 ln 2 (can't tell)")
        ax_d.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_d, "Discriminator loss by epoch (dotted: a new step)", "epoch", "loss")
    st = records["steps"]
    if st:
        s = [r["step"] for r in st]
        ax_a.plot(s, [r["acc0"][-1] for r in st], color=COMPONENT_COLORS["test"], marker="o", markersize=3,
                  linewidth=1.0, label="full codes, before training (the last step's discriminator)")
        ax_a.plot(s, [r["acc"][-1] for r in st], color=COMPONENT_COLORS["val"], marker="o", markersize=3,
                  linewidth=1.0, label="full codes, after (its best epoch)")
        ax_a.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="can't tell")
        ax_a.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
        ax_b = ax_a.twinx()
        ax_b.plot(s, [r["bits"] for r in st], color=COMPONENT_COLORS["train"], marker="s", markersize=3, linewidth=0.8)
        ax_b.set_ylabel("val bits per image (orange)", color=MUTED, fontsize=8)
    ds = records.get("disc_steps", st)
    if ds:
        cmap = plt.get_cmap("viridis")
        for k, r in enumerate(ds):
            ax_c.plot(cks, r["acc"], color=cmap(k / max(1, len(ds) - 1)), linewidth=1.0, marker=".", markersize=3,
                      label=f"step {r['step']}" if k in (0, len(ds) - 1) else None)
        ax_c.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8)
        ax_c.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_a, "Discriminator's held-out accuracy against each step's prior", "step", "")
    _style(ax_c, "Held-out accuracy by checkpoint: where the samples become tellable", "depth", "")
    pe = records["prior_updates"]
    if pe:
        x = list(range(len(pe)))
        ax_p.plot(x, [r["loss"] for r in pe], color=COMPONENT_COLORS["val"], marker=".", markersize=3, linewidth=1.0,
                  label="E_q[softplus(r)] (the loss)")
        ax_p.plot(x, [-r["logit"] for r in pe], color=COMPONENT_COLORS["test"], marker=".", markersize=3,
                  linewidth=1.0, label="-(discriminator's mean full-code logit on the samples)")
        ax_k.plot(x, [r["kl"] for r in pe], color=COMPONENT_COLORS["train"], marker=".", markersize=3, linewidth=1.0,
                  label="KL(q || p), nats a code")
        ax_k.plot(x, [r["reward_sd"] for r in pe], color=COMPONENT_COLORS["test"], marker=".", markersize=3,
                  linewidth=1.0, label="full-code rewards' sd")
        ax_k.plot(x, [r.get("credit_sd", math.nan) for r in pe], color=COMPONENT_COLORS["val"], marker=".",
                  markersize=3, linewidth=1.0, label="tokens' credits' sd (after baselines)")
        for ax in (ax_p, ax_k):
            for j, r in enumerate(pe):
                if r["e"] == 1 and r["u"] == 0 and j:
                    ax.axvline(j - 0.5, color=MUTED, linestyle=":", linewidth=0.8)
            ax.legend(frameon=False, labelcolor=INK, fontsize=8)
        if "logit_by_ck" in pe[-1]:
            ax_l.plot(cks, pe[0]["logit_by_ck"], color=COMPONENT_COLORS["test"], linewidth=1.0, label="first update")
            ax_l.plot(cks, pe[-1]["logit_by_ck"], color=COMPONENT_COLORS["val"], linewidth=1.0, label="latest update")
            ax_l.axhline(0, color=MUTED, linestyle="--", linewidth=0.8)
            ax_l.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_p, "Prior's REINFORCE updates (dotted: a new step)", "update", "nats")
    _style(ax_k, "Prior's distance from the step's start, and the rewards' spread", "update", "nats")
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
