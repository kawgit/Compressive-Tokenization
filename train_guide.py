"""Discriminator guidance for a frozen prior over a V-way tree's codes (a train_remprior.py prior.pt): a
discriminator learns to tell real code prefixes from the prior's own, and sampling adds its logit to the prior's.

Why it works: an optimal discriminator's logit at a node is log p_real / p_prior of the node's prefix, and a parent's
ratio is shared by its V children, so p_real(child | parent) = softmax over the children of (log q + logit): the
corrected sampler draws each token from log_softmax(log q + w logit) (w = 1 exact for an optimal discriminator; other
w scored too). No policy gradient and no retraining of the prior: the discriminator trains alone, early-stopped.

The discriminator (dvae/remprior.py's RemDisc) reads each child as the prior does (its mean and recent deltas, a
conv net conditioned on depth). Real examples: (parent, real child) at random depths of real training codes (replayed
through the tree into a rotating buffer). Fake: parents of codes the prior sampled itself, every child weighted by the
prior's probability of it, so the fakes are distributed as the prior samples them. Loss: -log D(real child) - sum_c
q(c | parent) log(1 - D(child c)); both buffers rotate each epoch; early stopping on the held-out loss (val images'
codes against codes sampled once), logged every epoch.

Scores, for the prior and each corrected sampler (--weights): val bits per image (exact: normalized over the V
children), a fresh full-sample judge (judge_prior.py's: a conv net on the codes' full-depth means, trained by
cross-entropy on real val codes against --judge-n samples, early-stopped; its held-out log trust in the samples, -ln 2
when it cannot tell, and accuracy) and decoded samples beside each one's closest training image (with the median
distance to it beside val images' own: a copy of a training image would be much nearer).

What the run keeps (artifacts/<job>/): run.log, run.full.log, records.json, run.png, disc.pt, samples.pt (the
judged codes, real and each w's, float16: rejudge.py).

Run from the repo: python train_guide.py --base artifacts/<train_remprior job>/prior.pt --bf16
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
from dvae.remprior import RemDisc  # noqa: E402
from dvae.vprior import CandStore, CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import GlobalDisc, LatentDisc, ResDisc, load_prior  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="the prior's prior.pt (train_remprior.py)")
    p.add_argument("--tree", default=None, help="(default: the prior's run's)")
    p.add_argument("--depths", type=int, default=None, help="(default: the prior's run's)")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--batch", type=int, default=128, help="real parents and fake parents per batch")
    p.add_argument("--steps", type=int, default=500, help="batches per epoch")
    p.add_argument("--buffer", type=int, default=1500, help="real training codes")
    p.add_argument("--rotate", type=int, default=150)
    p.add_argument("--fake", type=int, default=1500, help="the prior's sampled codes")
    p.add_argument("--fake-rotate", type=int, default=150)
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--fake-val", type=int, default=500)
    p.add_argument("--flip", action="store_true", help="the training pool also holds the mirrored training images")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=120.0, help="the discriminator's training")
    p.add_argument("--weights", default="0.5,1,1.5", help="the correction's weights w")
    p.add_argument("--judge-n", type=int, default=2000, help="real and sampled codes each for the fresh judge")
    p.add_argument("--judge-patience", type=int, default=20)
    p.add_argument("--chunk", type=int, default=250, help="codes replayed or sampled at once")
    p.add_argument("--node-batch", type=int, default=2048)
    p.add_argument("--bf16", action="store_true", help="bfloat16 autocast (not on V100s)")
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--progress-every", type=int, default=100)
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out, exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_guide.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()
    weights = [float(w) for w in args.weights.split(",")]

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    base, pargs = load_prior(args.base, device)
    for q in base.parameters():
        q.requires_grad_(False)
    W = getattr(base, "window")
    tree = VTree(args.tree or pargs["tree"], device, args.depths or pargs.get("depths"), node_batch=args.node_batch)
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    shape = tuple(lat["shape"])
    D = lat["train"][0].numel()
    pool = lat["train"].flatten(1)
    if args.flip:
        from train_remprior import flipped_latents
        pool = torch.cat([pool, flipped_latents(qa, lat, args.data_root, device, log)])
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed + 2))
    drawn = [0]

    def take(n):
        idx = order[(drawn[0] + torch.arange(n)) % len(pool)]
        drawn[0] += n
        return idx

    def fill(store, rows, Z, label):
        t0 = time.time()
        for i in range(0, len(rows), args.chunk):
            Zi = Z[i:i + args.chunk].to(device).float()
            tree.code(Zi, K, visit=store.writer(rows[i:i + args.chunk]))
            done = min(i + args.chunk, len(rows))
            log.detail(f"    {label}: replayed {done} of {len(rows)}; "
                       f"{(len(rows) - done) * (time.time() - t0) / done:.0f}s left")
        return time.time() - t0

    def disc_children_fn(disc, w):
        """The correction to add to the prior's log probabilities at sampling nodes x: w times the logits."""
        def corr(x):
            if disc is None or w == 0:
                return 0.0
            with amp():
                return w * disc(x).float()
        return corr

    @torch.no_grad()
    def sample(store, logq, rows, corr, label, seed):
        """Codes sampled into store's rows (their log probabilities in logq, if given) from log_softmax(the
        prior's + corr(x)); their full-depth means [len(rows), D] (on the device)."""
        gen = torch.Generator(device).manual_seed(seed)
        t0 = time.time()
        zs = []
        for s in range(0, len(rows), args.chunk):
            r = rows[s:s + args.chunk]
            put = store.writer(r)

            def choose(d, cands, shares, parts, r=r, put=put):
                dd = torch.full((len(r),), d, dtype=torch.long, device=device)
                x = store.inputs(r, dd, W, cands.float(), parts.float())
                with amp():
                    lp = base(x).float()
                lp = (lp + corr(x)).log_softmax(-1)
                token = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
                put(d, cands, token, shares, parts)
                if logq is not None:
                    logq[r, d] = lp.half()
                return token
            _, z = tree.sample(len(r), choose, K)
            zs.append(z)
            done = min(s + args.chunk, len(rows))
            log.detail(f"    {label}: sampled {done} of {len(rows)}; "
                       f"{(len(rows) - done) * (time.time() - t0) / done:.0f}s left")
        return torch.cat(zs)

    def pairs(n, per):
        imgs = max(1, per // K)
        for s in range(0, n, imgs):
            r = torch.arange(s, min(s + imgs, n), device=device)
            yield r.repeat_interleave(K), torch.arange(K, device=device).repeat(len(r))

    # real codes: a rotating training buffer, val (with the prior's log probabilities at every node, once)
    buf = CandStore(args.buffer, K, V, D, device, tree.mean)
    fill(buf, torch.arange(args.buffer, device=device), pool[take(args.buffer)], "buffer")
    val = CandStore(args.val, K, V, D, device, tree.mean, parts=True)
    fill(val, torch.arange(args.val, device=device), lat["val"][:args.val].flatten(1), "val")
    val_lp = torch.zeros(args.val, K, V, dtype=torch.float16, device=device)
    with torch.no_grad():
        for i, d in pairs(args.val, 512):
            with amp():
                val_lp[i, d] = base(val.inputs(i, d, W)).float().half()
    val.part = val.pscale = None  # (only the prior read them)
    base_bits = -val_lp.float().gather(-1, val.tok.long()[..., None]).sum().item() / args.val / LN2
    log(f"real: {args.buffer} training and {args.val} val codes replayed; the prior's val bits per image "
        f"{base_bits:.2f} (uniform {K * math.log2(V):.0f})")

    # fake codes: sampled from the prior, their log probabilities kept
    fakes = CandStore(args.fake, K, V, D, device, tree.mean)
    fake_lq = torch.zeros(args.fake, K, V, dtype=torch.float16, device=device)
    fval = CandStore(args.fake_val, K, V, D, device, tree.mean)
    fval_lq = torch.zeros(args.fake_val, K, V, dtype=torch.float16, device=device)
    t0 = time.time()
    sample(fakes, fake_lq, torch.arange(args.fake, device=device), disc_children_fn(None, 0), "fake", args.seed + 10)
    sample(fval, fval_lq, torch.arange(args.fake_val, device=device), disc_children_fn(None, 0), "fake val",
           args.seed + 11)
    log(f"fake: {args.fake} + {args.fake_val} codes sampled from the prior in {time.time() - t0:.0f}s; GPU "
        f"{torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0:.1f} GiB at peak")

    disc = RemDisc(K, V, shape, args.channels, args.blocks, W).to(device)
    disc.set_scales(getattr(base, "scale")[:K])
    log(f"discriminator: {sum(q.numel() for q in disc.parameters()) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def losses(real, ri, rd, fake, flq, fi, fd):
        with amp():
            lt = disc(real.inputs(ri, rd, W), real.tok[ri, rd].long()).float()[:, 0]
            lf = disc(fake.inputs(fi, fd, W)).float()
        qf = flq[fi, fd].float().exp()
        return F.softplus(-lt), (qf * F.softplus(lf)).sum(-1), lt, lf, qf

    @torch.no_grad()
    def held_out():
        disc.eval()
        n = min(args.val, args.fake_val)
        tot = trust = acc = 0.0
        count = 0
        for i, d in pairs(n, 512):
            a, b, lt, lf, qf = losses(val, i, d, fval, fval_lq, i, d)
            tot += (a + b).sum().item()
            trust += (qf * F.logsigmoid(lf)).sum().item()
            right_r = (lt > 0).float() + 0.5 * (lt == 0).float()  # (a tie: half right)
            right_f = (qf * ((lf < 0).float() + 0.5 * (lf == 0).float())).sum(-1)
            acc += 0.5 * (right_r + right_f).sum().item()
            count += len(i)
        disc.train()
        return dict(loss=tot / count, log_trust=trust / count, acc=acc / count)

    records: dict = dict(args=vars(args), K=K, V=V, base_bits=base_bits, disc=[], final={})
    samples: dict = dict(recon=qa.recon)

    def save():
        with open(os.path.join(out, "records.json.tmp"), "w") as f:
            json.dump(records, f)
        os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
        plot(records, samples, os.path.join(out, "run.png"))

    h0 = held_out()
    best = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)  # (the untrained one, kept if none does better)
    log(f"untrained: held-out loss {h0['loss']:.4f} (2 ln 2 = {2 * LN2:.4f})")
    oldest = f_oldest = 0
    t_phase = time.time()
    for e in range(1, args.max_epochs + 1):
        t0 = time.time()
        if e > 1:
            if args.rotate:
                rows = (oldest + torch.arange(args.rotate, device=device)) % args.buffer
                oldest = (oldest + args.rotate) % args.buffer
                fill(buf, rows, pool[take(args.rotate)], "rotation")
            if args.fake_rotate:
                rows = (f_oldest + torch.arange(args.fake_rotate, device=device)) % args.fake
                f_oldest = (f_oldest + args.fake_rotate) % args.fake
                sample(fakes, fake_lq, rows, disc_children_fn(None, 0), "fake rotation", args.seed + 100 + e)
        t1 = time.time()
        total = 0.0
        for b in range(args.steps):
            ri, fi = (torch.randint(0, n, (args.batch,), device=device) for n in (args.buffer, args.fake))
            rd, fd = (torch.randint(0, K, (args.batch,), device=device) for _ in range(2))
            a, bb, *_ = losses(buf, ri, rd, fakes, fake_lq, fi, fd)
            loss = a.mean() + bb.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt.step()
            total += loss.item()
            if (b + 1) % args.progress_every == 0:
                rate = (b + 1) / (time.time() - t1)
                log.detail(f"    epoch {e}: batch {b + 1} of {args.steps}; train loss {total / (b + 1):.4f}; "
                           f"{rate:.1f} batches/s, {(args.steps - b - 1) / rate:.0f}s left")
        h = held_out()
        if h["loss"] < best[0]:
            best = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
        records["disc"].append(dict(epoch=e, train=total / args.steps, **h, seconds=time.time() - t0,
                                    hours=(time.time() - began) / 3600))
        log(f"epoch {e}: held-out loss {h['loss']:.4f} (2 ln 2 = {2 * LN2:.4f}), log trust in the prior's children "
            f"{h['log_trust']:.4f} (-ln 2 = {-LN2:.4f}), accuracy {h['acc'] * 100:.1f}%; train loss "
            f"{total / args.steps:.4f}; best epoch {best[1]}; {time.time() - t0:.0f}s (train {time.time() - t1:.0f})")
        save()
        if e - best[1] >= args.patience:
            break
        if time.time() - t_phase > 60 * args.max_minutes:
            log(f"stopping: {args.max_minutes:g} minutes have passed")
            break
    disc.load_state_dict(best[2])
    disc.eval()
    for q in disc.parameters():
        q.requires_grad_(False)
    torch.save(dict(config=disc.config, state_dict=disc.state_dict(), epoch=best[1], args=vars(args)),
               os.path.join(out, "disc.pt"))
    records["final"]["disc"] = dict(epoch=best[1], **best[3])
    log(f"kept the discriminator of epoch {best[1]}: held-out loss {best[3]['loss']:.4f}, log trust "
        f"{best[3]['log_trust']:.4f}, accuracy {best[3]['acc'] * 100:.1f}%")
    del fakes, fake_lq, buf

    # scores: the prior (w = 0) and each corrected sampler
    real_z = []
    Zv = lat["val"][:args.judge_n].float().flatten(1)
    for i in range(0, len(Zv), args.chunk):
        X = Zv[i:i + args.chunk].to(device)
        g, _ = tree.code(X, K)
        real_z.append(X - g.R)
    real = torch.cat(real_z)
    codes = dict(shape=list(shape), real=real.half().cpu())  # (samples.pt: rejudge.py re-scores them)
    for w in [0.0] + weights:
        corr = disc_children_fn(disc, w)
        with torch.no_grad():
            tot = 0.0
            for i, d in pairs(args.val, 512):
                lp = val_lp[i, d].float() + (corr(val.inputs(i, d, W)) if w else 0.0)
                tot -= lp.log_softmax(-1).gather(-1, val.tok[i, d].long()[:, None]).sum().item()
            bits = tot / args.val / LN2
        st = CandStore(args.chunk, K, V, D, device, tree.mean)
        z = torch.cat([sample(st, None, torch.arange(len(r), device=device), corr, f"judge samples w {w:g}",
                              args.seed + 30 + int(1000 * w) + s)
                       for s, r in enumerate(torch.arange(args.judge_n, device=device).split(args.chunk))])
        del st
        codes[f"{w:g}"] = z.half().cpu()
        torch.save(codes, os.path.join(out, "samples.pt"))
        score = judge(real, z, shape, args.judge_patience, args.seed, device, log)
        near, dist = qa.nearest(z[:args.qa_n])
        key = f"{w:g}"
        samples[key] = dict(images=qa.decode(z[:args.qa_n]), nearest=near)
        _, nd = qa.nearest_dist(z[:500])
        records["final"][key] = dict(bits=bits, **score, nn_dist=nd.median().item(), val_nn=qa.val_nn)
        log(f"{'the prior' if w == 0 else f'corrected, w = {w:g}'}: fresh judge's held-out log trust in its samples "
            f"{score['log_trust']:.4f} (-ln 2 = {-LN2:.4f}), accuracy {score['acc'] * 100:.1f}% (folds' sd "
            f"{score['acc_sd'] * 100:.1f}%; mean epoch {score['epoch']:.0f}); val bits per image {bits:.2f}; samples' median distance to the closest training "
            f"image {nd.median().item():.4f} (val images' {qa.val_nn:.4f})")
        save()
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def augment(x: torch.Tensor, flip: bool, shift: int) -> torch.Tensor:
    """x [B, C, H, W], each mirrored left-right with probability 1/2 (flip) and translated by up to shift pixels each
    way (reflected at the edges)."""
    if flip:
        x = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(-1), x)
    if shift > 0:
        B, _, H, W = x.shape
        x = F.pad(x, (shift,) * 4, mode="reflect")
        dy, dx = torch.randint(0, 2 * shift + 1, (2, B), device=x.device)
        rows = (dy[:, None] + torch.arange(H, device=x.device))[:, None, :, None]
        cols = (dx[:, None] + torch.arange(W, device=x.device))[:, None, None, :]
        b = torch.arange(B, device=x.device)[:, None, None, None]
        c = torch.arange(x.shape[1], device=x.device)[None, :, None, None]
        x = x[b, c, rows, cols]
    return x


def judge(real: torch.Tensor, fake: torch.Tensor, shape, patience: int, seed: int, device, log,
          folds: int = 5, channels: int = 64, flip: bool = False, shift: int = 0, arch: str = "patch") -> dict:
    """judge_prior.py's fresh discriminator on full-depth means real [n, D] against fake [n, D], cross-validated:
    for each of folds folds a fresh net (its own seed) trains by cross-entropy on the other folds and is early-stopped
    on its fold's loss; the folds' best held-out log trust in the fakes, accuracy and loss are averaged, so every code
    is scored once and no single net's luck decides (one net's held-out accuracy moved by ~5% with its stopping
    epoch). acc_sd is the folds' spread of accuracy. arch: patch (LatentDisc), global (GlobalDisc: sees the whole
    image) or res (ResDisc: residual blocks with GroupNorm); channels: the net's width; flip and shift augment its training
    batches (both sides alike) by random left-right mirroring and translation by up to shift pixels (reflected)."""
    C, H, W = shape
    n = min(len(real), len(fake))
    gr = torch.Generator().manual_seed(seed + 2)
    pr, pf = torch.randperm(len(real), generator=gr)[:n], torch.randperm(len(fake), generator=gr)[:n]
    real = real[pr.to(real.device)].float().view(-1, C, H, W).to(device)
    fake = fake[pf.to(fake.device)].float().view(-1, C, H, W).to(device)
    edges = [n * k // folds for k in range(folds + 1)]
    scores = []
    for k in range(folds):
        a, b = edges[k], edges[k + 1]
        keep = torch.cat([torch.arange(0, a), torch.arange(b, n)]).to(device)
        tr_x = torch.cat([real[keep], fake[keep]])
        tr_y = torch.cat([torch.ones(len(keep)), torch.zeros(len(keep))]).to(device)
        ho_r, ho_f = real[a:b], fake[a:b]
        torch.manual_seed(seed + 4 + 7919 * k)
        net = (GlobalDisc(C, channels, size=H) if arch == "global" else ResDisc(C, channels) if arch == "res" else
               LatentDisc(C, channels)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)

        @torch.no_grad()
        def held():
            net.eval()
            sr, sf = net(ho_r), net(ho_f)
            net.train()
            return dict(loss=(F.softplus(-sr).mean() + F.softplus(sf).mean()).item(),
                        log_trust=F.logsigmoid(sf).mean().item(),
                        acc=0.5 * ((sr > 0).float().mean() + (sf < 0).float().mean()).item())

        best = (float("inf"), 0, held())
        for e in range(1, 301):
            order = torch.randperm(len(tr_x), device=device)
            for s in range(0, len(order), 256):
                j = order[s:s + 256]
                loss = F.binary_cross_entropy_with_logits(net(augment(tr_x[j], flip, shift)), tr_y[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            h = held()
            if h["loss"] < best[0]:
                best = (h["loss"], e, h)
            log.detail(f"      judge fold {k} epoch {e}: held-out loss {h['loss']:.4f}, log trust "
                       f"{h['log_trust']:.4f}, accuracy {h['acc'] * 100:.1f}%")
            if e - best[1] >= patience:
                break
        scores.append(dict(epoch=best[1], **best[2]))
    accs = torch.tensor([s["acc"] for s in scores])
    return dict(epoch=sum(s["epoch"] for s in scores) / folds, loss=sum(s["loss"] for s in scores) / folds,
                log_trust=sum(s["log_trust"] for s in scores) / folds, acc=accs.mean().item(),
                acc_sd=accs.std().item(), folds=scores)


def plot(records: dict, samples: dict, path: str):
    keys = [k for k in samples if k != "recon"]
    fig = plt.figure(figsize=(16, 4 + 1.5 * (1 + 2 * len(keys))))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.4 * (1 + 2 * len(keys))))
    ax_d, ax_t = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ds = records["disc"]
    if ds:
        ep = [h["epoch"] for h in ds]
        ax_d.plot(ep, [h["loss"] for h in ds], color=COMPONENT_COLORS["val"], linewidth=1.6, label="held-out loss")
        ax_d.plot(ep, [h["train"] for h in ds], color=COMPONENT_COLORS["train"], linewidth=1.2, label="train loss")
        ax_d.plot(ep, [-h["log_trust"] for h in ds], color=COMPONENT_COLORS["test"], linewidth=1.2,
                  label="-log trust in the prior's children")
        ax_d.axhline(2 * LN2, color=MUTED, linestyle=":", linewidth=1.0, label="2 ln 2")
        ax_d.axhline(LN2, color=MUTED, linestyle="--", linewidth=0.8, label="ln 2")
        ax_d.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_d, "Prefix discriminator", "epoch", "nats")
    fin = {k: v for k, v in records["final"].items() if k != "disc"}
    if fin:
        ws = sorted(fin, key=float)
        ax_t.plot([float(w) for w in ws], [-fin[w]["log_trust"] for w in ws], "o-", color=COMPONENT_COLORS["val"],
                  label="fresh judge: -log trust in the samples")
        ax_t.axhline(LN2, color=MUTED, linestyle="--", linewidth=0.8, label="ln 2 (can't tell)")
        for w in ws:
            ax_t.annotate(f"{fin[w]['acc'] * 100:.0f}%", (float(w), -fin[w]["log_trust"]), color=INK, fontsize=8,
                          textcoords="offset points", xytext=(4, 4))
        ax_t.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_t, "Samples by correction weight w (judge accuracy beside each)", "w", "nats")
    ax = fig.add_subplot(grid[1, :])
    rows, labels = [samples["recon"].numpy()], ["test, coded by the tree"]
    for k in keys:
        name = "prior" if float(k) == 0 else f"corrected w = {k}"
        rows += [samples[k]["images"].numpy(), samples[k]["nearest"].numpy()]
        labels += [f"{name} samples", "closest training image"]
    shown = _rows_grid(rows)
    ax.imshow(shown, interpolation="nearest")
    Hh = rows[0].shape[2]
    ax.set_yticks([r * (Hh + 4) + Hh / 2 for r in range(len(rows))])
    ax.set_yticklabels(labels, color=INK, fontsize=8)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Decoded samples and their closest training images", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
