"""A prior over a V-way tree's codes trained a depth at a time as a GAN against a per-depth discriminator (the
user's spec of 11-18), each depth's finished prior frozen as a component of the sampling chain.

One prior and one discriminator are made once and carried from depth to depth. Both read a parent node's V children
as dvae/remprior.py's RemDisc does (each child's mean and last `history` deltas, a convolutional net conditioned on
the depth) and give a logit per child: the discriminator's is how likely a real code reaches the child; the prior's,
through a softmax over the children, is its probability of the child's token (--prior-net children; its head
starts at zero, uniform). --prior-net rem is RemPrior instead (a Gaussian remainder whose cells' masses, softly
assigned, are the token probabilities; its calibration starts afresh each depth): in 844b it collapsed to a
near-point Gaussian with nothing (no likelihood) anchoring it, and stopped learning from depth 6.

At depth d, with the chain of components 0 .. d - 1 frozen (its samples kept in pools, extended a token per depth),
for up to --steps steps:
  1. The discriminator: real examples are (depth d + 1)-length codes of real training images; fake ones are the
     pool's d-length prefixes with each of the V tokens appended, weighted by the prior's probability of it (a
     weight of 1 per prefix, as a real code has). Binary cross-entropy, the prior frozen; early-stopped on the
     same loss held out (val images against a held-out pool), the state it started the step with kept if no epoch
     beats it. A discriminator that can't tell (held-out accuracy at most --chance) ends the depth.
  2. The prior: next_prior, a copy, is trained on the pool's prefixes (batch / V of them a batch, every token
     appended) against a fixed target from the frozen prior p and discriminator D:
         a = D / (1 - D) p = exp(logit) p        (the real codes' probability over the chain's prefix's,
                                                  for an optimal D)
         trust' = a / (a + q)                     (the optimal discriminator against next_prior's q)
         loss = -sum over tokens q log trust'     (maximize log trust: its minimum is q proportional to a)
     early-stopped on the same loss over the held-out pool. prior = next_prior. A prior that no epoch improves
     ends the depth (the next discriminator would face the same prior).
Epochs are --epoch-nodes real codes (the discriminator's) or prefixes (the prior's), drawn at random.

The finished prior is the depth's component (models/dDDD.pt, with the discriminator); the pools draw their
depth-d tokens from it and move a depth down.

run.log has a line per epoch of either network (its training loss, held-out loss and, the discriminator's,
accuracy; the best so far starred; seconds), one per step (the discriminator's held-out loss and accuracy before
and after, the val bits of real tokens under the prior and under the corrected target softmax(log p + logit), the
prior's held-out loss before and after, and the step's seconds by phase) and one per depth (val bits, the prior's
entropy on the held-out pool, the last discriminator's accuracy, seconds, and the hours left at the mean pace).
run.png plots by depth the bits and the discriminators' accuracy, the last two depths' loss curves of both networks
by epoch, and decodes the held-out pool's codes so far (samples from the chain up to the latest prior) above each
one's closest training image, every --qa-every depths. samples.pt (real val codes and --judge-n chain samples,
float16) is written then too, for rejudge.py. --hours stops after the depth that passes it.

Run from the repo: python train_depthgan.py --tree artifacts/<inner job> --depths 512 --bf16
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
from dvae.remprior import RemDisc, RemPrior  # noqa: E402
from dvae.vprior import CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from train_depthwise import Codes  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True, metavar="RUN")
    p.add_argument("--depths", type=int, default=None)
    p.add_argument("--prior-net", choices=("children", "rem"), default="children")
    p.add_argument("--steps", type=int, default=6, help="discriminator-then-prior steps per depth, at most")
    p.add_argument("--chance", type=float, default=0.52, help="a discriminator whose held-out accuracy is at most "
                   "this can't tell real from the chain: the depth is done")
    p.add_argument("--history", type=int, default=16, help="the last deltas both networks read")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=3, help="the prior's FiLM blocks")
    p.add_argument("--disc-blocks", type=int, default=3)
    p.add_argument("--train", type=int, default=None, help="real training images (default: all)")
    p.add_argument("--val", type=int, default=5000)
    p.add_argument("--fake", type=int, default=45000, help="the chain's pool of sampled codes")
    p.add_argument("--fake-val", type=int, default=5000, help="its held-out pool (both networks' early stopping)")
    p.add_argument("--batch", type=int, default=1024, help="real codes and fake prefixes per discriminator batch; "
                   "the prior's batches are batch / V prefixes, every token appended")
    p.add_argument("--patience", type=int, default=2, help="epochs without a better held-out loss")
    p.add_argument("--max-epochs", type=int, default=30, help="each network's, per step")
    p.add_argument("--epoch-nodes", type=int, default=16384, help="real codes or prefixes per epoch")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--draws", type=int, default=32, help="--prior-net rem: remainders drawn per node for the "
                   "trained prior's (differentiable) token probabilities")
    p.add_argument("--samples", type=int, default=128, help="--prior-net rem: for the frozen prior's")
    p.add_argument("--qa-every", type=int, default=32)
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--judge-n", type=int, default=15000, help="chain samples in samples.pt")
    p.add_argument("--hours", type=float, default=None, help="stop after the depth that passes this")
    p.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--node-batch", type=int, default=2048)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_depthgan.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    tree = VTree(args.tree, device, args.depths, node_batch=args.node_batch)
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    shape = tuple(lat["shape"])
    W = args.history
    Xtr = lat["train"].flatten(1)[:args.train].float()
    Xva = lat["val"].flatten(1)[:args.val].float()
    tr = Codes(tree, Xtr.to(device), len(Xtr), W)
    va = Codes(tree, Xva.to(device), len(Xva), W)
    fk, fv = Codes(tree, None, args.fake, W), Codes(tree, None, args.fake_val, W)
    sets = dict(train=tr, val=va, fake=fk, fake_val=fv)
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    log(f"tree {args.tree}: {K} depths, V = {V}, latents {shape}; {tr.n} training and {va.n} val images, pools of "
        f"{fk.n} + {fv.n} chain samples; up to {args.steps} steps per depth; prior net {args.prior_net}")

    prior: RemDisc | RemPrior
    if args.prior_net == "children":
        prior = RemDisc(1, V, shape, args.channels, args.blocks, W).to(device)
    else:
        prior = RemPrior(1, V, shape, args.channels, args.blocks, 0, args.samples, W, soft=True).to(device)
    disc = RemDisc(1, V, shape, args.channels, args.disc_blocks, W).to(device)
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=args.weight_decay)
    log(f"prior {sum(q.numel() for q in prior.parameters()):,} parameters, discriminator "
        f"{sum(q.numel() for q in disc.parameters()):,}")
    records: dict = dict(args=vars(args), K=K, V=V, depths=[], final={})
    samples: dict = {}
    last_beat = [time.time()]

    def beat(msg):
        """A progress line in run.full.log about once a minute."""
        if time.time() - last_beat[0] >= 60:
            last_beat[0] = time.time()
            log.detail(msg)

    def save():
        with open(os.path.join(out, "records.json.tmp"), "w") as f:
            json.dump(records, f)
        os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
        plot(records, samples, os.path.join(out, "run.png"))

    def save_samples():
        real = va.X - va.g.R if va.X is not None else None
        assert real is not None
        z = torch.cat([-fv.g.R, -fk.g.R])[:args.judge_n]
        torch.save(dict(shape=list(shape), real=real.half().cpu(), chain=z.half().cpu()),
                   os.path.join(out, "samples.pt"))

    def batches(n, size):
        for s in range(0, n, size):
            yield torch.arange(s, min(s + size, n), device=device)

    def prior_lp(net, x, draws):
        """The prior's token log probabilities [B, V] at nodes x."""
        if isinstance(net, RemPrior):
            return net.calibrate(net.token_logprobs_soft(x, draws), x.d)
        return net(x).float().log_softmax(-1)

    @torch.no_grad()
    def token_lp(net, codes):
        out_ = []
        for i in batches(codes.n, 512):
            with amp():
                out_.append(prior_lp(net, codes.inputs(i), args.samples).float())
        return torch.cat(out_)

    @torch.no_grad()
    def disc_logits(codes):
        out_ = []
        for i in batches(codes.n, 512):
            with amp():
                out_.append(disc(codes.inputs(i)).float())
        return torch.cat(out_)

    def bits(lp, tok):
        return F.cross_entropy(lp, tok, reduction="sum").item() / len(tok) / LN2

    tot_bits = 0.0
    for d in range(K):
        t0 = time.time()
        for c in sets.values():
            c.answers(d)
        tok_tr, tok_va = tr.nearest_cells(), va.nearest_cells()
        rms = tr.g.R.square().mean().sqrt()
        prior.set_scales(rms.view(1))
        disc.set_scales(rms.view(1))
        if isinstance(prior, RemPrior):
            with torch.no_grad():
                i = torch.arange(min(tr.n, 4096), device=device)
                q = tr.parts[i].float() if tr.parts is not None else None
                assert q is not None
                d2 = (q.square().sum(-1) - 2 * torch.einsum("nd,nvd->nv", tr.g.R[i], q)).sort(-1).values
                prior.set_taus((d2[:, 1] - d2[:, 0]).mean().view(1))
                prior.temp.fill_(1.0)
                prior.bias.zero_()
                prior.log_tau.zero_()
        steps: list = []
        epochs: list = []  # (every epoch of either network at this depth: the plot's loss curves)
        ended = "the most steps"
        for step in range(args.steps):
            ts = time.time()
            prior.eval()
            lp = {k: token_lp(prior, c) for k, c in sets.items() if k != "train"}
            sync()
            t_prep = time.time() - ts

            # 1. the discriminator, the prior frozen
            def dloss(real, rtok, ri, fake, flq, fi):
                with amp():
                    lt = disc(real.inputs(ri), rtok[ri]).float()[:, 0]
                    lf = disc(fake.inputs(fi)).float()
                qf = flq[fi].exp()
                return F.softplus(-lt), (qf * F.softplus(lf)).sum(-1), lt, lf, qf

            @torch.no_grad()
            def held_out():
                disc.eval()
                n = min(va.n, fv.n)
                tot = trust = acc = 0.0
                for i in batches(n, 512):
                    a, b, lt, lf, qf = dloss(va, tok_va, i, fv, lp["fake_val"], i)
                    tot += (a + b).sum().item()
                    trust += (qf * F.logsigmoid(lf)).sum().item()
                    right_r = (lt > 0).float() + 0.5 * (lt == 0).float()  # (a tie: half right)
                    right_f = (qf * ((lf < 0).float() + 0.5 * (lf == 0).float())).sum(-1)
                    acc += 0.5 * (right_r + right_f).sum().item()
                disc.train()
                return dict(loss=tot / n, log_trust=trust / n, acc=acc / n)

            ts = time.time()
            h0 = held_out()
            dbest = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)
            epochs.append(dict(step=step, net="disc", e=0, train=None, held=h0["loss"], acc=h0["acc"]))
            e = 0
            for e in range(1, args.max_epochs + 1):
                te, tl, nb = time.time(), 0.0, max(1, args.epoch_nodes // args.batch)
                for b in range(nb):
                    ri = torch.randint(0, tr.n, (args.batch,), device=device)
                    fi = torch.randint(0, fk.n, (args.batch,), device=device)
                    a, bb, *_ = dloss(tr, tok_tr, ri, fk, lp["fake"], fi)
                    loss = a.mean() + bb.mean()
                    dopt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    dopt.step()
                    tl += loss.item()
                    beat(f"depth {d} step {step}: discriminator epoch {e}, batch {b} of {nb}, loss {loss.item():.4f}")
                h = held_out()
                better = h["loss"] < dbest[0]
                if better:
                    dbest = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
                epochs.append(dict(step=step, net="disc", e=e, train=tl / nb, held=h["loss"], acc=h["acc"]))
                log(f"  depth {d} step {step} discriminator epoch {e}: train loss {tl / nb:.4f}, held-out "
                    f"{h['loss']:.4f}{' *' if better else '  '} accuracy {h['acc'] * 100:.1f}% "
                    f"({time.time() - te:.1f}s)")
                if e - dbest[1] >= args.patience:
                    break
            disc.load_state_dict(dbest[2])
            disc.eval()
            dh, disc_epochs = dbest[3], (dbest[1], e)
            sync()
            t_disc = time.time() - ts
            ts = time.time()
            logit = {k: disc_logits(sets[k]) for k in ("val", "fake", "fake_val")}
            bits_p, bits_t = bits(lp["val"], tok_va), bits((lp["val"] + logit["val"]).log_softmax(-1), tok_va)
            sync()
            t_logits = time.time() - ts
            dmsg = (f"depth {d} step {step}: discriminator held-out loss {h0['loss']:.4f} -> {dh['loss']:.4f} (2 ln 2 = "
                    f"{2 * LN2:.4f}), accuracy {h0['acc'] * 100:.1f}% -> {dh['acc'] * 100:.1f}%, log trust in the "
                    f"chain's children {dh['log_trust']:.4f} (epoch {disc_epochs[0]} of {disc_epochs[1]}); val bits "
                    f"prior {bits_p:.3f}, target {bits_t:.3f}")
            if dh["acc"] <= args.chance:
                steps.append(dict(disc=dh, disc0=h0, disc_epochs=disc_epochs, bits_prior=bits_p, bits_target=bits_t,
                                  done=True, seconds=dict(prep=t_prep, disc=t_disc, logits=t_logits)))
                log(f"{dmsg}; can't tell: depth done ({t_prep:.0f}s prior's probabilities, {t_disc:.0f}s "
                    f"discriminator, {t_logits:.0f}s its logits)")
                ended = "can't tell"
                break

            # 2. the prior against the fixed target a = exp(logit) p
            ts = time.time()
            la = {k: logit[k] + lp[k] for k in ("fake", "fake_val")}
            nxt = copy.deepcopy(prior)
            nxt.train()
            popt = torch.optim.AdamW(nxt.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            def gloss(net, codes, la_, i, draws):
                with amp():
                    lq = prior_lp(net, codes.inputs(i), draws).float()
                lt = la_[i] - torch.logaddexp(la_[i], lq)
                return -(lq.exp() * lt).sum(-1)

            @torch.no_grad()
            def prior_held_out(net):
                net.eval()
                tot = sum(gloss(net, fv, la["fake_val"], i, args.samples).sum().item() for i in batches(fv.n, 512))
                net.train()
                return tot / fv.n

            g0 = prior_held_out(nxt)
            pbest = (g0, 0, copy.deepcopy(nxt.state_dict()))
            epochs.append(dict(step=step, net="prior", e=0, train=None, held=g0))
            pb = max(1, args.batch // V)
            e = 0
            for e in range(1, args.max_epochs + 1):
                te, tl, nb = time.time(), 0.0, max(1, args.epoch_nodes // pb)
                for b in range(nb):
                    loss = gloss(nxt, fk, la["fake"], torch.randint(0, fk.n, (pb,), device=device), args.draws).mean()
                    popt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(nxt.parameters(), 1.0)
                    popt.step()
                    tl += loss.item()
                    beat(f"depth {d} step {step}: prior epoch {e}, batch {b} of {nb}, loss {loss.item():.4f}")
                g = prior_held_out(nxt)
                better = g < pbest[0]
                if better:
                    pbest = (g, e, copy.deepcopy(nxt.state_dict()))
                epochs.append(dict(step=step, net="prior", e=e, train=tl / nb, held=g))
                log(f"  depth {d} step {step} prior epoch {e}: train loss {tl / nb:.4f}, held-out {g:.4f}"
                    f"{' *' if better else ''} ({time.time() - te:.1f}s)")
                if e - pbest[1] >= args.patience:
                    break
            nxt.load_state_dict(pbest[2])
            prior = nxt
            sync()
            t_prior = time.time() - ts
            steps.append(dict(disc=dh, disc0=h0, disc_epochs=disc_epochs, bits_prior=bits_p, bits_target=bits_t,
                              prior_loss0=g0, prior_loss=pbest[0], prior_epochs=(pbest[1], e), done=False,
                              seconds=dict(prep=t_prep, disc=t_disc, logits=t_logits, prior=t_prior)))
            log(f"{dmsg}; prior held-out loss {g0:.4f} -> {pbest[0]:.4f} (epoch {pbest[1]} of {e}); {t_prep:.0f}s "
                f"prior's probabilities, {t_disc:.0f}s discriminator, {t_logits:.0f}s its logits, {t_prior:.0f}s prior")
            if pbest[1] == 0:
                ended = "the prior can't improve"
                log(f"depth {d} step {step}: no epoch improved the prior: depth done")
                break

        # the finished prior is the depth's component: the pools draw their tokens from it
        prior.eval()
        lp = {k: token_lp(prior, sets[k]) for k in ("val", "fake", "fake_val")}
        bits_final = bits(lp["val"], tok_va)
        entropy = -(lp["fake_val"].exp() * lp["fake_val"]).sum(-1).mean().item() / LN2
        tot_bits += bits_final
        cells = dict(train=tok_tr, val=tok_va)
        for k in ("fake", "fake_val"):
            cells[k] = torch.multinomial(lp[k].exp(), 1, generator=gen)[:, 0]
        for k, c in sets.items():
            c.descend(cells[k])
        if args.save_models:
            torch.save(dict(prior=dict(config=prior.config, state_dict={k: v.half() for k, v in
                                                                         prior.state_dict().items()}),
                            disc=dict(config=disc.config, state_dict={k: v.half() for k, v in
                                                                       disc.state_dict().items()})),
                       os.path.join(out, "models", f"d{d:03d}.pt"))
        records["depths"].append(dict(d=d, steps=steps, epochs=epochs, ended=ended, bits=bits_final, entropy=entropy,
                                      rms=rms.item(), seconds=time.time() - t0, hours=(time.time() - began) / 3600))
        left = (time.time() - began) / (d + 1) * (K - d - 1) / 3600
        log(f"depth {d}: val bits {bits_final:.3f} (uniform {math.log2(V):.3f}; so far {tot_bits:.1f}), the prior's "
            f"entropy on the held-out pool {entropy:.3f} bits; last discriminator {steps[-1]['disc']['acc'] * 100:.1f}%; "
            f"{len(steps)} steps, ended by {ended}; {time.time() - t0:.1f}s, about {left:.1f} h left")
        stop = args.hours is not None and time.time() - began > args.hours * 3600
        if (d + 1) % args.qa_every == 0 or d + 1 == K or stop:
            z = -fv.g.R[:args.qa_n]
            near, _ = qa.nearest(z)
            samples.update(depth=d + 1, images=qa.decode(z), nearest=near)
            save_samples()
        save()
        if stop:
            log(f"stopping after depth {d}: past --hours {args.hours:g}")
            break

    records["final"] = dict(bits=tot_bits, depth=fv.depth)
    save()
    log(f"done in {(time.time() - began) / 60:.1f} min at depth {fv.depth}; val bits per image {tot_bits:.2f}; {out}")


def loss_curves(ax, ds: list, net: str, title: str):
    """The last two depths' losses of one network by epoch (training and held-out), steps dotted, depths solid."""
    x0, xs, train, held, edges = 0, [], [], [], []
    for r in ds[-2:]:
        es = [e for e in r["epochs"] if e["net"] == net]
        for j, e in enumerate(es):
            if j and e["e"] == 0:
                edges.append((x0 + j - 0.5, ":"))
            xs.append(x0 + j)
            train.append(math.nan if e["train"] is None else e["train"])
            held.append(e["held"])
        if es:
            ax.text(x0, 1.0, f" depth {r['d']}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=MUTED)
        x0 += len(es)
        edges.append((x0 - 0.5, "-"))
    ax.plot(xs, train, color=COMPONENT_COLORS["train"], linewidth=1.0, marker=".", markersize=3, label="training")
    ax.plot(xs, held, color=COMPONENT_COLORS["val"], linewidth=1.0, marker=".", markersize=3, label="held-out")
    for x, style in edges[:-1]:
        ax.axvline(x, color=MUTED, linestyle=style, linewidth=0.8)
    if net == "disc":
        ax.axhline(2 * LN2, color=MUTED, linestyle="--", linewidth=0.8, label="2 ln 2 (can't tell)")
    ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    _style(ax, title, "epoch (dotted: a new step; solid: a new depth)", "loss")


def plot(records: dict, samples: dict, path: str):
    fig = plt.figure(figsize=(16, 13))
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, 0.8))
    ax_b, ax_d = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ds = records["depths"]
    if ds:
        x = [r["d"] for r in ds]
        V = records["V"]
        ax_b.plot(x, [math.log2(V) - r["bits"] for r in ds], color=COMPONENT_COLORS["train"], linewidth=1.0,
                  label="finished prior")
        ax_b.plot(x, [math.log2(V) - r["steps"][-1]["bits_target"] for r in ds], color=COMPONENT_COLORS["val"],
                  linewidth=1.0, label="last step's target softmax(log p + logit)")
        ax_b.plot(x, [math.log2(V) - r["entropy"] for r in ds], color=COMPONENT_COLORS["test"], linewidth=1.0,
                  label="uniform minus the prior's entropy on the chain's prefixes")
        ax_b.axhline(0, color=MUTED, linewidth=0.8)
        ax_b.legend(frameon=False, labelcolor=INK, fontsize=8)
        ax_d.plot(x, [r["steps"][0]["disc"]["acc"] for r in ds], color=COMPONENT_COLORS["test"], linewidth=1.0,
                  label="first step's discriminator: held-out accuracy")
        ax_d.plot(x, [r["steps"][-1]["disc"]["acc"] for r in ds], color=COMPONENT_COLORS["val"], linewidth=1.0,
                  label="last step's")
        ax_d.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="can't tell")
        ax_d.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
        ax_s = ax_d.twinx()
        ax_s.plot(x, [len(r["steps"]) for r in ds], color=COMPONENT_COLORS["train"], linewidth=0.8, alpha=0.6)
        ax_s.set_ylabel("steps (orange)", color=MUTED, fontsize=8)
        loss_curves(fig.add_subplot(grid[1, 0]), ds, "disc", "Discriminator loss by epoch, last two depths")
        loss_curves(fig.add_subplot(grid[1, 1]), ds, "prior", "Prior loss -sum q log trust' by epoch, last two depths")
    _style(ax_b, "Val bits saved per token against uniform, by depth", "depth", "bits")
    _style(ax_d, "The discriminator against the chain, each step", "depth", "")
    ax = fig.add_subplot(grid[2, :])
    if "images" in samples:
        rows = [samples["images"].numpy(), samples["nearest"].numpy()]
        ax.imshow(_rows_grid(rows), interpolation="nearest")
        H = rows[0].shape[2]
        ax.set_yticks([r * (H + 4) + H / 2 for r in range(2)])
        ax.set_yticklabels(["samples, latest prior", "closest training image"], color=INK, fontsize=9)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"Chain samples decoded at depth {samples.get('depth', '?')}", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
