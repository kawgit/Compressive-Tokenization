"""A trained RemPrior (train_remprior.py's prior.pt) improved by its own discriminator, in rounds: the discriminator's
correction is distilled into the prior, so the prior itself samples better (no guidance needed at sampling time).

Why: at a node x the prior gives the children log probabilities log q(c | x). A discriminator D trained to tell real
code prefixes from the prior's has, at its optimum, logit log p_real / p_prior of each child's prefix, and the parent's
ratio is shared by its V children, so softmax over the children of (log q + logit) is p_real(c | x) (train_guide.py's
guidance). Here that corrected distribution is the target: each round,

1. a pool of codes is sampled from the current prior (their log probabilities kept);
2. the discriminator (dvae/remprior.py's RemDisc, carried over from round to round) trains on real training codes
   against the pool, every fake child weighted by q, early-stopped on val codes against a held-out pool;
3. the prior trains on the pool's nodes toward softmax(log q + w logit) (the target frozen: a cross-entropy, so the
   prior's calibrated soft-assignment probabilities move toward it), plus its own training loss on real codes as an
   anchor (the remainders' likelihood and --token-weight times the tokens' cross-entropy, as train_remprior.py);
4. the new prior is scored: val bits per image, and --judge-n fresh samples against real val codes by train_guide.py's
   cross-validated fresh judge (its accuracy and log trust), decoded beside each one's closest training image.

Round 0 scores the prior as given. Iterated, the prior chases the discriminator (a GAN whose generator step is a
plain cross-entropy toward a target distribution, never through D's gradients).

What the run keeps (artifacts/<job>/): run.log, run.full.log, records.json, run.png (scores by round, decoded samples
of the first and latest rounds above their closest training images), prior_rNN.pt (each round's prior, float32),
disc.pt (the latest discriminator), samples_rNN.pt (each round's judged codes and the real ones: rejudge.py).

Run from the repo: python train_distill.py --base artifacts/<train_remprior job>/prior.pt --flip --bf16
"""

import argparse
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
from dvae.vprior import CandStore, CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import load_prior  # noqa: E402
from train_guide import judge  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="the starting prior's prior.pt (train_remprior.py)")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--weight", type=float, default=1.0, help="w: the target is softmax(log q + w logit)")
    p.add_argument("--distill", type=float, default=1.0, help="the distillation loss's weight beside the anchor")
    p.add_argument("--token-weight", type=float, default=None,
                   help="the anchor's token cross-entropy weight (default: the base prior's run's)")
    p.add_argument("--buffer", type=int, default=3000, help="real training codes (rotating)")
    p.add_argument("--rotate", type=int, default=1000, help="real codes replaced each round")
    p.add_argument("--fake", type=int, default=2000, help="codes sampled from the prior each round")
    p.add_argument("--fake-val", type=int, default=500)
    p.add_argument("--val", type=int, default=500, help="val codes: the discriminator's early stopping, val bits")
    p.add_argument("--flip", action="store_true", help="the training pool also holds the mirrored training images")
    p.add_argument("--batch", type=int, default=128, help="nodes per batch, each side")
    p.add_argument("--disc-steps", type=int, default=300, help="discriminator batches per epoch")
    p.add_argument("--disc-patience", type=int, default=3)
    p.add_argument("--disc-epochs", type=int, default=15, help="at most, per round")
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--channels", type=int, default=64, help="the discriminator's")
    p.add_argument("--blocks", type=int, default=4, help="the discriminator's")
    p.add_argument("--prior-steps", type=int, default=1000, help="prior batches per round")
    p.add_argument("--lr", type=float, default=1e-4, help="the prior's")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--token-samples", type=int, default=16, help="remainders drawn per node while training")
    p.add_argument("--judge-n", type=int, default=10000, help="codes sampled for the fresh judge each round")
    p.add_argument("--judge-patience", type=int, default=20)
    p.add_argument("--bits-images", type=int, default=100, help="val images for val bits per image")
    p.add_argument("--chunk", type=int, default=1000, help="codes replayed or sampled at once")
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
    log(f"=== train_distill.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    prior, pargs = load_prior(args.base, device)
    assert isinstance(prior, RemPrior) and prior.soft, "distillation trains a RemPrior's soft token probabilities"
    tw = pargs.get("token_weight", 0.0) if args.token_weight is None else args.token_weight
    W = prior.window
    tree = VTree(pargs["tree"], device, pargs.get("depths"), node_batch=args.node_batch)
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
            tree.code(Zi, K, visit=store.writer(rows[i:i + args.chunk], Zi))
            done = min(i + args.chunk, len(rows))
            log.detail(f"    {label}: replayed {done} of {len(rows)}; "
                       f"{(len(rows) - done) * (time.time() - t0) / done:.0f}s left")

    def remainders(store, i, d):
        return store.x[i].float() - store.base - store.cum[i, d].float()

    def pairs(n, per):
        imgs = max(1, per // K)
        for s in range(0, n, imgs):
            r = torch.arange(s, min(s + imgs, n), device=device)
            yield r.repeat_interleave(K), torch.arange(K, device=device).repeat(len(r))

    @torch.no_grad()
    def sample(store, logq, n, label, seed):
        """n codes sampled from the prior into store's first n rows (log probabilities into logq, if given); their
        full-depth means [n, D] (on the device)."""
        prior.eval()
        gen = torch.Generator(device).manual_seed(seed)
        t0 = time.time()
        zs = []
        for s in range(0, n, args.chunk):
            r = torch.arange(s, min(s + args.chunk, n), device=device)
            rr = r - s if store.n < n else r  # (a chunk-sized store is reused for each chunk)
            put = store.writer(rr)

            def choose(d, cands, shares, parts, rr=rr, put=put):
                dd = torch.full((len(rr),), d, dtype=torch.long, device=device)
                with amp():
                    lp = prior(store.inputs(rr, dd, W, cands.float(), parts.float())).float().log_softmax(-1)
                token = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
                put(d, cands, token, shares, parts)
                if logq is not None:
                    logq[rr, d] = lp.half()
                return token
            _, z = tree.sample(len(r), choose, K)
            zs.append(z)
            log.detail(f"    {label}: sampled {s + len(r)} of {n}; "
                       f"{(n - s - len(r)) * (time.time() - t0) / (s + len(r)):.0f}s left")
        return torch.cat(zs)

    # real: a rotating training buffer, val codes (the discriminator's early stopping, val bits), and the judge's real
    # side (val images coded by the tree, their full-depth means)
    buf = CandStore(args.buffer, K, V, D, device, tree.mean, parts=True, images=True)
    fill(buf, torch.arange(args.buffer, device=device), pool[take(args.buffer)], "buffer")
    val = CandStore(args.val, K, V, D, device, tree.mean, parts=True)
    fill(val, torch.arange(args.val, device=device), lat["val"][:args.val].flatten(1), "val")
    Zv = lat["val"][:args.judge_n].float().flatten(1)
    real = []
    for i in range(0, len(Zv), args.chunk):
        X = Zv[i:i + args.chunk].to(device)
        g, _ = tree.code(X, K)
        real.append(X - g.R)
    real = torch.cat(real)
    log(f"real: {args.buffer} training codes (rotating {args.rotate} a round), {args.val} val codes, {len(real)} val "
        f"codes for the judge; anchor token weight {tw:g}; {(time.time() - began) / 60:.1f} min")

    fakes = CandStore(args.fake, K, V, D, device, tree.mean, parts=True)
    fake_lq = torch.zeros(args.fake, K, V, dtype=torch.float16, device=device)
    fval = CandStore(args.fake_val, K, V, D, device, tree.mean)
    fval_lq = torch.zeros(args.fake_val, K, V, dtype=torch.float16, device=device)
    jstore = CandStore(args.chunk, K, V, D, device, tree.mean)

    disc = RemDisc(K, V, shape, args.channels, args.blocks, W).to(device)
    disc.set_scales(prior.scale[:K])
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=args.weight_decay)
    popt = torch.optim.AdamW(prior.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def dlosses(i, d, fi, fd, real_store, fake_store, flq):
        with amp():
            lt = disc(real_store.inputs(i, d, W), real_store.tok[i, d].long()).float()[:, 0]
            lf = disc(fake_store.inputs(fi, fd, W)).float()
        qf = flq[fi, fd].float().exp()
        return F.softplus(-lt), (qf * F.softplus(lf)).sum(-1), lt, lf, qf

    @torch.no_grad()
    def disc_held_out():
        disc.eval()
        n = min(args.val, args.fake_val)
        tot = trust = acc = 0.0
        count = 0
        for i, d in pairs(n, 512):
            a, b, lt, lf, qf = dlosses(i, d, i, d, val, fval, fval_lq)
            tot += (a + b).sum().item()
            trust += (qf * F.logsigmoid(lf)).sum().item()
            right_f = (qf * ((lf < 0).float() + 0.5 * (lf == 0).float())).sum(-1)
            acc += 0.5 * ((lt > 0).float() + 0.5 * (lt == 0).float() + right_f).sum().item()
            count += len(i)
        disc.train()
        return dict(loss=tot / count, log_trust=trust / count, acc=acc / count)

    @torch.no_grad()
    def val_bits():
        prior.eval()
        tot = 0.0
        n = min(args.bits_images, args.val)
        for i, d in pairs(n, 2048):
            with amp():
                lp = prior(val.inputs(i, d, W)).float().log_softmax(-1)
            tot -= lp.gather(-1, val.tok[i, d].long()[:, None]).sum().item()
        return tot / n / LN2

    records: dict = dict(args=vars(args), K=K, V=V, rounds=[])
    shown: dict = {}

    def score(r):
        t0 = time.time()
        z = sample(jstore, None, args.judge_n, f"round {r} judge samples", args.seed + 1000 + r)
        codes = dict(shape=list(shape), real=real.half().cpu(), **{f"r{r}": z.half().cpu()})
        torch.save(codes, os.path.join(out, f"samples_r{r:02d}.pt"))
        s = judge(real, z, shape, args.judge_patience, args.seed, device, log)
        _, nd = qa.nearest_dist(z[:500])
        near, _ = qa.nearest(z[:args.qa_n])
        pics = dict(images=qa.decode(z[:args.qa_n]), nearest=near)
        if not shown:
            shown["first"] = pics
        shown["latest"], shown["latest_round"] = pics, r
        bits = val_bits()
        return dict(round=r, bits=bits, judge_acc=s["acc"], judge_sd=s["acc_sd"], judge_trust=s["log_trust"],
                    nn_dist=nd.median().item(), val_nn=qa.val_nn, judge_seconds=time.time() - t0)

    def save():
        with open(os.path.join(out, "records.json.tmp"), "w") as f:
            json.dump(records, f)
        os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
        plot(records, shown, qa.recon, os.path.join(out, "run.png"))

    def report(rec):
        d = rec.get("disc")
        log(f"round {rec['round']}: fresh judge accuracy {rec['judge_acc'] * 100:.1f}% (folds' sd "
            f"{rec['judge_sd'] * 100:.1f}%), log trust {rec['judge_trust']:.4f} (-ln 2 = {-LN2:.4f}); val bits per image "
            f"{rec['bits']:.2f}; samples' median distance to the closest training image {rec['nn_dist']:.4f} (val "
            f"images' {rec['val_nn']:.4f})" + (f"; discriminator held-out accuracy {d['acc'] * 100:.1f}%, log trust "
                                               f"{d['log_trust']:.4f} (epoch {rec['disc_epoch']})" if d else "")
            + f"; {(time.time() - began) / 60:.1f} min")

    rec = score(0)
    records["rounds"].append(rec)
    report(rec)
    save()
    oldest = 0
    for r in range(1, args.rounds + 1):
        t_round = time.time()
        # 1. the pool, from the current prior
        sample(fakes, fake_lq, args.fake, f"round {r} pool", args.seed + 10 * r)
        sample(fval, fval_lq, args.fake_val, f"round {r} held-out pool", args.seed + 10 * r + 1)
        if r > 1 and args.rotate:
            rows = (oldest + torch.arange(args.rotate, device=device)) % args.buffer
            oldest = (oldest + args.rotate) % args.buffer
            fill(buf, rows, pool[take(args.rotate)], f"round {r} rotation")
        # 2. the discriminator against it
        h0 = disc_held_out()
        best = (h0["loss"], 0, {k: v.clone() for k, v in disc.state_dict().items()}, h0)
        disc.train()
        e = 0
        for e in range(1, args.disc_epochs + 1):
            tot = 0.0
            for _ in range(args.disc_steps):
                i = torch.randint(0, args.buffer, (args.batch,), device=device)
                d = torch.randint(0, K, (args.batch,), device=device)
                fi = torch.randint(0, args.fake, (args.batch,), device=device)
                fd = torch.randint(0, K, (args.batch,), device=device)
                a, b, *_ = dlosses(i, d, fi, fd, buf, fakes, fake_lq)
                loss = a.mean() + b.mean()
                dopt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                dopt.step()
                tot += loss.item()
            h = disc_held_out()
            log.detail(f"    round {r} discriminator epoch {e}: held-out loss {h['loss']:.4f} (2 ln 2 = "
                       f"{2 * LN2:.4f}), accuracy {h['acc'] * 100:.1f}%, log trust {h['log_trust']:.4f}; train loss "
                       f"{tot / args.disc_steps:.4f}")
            if h["loss"] < best[0]:
                best = (h["loss"], e, {k: v.clone() for k, v in disc.state_dict().items()}, h)
            if e - best[1] >= args.disc_patience:
                break
        disc.load_state_dict(best[2])
        disc.eval()
        for q in disc.parameters():
            q.requires_grad_(False)
        # 3. the prior toward the corrected distribution on the pool's nodes, anchored by real codes
        prior.train()
        t1 = time.time()
        tot_kl = tot_anchor = 0.0
        for b in range(args.prior_steps):
            fi = torch.randint(0, args.fake, (args.batch,), device=device)
            fd = torch.randint(0, K, (args.batch,), device=device)
            i = torch.randint(0, args.buffer, (args.batch,), device=device)
            d = torch.randint(0, K, (args.batch,), device=device)
            with amp():
                xf = fakes.inputs(fi, fd, W)
                with torch.no_grad():
                    target = (fake_lq[fi, fd].float() + args.weight * disc(xf).float()).softmax(-1)
                lq = prior.calibrate(prior.token_logprobs_soft(xf, args.token_samples).float(), fd)
                kl = (target * (target.clamp_min(1e-12).log() - lq)).sum(-1).mean()
                x = buf.inputs(i, d, W)
                anchor = prior.nll(x, remainders(buf, i, d)).mean()
                if tw > 0:
                    lr_ = prior.token_logprobs_soft(x, args.token_samples).gather(-1, buf.tok[i, d].long()[:, None])
                    anchor = anchor - tw * lr_.mean()
                loss = args.distill * kl + anchor
            popt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
            popt.step()
            tot_kl += kl.item()
            tot_anchor += anchor.item()
            if (b + 1) % args.progress_every == 0:
                log.detail(f"    round {r} prior batch {b + 1} of {args.prior_steps}: distillation KL "
                           f"{tot_kl / (b + 1):.4f} nats per node, anchor {tot_anchor / (b + 1):.4f}; "
                           f"{(b + 1) / (time.time() - t1):.1f} batches/s")
        for q in disc.parameters():
            q.requires_grad_(True)
        torch.save(dict(config=prior.config, state_dict=prior.state_dict(), round=r, args=vars(args),
                        base_args=pargs), os.path.join(out, f"prior_r{r:02d}.pt"))
        torch.save(dict(config=disc.config, state_dict=disc.state_dict(), round=r), os.path.join(out, "disc.pt"))
        # 4. the scores
        rec = score(r)
        rec.update(disc=best[3], disc_epoch=best[1], disc_epochs=e, kl=tot_kl / args.prior_steps,
                   anchor=tot_anchor / args.prior_steps, seconds=time.time() - t_round)
        records["rounds"].append(rec)
        report(rec)
        save()
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def plot(records, shown, recon, path):
    rs = records["rounds"]
    fig = plt.figure(figsize=(16, 13))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.4))
    ax_j, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    x = [r["round"] for r in rs]
    ax_j.plot(x, [100 * r["judge_acc"] for r in rs], "o-", color=COMPONENT_COLORS["val"],
              label="fresh judge accuracy on the prior's samples")
    xd = [r["round"] for r in rs if r.get("disc")]
    ax_j.plot(xd, [100 * r["disc"]["acc"] for r in rs if r.get("disc")], "o-", color=COMPONENT_COLORS["train"],
              label="the round's discriminator, held-out accuracy (per node)")
    ax_j.axhline(50, color=MUTED, linestyle="--", linewidth=0.8, label="50%: can't tell")
    ax_j.legend(frameon=False, fontsize=8, labelcolor=INK)
    _style(ax_j, "Real or sampled? (lower is better)", "round", "accuracy %")
    ax_b.plot(x, [r["bits"] for r in rs], "o-", color=COMPONENT_COLORS["val"])
    _style(ax_b, "Val bits per image", "round", "bits")
    ax = fig.add_subplot(grid[1, :])
    rows = [recon.numpy(), shown["first"]["images"].numpy(), shown["first"]["nearest"].numpy()]
    labels = ["test, coded by the tree", "round 0 samples", "closest training image"]
    if shown.get("latest_round", 0) > 0:
        rows += [shown["latest"]["images"].numpy(), shown["latest"]["nearest"].numpy()]
        labels += [f"round {shown['latest_round']} samples", "closest training image"]
    n = min(len(r_) for r_ in rows)
    rows = [r_[:n] for r_ in rows]
    ax.imshow(_rows_grid(rows), interpolation="nearest")
    Hh = rows[0].shape[2]
    ax.set_yticks([k * (Hh + 4) + Hh / 2 for k in range(len(rows))])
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
