"""A prior over a V-way tree's codes and a discriminator against it, both reading nodes as their centroids and k
nearest facets (dvae/halfprior.py's HalfScorer), then the prior corrected by the discriminator.

1. The prior: one logit per child, softmaxed over the V siblings; trained by cross-entropy on the tokens of real
   training codes (replayed through the tree into a rotating buffer of --buffer images, --rotate replaced each
   epoch), early-stopped on val bits per image (--bits-images val images every epoch).
2. The discriminator, against the frozen prior: real examples are (parent, real child) at random depths of real
   training codes; fake ones are parents of codes the prior sampled itself, every child weighted by the prior's
   probability of it (so the fakes are distributed as the prior samples them, with less noise than one draw).
   Its loss is -log D(real child) - sum_c q(c | parent) log(1 - D(child c)); both buffers rotate each epoch; early
   stopping on its held-out loss (val images' codes against --fake-val codes sampled once).
3. The correction: an optimal discriminator's logit is log p_real / p_prior of the child's prefix, and the
   parent's ratio is shared by its siblings, so the corrected conditional is log_softmax(log q + w logit) at
   each depth: exact for an optimal discriminator. Scored for each --weights w: val and test bits per image
   (exact: normalized over the V siblings), the discriminator's log trust in samples of the corrected prior, and
   decoded samples.

Each epoch logs val bits (prior) or the discriminator's held-out loss, log trust and accuracy; run.png (redrawn
every epoch) plots them, with decoded samples: test reconstructions, the prior's samples, the corrected prior's
at w = 1 and, with --compare, another prior's (a train_remprior.py prior.pt). Before training, the facets' rule
is checked on val codes: the share of each node's k kept facets that are among the k nearest of all its facets.

What the run keeps (artifacts/<job>/): run.log, run.full.log, records.json, run.png, prior.pt, disc.pt.

Run from the repo: python train_halfprior.py --tree artifacts/<inner job> --depths 512 --bf16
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
from dvae.halfprior import HalfScorer, HalfStore  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
from dvae.remprior import RemPrior  # noqa: E402
from dvae.vprior import CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True, metavar="RUN")
    p.add_argument("--depths", type=int, default=None)
    p.add_argument("--facets", type=int, default=32, help="k: the facets each node keeps")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--conv", type=int, default=32, help="> 0: images and facet directions read by convolutional "
                   "nets of this many channels (dvae/halfspace.py's LatentConv; 0: linear maps)")
    p.add_argument("--points", type=int, default=0, help="(an ablation) --conv: predicted points whose distances to "
                   "each facet the facet tokens also read")
    p.add_argument("--point-loss", type=float, default=0.0, help="--points: also pull the nearest predicted point "
                   "toward the node's image (squared distance in units of the depth's rms remainder, this weight)")
    p.add_argument("--prior-only", action="store_true", help="stop after the prior (no discriminator)")
    p.add_argument("--batch", type=int, default=256, help="parents per batch (each V children)")
    p.add_argument("--steps", type=int, default=500, help="batches per epoch")
    p.add_argument("--buffer", type=int, default=3000, help="real training codes")
    p.add_argument("--rotate", type=int, default=300, help="real codes replaced each epoch")
    p.add_argument("--fake", type=int, default=3000, help="the prior's sampled codes (the discriminator's phase)")
    p.add_argument("--fake-rotate", type=int, default=300)
    p.add_argument("--fake-val", type=int, default=1000)
    p.add_argument("--val", type=int, default=1000)
    p.add_argument("--test", type=int, default=1000)
    p.add_argument("--bits-images", type=int, default=200, help="val images whose bits are scored each epoch")
    p.add_argument("--check-images", type=int, default=50, help="val codes the facets' rule is checked on")
    p.add_argument("--flip", action="store_true", help="the training pool also holds the mirrored training images")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--prior-minutes", type=float, default=90.0)
    p.add_argument("--disc-minutes", type=float, default=90.0)
    p.add_argument("--weights", default="0.5,1,1.5", help="the correction's weights w")
    p.add_argument("--score-samples", type=int, default=1000, help="samples of each corrected prior scored")
    p.add_argument("--compare", default=None, help="a train_remprior.py prior.pt whose samples run.png also shows")
    p.add_argument("--chunk", type=int, default=500, help="codes replayed or sampled at once")
    p.add_argument("--node-batch", type=int, default=2048)
    p.add_argument("--bf16", action="store_true")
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
    log(f"=== train_halfprior.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()
    weights = [float(w) for w in args.weights.split(",")]

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    tree = VTree(args.tree, device, args.depths, node_batch=args.node_batch)
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    D = lat["train"][0].numel()
    k = args.facets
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
            log.detail(f"    {label}: replayed {done} of {len(rows)}; {(len(rows) - done) * (time.time() - t0) / done:.0f}s left")
        return time.time() - t0

    def sample(store, rows, logits_of, label, seed):
        gen = torch.Generator(device).manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(rows), args.chunk):
                r = rows[i:i + args.chunk]
                tree.sample(len(r), store.chooser(r, logits_of, gen), K)
                done = min(i + args.chunk, len(rows))
                log.detail(f"    {label}: sampled {done} of {len(rows)}; "
                           f"{(len(rows) - done) * (time.time() - t0) / done:.0f}s left")
        return time.time() - t0

    stores = {}
    for name, n, Z in (("buffer", args.buffer, None), ("val", args.val, lat["val"]), ("test", args.test, lat["test"])):
        stores[name] = HalfStore(n, K, V, D, k, device, images=name == "buffer" and args.point_loss > 0)
        Z = pool[take(n)] if Z is None else Z[:n].flatten(1)
        seconds = fill(stores[name], torch.arange(n, device=device), Z, name)
        log(f"{name}: {n} images replayed in {seconds:.0f}s ({stores[name].nbytes() / 2**30:.1f} GiB on the GPU)")
    buf, val = stores["buffer"], stores["val"]
    records: dict = dict(args=vars(args), K=K, V=V, check=check_facets(val, min(args.check_images, args.val), K, log),
                         prior=[], disc=[], final={})
    samples: dict = {}
    if args.compare:
        saved = torch.load(args.compare, map_location=device, weights_only=False)
        config = dict(saved["config"])
        config.pop("kind", None)
        other = RemPrior(**config).to(device)
        other.load_state_dict(saved["state_dict"], strict=False)
        got = qa.samples(other, amp)
        samples["compare"] = dict(images=got["prior"], nearest=got["nearest"])
        samples["compare_name"] = os.path.basename(os.path.dirname(args.compare))
        del other
    samples["recon"] = qa.recon

    def save():
        with open(os.path.join(out, "records.json.tmp"), "w") as f:
            json.dump(records, f)
        os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
        plot(records, samples, os.path.join(out, "run.png"))

    def decoded(logits_of, seed):
        rows = torch.arange(args.qa_n, device=device)
        st = HalfStore(args.qa_n, K, V, D, k, device)
        gen = torch.Generator(device).manual_seed(seed)
        with torch.no_grad():
            _, z = tree.sample(args.qa_n, st.chooser(rows, logits_of, gen), K)
        near, _ = qa.nearest(z)
        return dict(images=qa.decode(z), nearest=near)

    def pairs(n, per):
        """Every (image, depth) of n images, in batches of about per pairs."""
        imgs = max(1, per // K)
        for s in range(0, n, imgs):
            r = torch.arange(s, min(s + imgs, n), device=device)
            i, d = r.repeat_interleave(K), torch.arange(K, device=device).repeat(len(r))
            for t in range(0, len(i), per):
                yield i[t:t + per], d[t:t + per]

    def new_net():
        return HalfScorer(K, V, D, k, args.width, args.layers, args.heads, args.dropout, args.conv,
                          tuple(lat["shape"]), args.points).to(device)

    @torch.no_grad()
    def bits_of(store, n, logits_fn):
        """Bits per image of n codes' tokens under log_softmax(logits_fn(kids))."""
        tot = 0.0
        for i, d in pairs(n, 128):
            with amp():
                lp = logits_fn(store.children(i, d)).float().log_softmax(-1)
            tot -= lp.gather(-1, store.tok[i, d].long()[:, None]).sum().item()
        return tot / n / LN2

    def rotate(store, oldest, count, refill):
        rows = (oldest + torch.arange(count, device=device)) % store.n
        refill(rows)
        return (oldest + count) % store.n

    # 1. the prior
    rms = torch.ones(K, device=device)  # (each depth's rms remainder per number: --point-loss's unit)
    if args.point_loss > 0:
        assert buf.x is not None
        with torch.no_grad():
            rms = torch.stack([(buf.x.float() - tree.mean - buf.cum[:, d].float()).square().mean().sqrt()
                               for d in range(K)])
        log(f"rms remainder per number: {rms[0]:.4g} at depth 0, {rms[K // 2]:.4g} at {K // 2}, {rms[-1]:.4g} at "
            f"{K - 1}")
    prior = new_net()
    log(f"tree {args.tree}: {K} depths, V = {V}, latents {tuple(lat['shape'])}; {k} facets per node; each network "
        f"{sum(q.numel() for q in prior.parameters()) / 1e6:.2f}M parameters")
    nb = min(args.bits_images, args.val)
    opt = torch.optim.AdamW(prior.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = (float("inf"), 0, copy.deepcopy(prior.state_dict()))
    oldest = 0
    t_phase = time.time()
    for e in range(1, args.max_epochs + 1):
        t0 = time.time()
        if args.rotate and e > 1:
            oldest = rotate(buf, oldest, args.rotate, lambda rows: fill(buf, rows, pool[take(len(rows))], "rotation"))
        prior.train()
        t1 = time.time()
        total = 0.0
        for b in range(args.steps):
            i = torch.randint(0, buf.n, (args.batch,), device=device)
            d = torch.randint(0, K, (args.batch,), device=device)
            with torch.no_grad():
                kids = buf.children(i, d)
            with amp():
                logits = prior(kids)
                loss = F.cross_entropy(logits.float(), buf.tok[i, d].long())
                if args.point_loss > 0:
                    assert prior.pointer is not None and buf.x is not None, "--point-loss: --points"
                    _, pts = prior.pointer(kids["Cp"], d)
                    target = buf.x[i].float() - tree.mean - kids["P"].float()  # (the remainder at the parent)
                    err = (kids["Cp"].float()[:, None] + pts.float() - kids["P"].float()[:, None]
                           - target[:, None]).square().mean(-1).min(-1).values
                    loss = loss + args.point_loss * (err / rms[d].square()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
            opt.step()
            total += loss.item()
            if (b + 1) % args.progress_every == 0:
                rate = (b + 1) / (time.time() - t1)
                log.detail(f"    prior epoch {e}: batch {b + 1} of {args.steps}; train {total / (b + 1) * K / LN2:.1f} "
                           f"bits per image; {rate:.1f} batches/s, {(args.steps - b - 1) / rate:.0f}s left")
        prior.eval()
        bits = bits_of(val, nb, prior)
        if bits < best[0]:
            best = (bits, e, copy.deepcopy(prior.state_dict()))
        if e == 1 or e % 5 == 0:
            samples["prior"] = decoded(prior, args.seed + 5)
        records["prior"].append(dict(epoch=e, train=total / args.steps * K / LN2, val=bits,
                                     seconds=time.time() - t0, hours=(time.time() - began) / 3600))
        log(f"prior epoch {e}: val bits per image {bits:.2f} on {nb} images (train {total / args.steps * K / LN2:.2f}; "
            f"uniform {K * math.log2(V):.0f}); best epoch {best[1]}; {time.time() - t0:.0f}s (train {time.time() - t1:.0f})")
        save()
        if e - best[1] >= args.patience:
            break
        if time.time() - t_phase > 60 * args.prior_minutes:
            log(f"prior: stopping, {args.prior_minutes:g} minutes have passed")
            break
    prior.load_state_dict(best[2])
    prior.eval()
    for q in prior.parameters():
        q.requires_grad_(False)
    torch.save(dict(config=prior.config, state_dict=prior.state_dict(), epoch=best[1], args=vars(args)),
               os.path.join(out, "prior.pt"))
    final = records["final"]
    final["prior"] = {s: bits_of(stores[s], stores[s].n, prior) for s in ("val", "test")}
    samples["prior"] = decoded(prior, args.seed + 5)
    log(f"kept the prior of epoch {best[1]}: bits per image val {final['prior']['val']:.2f}, test "
        f"{final['prior']['test']:.2f}")
    save()
    if args.prior_only:
        log(f"done in {(time.time() - began) / 60:.1f} min (--prior-only); {out}")
        return

    # 2. the discriminator against the frozen prior
    def prior_logits(kids):
        with amp():
            return prior(kids)

    fakes = HalfStore(args.fake, K, V, D, k, device, logq=True)
    fval = HalfStore(args.fake_val, K, V, D, k, device, logq=True)
    for st, label, seed in ((fakes, "fake", args.seed + 10), (fval, "fake val", args.seed + 11)):
        seconds = sample(st, torch.arange(st.n, device=device), prior_logits, label, seed)
        log(f"{label}: {st.n} codes sampled from the prior in {seconds:.0f}s")
    disc = new_net()
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def disc_losses(net, real, ri, rd, fake, fi, fd):
        """Per parent: the real child's loss [B], and the fake children's weighted loss [B]."""
        with torch.no_grad():
            rk, fk = real.children(ri, rd), fake.children(fi, fd)
        with amp():
            lr_, lf = net(rk).float(), net(fk).float()
        assert fake.logq is not None
        qf = fake.logq[fi, fd].float().exp()
        lt = lr_.gather(-1, real.tok[ri, rd].long()[:, None])[:, 0]
        return F.softplus(-lt), (qf * F.softplus(lf)).sum(-1), lt, lf, qf

    @torch.no_grad()
    def disc_val(net):
        net.eval()
        n = min(val.n, fval.n)
        tot_r = tot_f = trust = acc_r = acc_f = 0.0
        count = 0
        for i, d in pairs(n, 128):
            lr_, lf, lt, logit_f, qf = disc_losses(net, val, i, d, fval, i, d)
            tot_r += lr_.sum().item()
            tot_f += lf.sum().item()
            trust += (qf * F.logsigmoid(logit_f)).sum().item()
            acc_r += (lt > 0).float().sum().item()
            acc_f += (qf * (logit_f < 0).float()).sum().item()
            count += len(i)
        return dict(loss=(tot_r + tot_f) / count, log_trust=trust / count, acc=0.5 * (acc_r + acc_f) / count)

    dbest = (float("inf"), 0, copy.deepcopy(disc.state_dict()), disc_val(disc))
    log(f"discriminator: untrained held-out loss {dbest[3]['loss']:.4f} (2 ln 2 = {2 * LN2:.4f})")
    f_oldest = 0
    t_phase = time.time()
    for e in range(1, args.max_epochs + 1):
        t0 = time.time()
        if e > 1:
            if args.rotate:
                oldest = rotate(buf, oldest, args.rotate, lambda rows: fill(buf, rows, pool[take(len(rows))], "rotation"))
            if args.fake_rotate:
                f_oldest = rotate(fakes, f_oldest, args.fake_rotate,
                                  lambda rows: sample(fakes, rows, prior_logits, "fake rotation", args.seed + 100 + e))
        disc.train()
        t1 = time.time()
        total = 0.0
        for b in range(args.steps):
            ri = torch.randint(0, buf.n, (args.batch,), device=device)
            fi = torch.randint(0, fakes.n, (args.batch,), device=device)
            rd = torch.randint(0, K, (args.batch,), device=device)
            fd = torch.randint(0, K, (args.batch,), device=device)
            lr_, lf, *_ = disc_losses(disc, buf, ri, rd, fakes, fi, fd)
            loss = lr_.mean() + lf.mean()
            dopt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            dopt.step()
            total += loss.item()
            if (b + 1) % args.progress_every == 0:
                rate = (b + 1) / (time.time() - t1)
                log.detail(f"    disc epoch {e}: batch {b + 1} of {args.steps}; train loss {total / (b + 1):.4f}; "
                           f"{rate:.1f} batches/s, {(args.steps - b - 1) / rate:.0f}s left")
        h = disc_val(disc)
        if h["loss"] < dbest[0]:
            dbest = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
        records["disc"].append(dict(epoch=e, train=total / args.steps, **h, seconds=time.time() - t0,
                                    hours=(time.time() - began) / 3600))
        log(f"disc epoch {e}: held-out loss {h['loss']:.4f} (2 ln 2 = {2 * LN2:.4f}), log trust in the prior's "
            f"children {h['log_trust']:.4f} (-ln 2 = {-LN2:.4f}), accuracy {h['acc'] * 100:.1f}%; train loss "
            f"{total / args.steps:.4f}; best epoch {dbest[1]}; {time.time() - t0:.0f}s (train {time.time() - t1:.0f})")
        save()
        if e - dbest[1] >= args.patience:
            break
        if time.time() - t_phase > 60 * args.disc_minutes:
            log(f"discriminator: stopping, {args.disc_minutes:g} minutes have passed")
            break
    disc.load_state_dict(dbest[2])
    disc.eval()
    torch.save(dict(config=disc.config, state_dict=disc.state_dict(), epoch=dbest[1], args=vars(args)),
               os.path.join(out, "disc.pt"))
    final["disc"] = dict(epoch=dbest[1], **dbest[3])
    log(f"kept the discriminator of epoch {dbest[1]}: held-out loss {dbest[3]['loss']:.4f}, log trust "
        f"{dbest[3]['log_trust']:.4f}, accuracy {dbest[3]['acc'] * 100:.1f}%")

    # 3. the corrected prior
    del fakes
    final["corrected"] = {}
    for w in weights:
        def corrected(kids, w=w):
            with amp():
                return prior(kids).float() + w * disc(kids).float()
        bits = {s: bits_of(stores[s], stores[s].n, corrected) for s in ("val", "test")}
        st = HalfStore(args.score_samples, K, V, D, k, device, logq=True)
        sample(st, torch.arange(st.n, device=device), corrected, f"corrected w {w:g}", args.seed + 20)
        trust = 0.0
        with torch.no_grad():
            for i, d in pairs(st.n, 128):
                with amp():
                    lf = disc(st.children(i, d)).float()
                assert st.logq is not None
                trust += (st.logq[i, d].float().exp() * F.logsigmoid(lf)).sum().item()
        del st
        final["corrected"][f"{w:g}"] = dict(bits=bits, log_trust=trust / (args.score_samples * K))
        if w == 1:
            samples["corrected"] = decoded(corrected, args.seed + 5)
        log(f"corrected prior, w = {w:g}: bits per image val {bits['val']:.2f}, test {bits['test']:.2f} (prior "
            f"{final['prior']['val']:.2f}, {final['prior']['test']:.2f}); the discriminator's log trust in its "
            f"samples' children {trust / (args.score_samples * K):.4f} (in the prior's {dbest[3]['log_trust']:.4f})")
        save()
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


@torch.no_grad()
def check_facets(store: HalfStore, n: int, K: int, log) -> dict:
    """The share of nodes' kept facets that are among the k nearest of all their facets, at a few depths (the
    rule's approximation), and the share of kept facets the centroid is inside."""
    out = {}
    i = torch.arange(n, device=store.cum.device)
    for d in sorted({min(K, x) for x in (2, 8, 32, 128, K // 2, K)}):
        if d < 1:
            continue
        dd = torch.full((n,), d, dtype=torch.long, device=i.device)
        _, b, j, valid, s = store.planes(i, dd)
        # the node's centroid: its parent's mean plus the centroid of the cell taken
        q = store.centroids(i, dd - 1)
        C = store.cum[i, d - 1].float() + q[torch.arange(n, device=i.device), store.tok[i, d - 1].long()]
        n_k, _, _, _, _ = store.planes(i, dd)
        inside = ((b - torch.einsum("bkd,bd->bk", n_k, C)) > 0)[valid].float().mean().item()
        # every facet: each depth j < d's V - 1 sibling bisectors
        jj = torch.arange(d, device=i.device)
        qs = store.part[i][:, :d].float() * store.pscale[i][:, :d, None, None]  # [n, d, V, D]
        tok = store.tok[i][:, :d].long()
        qc = qs.gather(2, tok[..., None, None].expand(-1, -1, 1, qs.shape[-1]))
        diff = qs - qc
        length = diff.norm(dim=-1)
        nn_ = diff / length.clamp_min(1e-8)[..., None]
        bb = (nn_ * (store.cum[i][:, :d, None].float() + 0.5 * (qs + qc))).sum(-1)
        delta = bb - torch.einsum("njvd,nd->njv", nn_, C)
        ok = (length > 1e-8) & (torch.arange(qs.shape[2], device=i.device) != tok[..., None])
        score = delta.abs().masked_fill(~ok, float("inf")).flatten(1)
        kk = min(store.k, int(ok.sum(-1).sum(-1).min().item()))
        near = score.topk(kk, -1, largest=False).indices  # [n, kk] over (j, v) flattened
        kept = (j * qs.shape[2] + s).masked_fill(~valid, -1)
        hit = (kept[:, :, None] == near[:, None, :]).any(-1) & valid
        share = (hit.float().sum(1) / max(1, kk)).mean().item()
        out[str(d)] = dict(share=share, inside=inside)
        log(f"facets at depth {d}: {share:.1%} of the k nearest of all {int(ok.sum(-1).sum(-1).float().mean())} are "
            f"kept; the centroid is inside {inside:.1%} of the kept")
        del qs, qc, diff, nn_, bb, delta, jj
    return out


def plot(records: dict, samples: dict, path: str):
    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.3))
    ax_p, ax_d = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    pr = records["prior"]
    if pr:
        ep = [h["epoch"] for h in pr]
        ax_p.plot(ep, [h["val"] for h in pr], color=COMPONENT_COLORS["val"], linewidth=1.6, label="val")
        ax_p.plot(ep, [h["train"] for h in pr], color=COMPONENT_COLORS["train"], linewidth=1.2, label="train")
        ax_p.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_p, "Prior: bits per image", "epoch", "bits")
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
    _style(ax_d, "Discriminator", "epoch", "nats")
    ax = fig.add_subplot(grid[1, :])
    names = [("prior", "prior"), ("corrected", "corrected, w = 1"), ("compare", samples.get("compare_name", ""))]
    rows = [("test, coded by the tree", samples["recon"].numpy())] if "recon" in samples else []
    for key, label in names:
        if key in samples:
            rows += [(f"{label} samples", samples[key]["images"].numpy()),
                     ("closest training image", samples[key]["nearest"].numpy())]
    if rows:
        shown = _rows_grid([r for _, r in rows])
        ax.imshow(shown, interpolation="nearest")
        H = rows[0][1].shape[2]
        ax.set_yticks([r * (H + 4) + H / 2 for r in range(len(rows))])
        ax.set_yticklabels([label for label, _ in rows], color=INK)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Decoded samples", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
