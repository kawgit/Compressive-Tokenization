"""A prior over a V-way tree's codes trained a depth at a time, each depth's prior corrected by its own
discriminator, both frozen before the next depth (as the tree's own encoder is built, train_inner_vway.py).

At depth d, with every earlier depth's prior and discriminator frozen:

1. The prior p_d (dvae/remprior.py's RemPrior, a fresh one each depth): it reads a node as RemPrior does (its mean
   and last `history` deltas) and predicts the remainder's Gaussian; trained on real training images' remainders
   at depth d (their negative log likelihood: every latent number supervises it; --token-weight adds the tokens'
   cross-entropy), early-stopped on val's; its token probabilities q_d (the share of drawn remainders in each cell)
   are calibrated on val's tokens (a temperature and a bias per token).
2. The discriminator D_d (RemDisc, a fresh one each depth): real examples are (parent, real child) at depth d of
   real training codes; fake ones are the parents at depth d of codes the corrected chain sampled itself (depths
   0 .. d - 1, kept in a pool), every child weighted by q_d. Early-stopped on its held-out loss (val codes against
   a held-out pool), the untrained one kept if none does better.
3. The corrected sampler at depth d draws from log_softmax(log q_d + w logit_d): exact for an optimal discriminator
   (its logit is log p_real / p_chain of the child's prefix; the parent's ratio is shared by the siblings). The
   pools take their depth-d tokens from it and move a depth down: the chain is sampled a token at a time as it
   is trained, so sampling costs one depth per depth.

A second pool samples from the priors alone (w = 0), for comparison. Every depth logs the prior's val bits there,
the corrected sampler's, and the discriminator's held-out loss, log trust in the chain's children and accuracy;
run.png plots them by depth and, every --qa-every depths and at the end, decodes the pools' codes so far beside each
one's closest training image. At the end a fresh judge (train_guide.py's: a conv net on full-depth means, trained by
cross-entropy on real val codes against samples, early-stopped) scores both pools.

What the run keeps (artifacts/<job>/): run.log, run.full.log, records.json, run.png, models/dDDD.pt (each depth's
prior and discriminator, float16), unless --no-save-models; samples.pt (the judged codes, real and each pool's,
float16: rejudge.py).

Run from the repo: python train_depthwise.py --tree artifacts/<inner job> --depths 512 --bf16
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
from dvae.vprior import CodeQA, NodeInputs  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from dvae.vway import cells_of  # noqa: E402
from train_guide import judge  # noqa: E402

LN2 = math.log(2)


class Codes:
    """n codes moving down the tree a depth at a time (real images coded, or sampled): their group, each one's
    current mean [n, D] (float32, in the latents), its last W deltas [n, W, D] (float16, oldest first) and how many
    of them exist, and, once answers() has run for the depth, every code's candidates and partition centroids
    [n, V, D] (float16)."""

    def __init__(self, tree: VTree, X: torch.Tensor | None, n: int, W: int):
        dev = tree.device
        D = len(tree.mean)
        self.tree, self.W = tree, W
        self.X = X
        self.g = tree.root(X if X is not None else tree.mean.new_zeros(n, D))
        self.mean = tree.mean.float().expand(n, -1).clone()
        self.win = torch.zeros(n, W, D, dtype=torch.float16, device=dev)
        self.depth = 0
        self.cands = self.parts = None
        self.split: tuple | None = None

    @property
    def n(self) -> int:
        return len(self.mean)

    def answers(self, d: int):
        c, p, q = self.tree.answers(self.g, d)
        self.split = (c, p, q)
        self.cands, self.parts = c[self.g.node].half(), q[self.g.node].half()

    def nearest_cells(self) -> torch.Tensor:
        """Each real image's cell (its token): the nearest centroid to its remainder, as the tree codes it."""
        assert self.split is not None
        return cells_of(self.g, self.split[2])

    def inputs(self, i: torch.Tensor) -> NodeInputs:
        """Codes i's nodes at the current depth as RemPrior and RemDisc read them (their depth index 0: each depth's
        networks are their own)."""
        assert self.cands is not None and self.parts is not None
        B = len(i)
        j = torch.arange(self.W, device=i.device)
        valid = (j >= self.W - min(self.depth, self.W)).expand(B, -1)
        z = torch.zeros(B, dtype=torch.long, device=i.device)
        return NodeInputs(self.cands[i].float(), self.win[i].float(), valid, self.mean.new_zeros(B, self.mean.shape[1]),
                          z.bool(), self.mean[i], z, self.parts[i].float(), None)

    def descend(self, cells: torch.Tensor):
        assert self.split is not None and self.cands is not None
        c, p, q = self.split
        delta = self.cands[torch.arange(self.n, device=cells.device), cells].float()
        self.tree.descend(self.g, cells, c, p, q)
        self.mean += delta
        self.win = torch.cat([self.win[:, 1:], delta.half()[:, None]], 1)
        self.depth += 1
        self.split = self.cands = self.parts = None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", required=True, metavar="RUN")
    p.add_argument("--depths", type=int, default=None)
    p.add_argument("--history", type=int, default=16, help="the last deltas both networks read")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=4, help="the prior's FiLM blocks")
    p.add_argument("--disc-blocks", type=int, default=3)
    p.add_argument("--token-weight", type=float, default=0.0, help="> 0: the prior also trains on the tokens' "
                   "cross-entropy (a soft assignment), this weight beside the remainders' likelihood")
    p.add_argument("--weight", type=float, default=1.0, help="w: the corrected sampler's log q + w logit")
    p.add_argument("--train", type=int, default=None, help="real training images (default: all)")
    p.add_argument("--flip", action="store_true", help="also the mirrored training images")
    p.add_argument("--val", type=int, default=2000)
    p.add_argument("--fake", type=int, default=8000, help="the corrected chain's pool of sampled codes")
    p.add_argument("--fake-val", type=int, default=2000, help="its held-out pool (the discriminator's early stopping)")
    p.add_argument("--base-pool", type=int, default=2000, help="codes sampled from the priors alone (w = 0)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epoch-nodes", type=int, default=16384, help="nodes per epoch (each network)")
    p.add_argument("--patience", type=int, default=2, help="epochs without a better val score")
    p.add_argument("--max-epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--samples", type=int, default=256, help="remainders drawn per node for token probabilities")
    p.add_argument("--calib-steps", type=int, default=100)
    p.add_argument("--qa-every", type=int, default=64)
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--judge-patience", type=int, default=20)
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
    log(f"=== train_depthwise.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    tree = VTree(args.tree, device, args.depths, node_batch=args.node_batch)
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    shape = tuple(lat["shape"])
    W = args.history
    Xtr = lat["train"].flatten(1)[:args.train].float()
    if args.flip:
        from train_remprior import flipped_latents
        Xtr = torch.cat([Xtr, flipped_latents(qa, lat, args.data_root, device, log)[:args.train].float()])
    Xva = lat["val"].flatten(1)[:args.val].float()
    sets = dict(train=Codes(tree, Xtr.to(device), len(Xtr), W), val=Codes(tree, Xva.to(device), len(Xva), W),
                fake=Codes(tree, None, args.fake, W), fake_val=Codes(tree, None, args.fake_val, W),
                base=Codes(tree, None, args.base_pool, W))
    tr, va = sets["train"], sets["val"]
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    log(f"tree {args.tree}: {K} depths, V = {V}, latents {shape}; {tr.n} training and {va.n} val images, pools of "
        f"{args.fake} + {args.fake_val} corrected and {args.base_pool} prior-only samples; w = {args.weight:g}")
    records: dict = dict(args=vars(args), K=K, V=V, depths=[], final={})
    samples: dict = {}

    def save():
        with open(os.path.join(out, "records.json.tmp"), "w") as f:
            json.dump(records, f)
        os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
        plot(records, samples, os.path.join(out, "run.png"))

    def qa_rows(depth):
        n = args.qa_n
        rows: dict = dict(depth=depth, real=qa.decode(va.X[:n] - va.g.R[:n]) if va.X is not None else None)
        for key in ("fake_val", "base"):
            z = -sets[key].g.R[:n]
            near, _ = qa.nearest(z)
            rows[key] = dict(images=qa.decode(z), nearest=near)
        samples.update(rows)

    def batches(n, size):
        for s in range(0, n, size):
            yield torch.arange(s, min(s + size, n), device=device)

    @torch.no_grad()
    def token_lp(prior, codes):
        """The calibrated prior's log probabilities [n, V] at every code's node."""
        out_ = []
        for i in batches(codes.n, 512):
            with amp():
                out_.append(prior(codes.inputs(i)).float())
        return torch.cat(out_)

    @torch.no_grad()
    def disc_logits(disc, codes):
        out_ = []
        for i in batches(codes.n, 512):
            with amp():
                out_.append(disc(codes.inputs(i)).float())
        return torch.cat(out_)

    tot_prior = tot_corr = 0.0
    for d in range(K):
        t0 = time.time()
        for c in sets.values():
            c.answers(d)
        tok_tr, tok_va = tr.nearest_cells(), va.nearest_cells()
        rms = tr.g.R.square().mean().sqrt()

        # 1. the prior
        prior = RemPrior(1, V, shape, args.channels, args.blocks, 0, args.samples, W,
                         soft=args.token_weight > 0).to(device)
        prior.set_scales(rms.view(1))
        if args.token_weight > 0:
            with torch.no_grad():
                i = torch.arange(min(tr.n, 4096), device=device)
                q = tr.parts[i].float() if tr.parts is not None else None
                assert q is not None
                d2 = (q.square().sum(-1) - 2 * torch.einsum("nd,nvd->nv", tr.g.R[i], q)).sort(-1).values
                prior.set_taus((d2[:, 1] - d2[:, 0]).mean().view(1))
        params = [q for name, q in prior.named_parameters() if name not in ("temp", "bias")]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

        @torch.no_grad()
        def val_score():
            prior.eval()
            tot = 0.0
            for i in batches(va.n, 1024):
                with amp():
                    x = va.inputs(i)
                    tot += prior.nll(x, va.g.R[i]).sum().item()
                    if args.token_weight > 0:  # (the training loss's)
                        tot -= args.token_weight * prior.token_logprobs_soft(x, 16).gather(
                            -1, tok_va[i, None]).sum().item()
            prior.train()
            return tot / va.n

        best = (val_score(), 0, copy.deepcopy(prior.state_dict()))
        e = 0
        for e in range(1, args.max_epochs + 1):
            for _ in range(args.epoch_nodes // args.batch):
                i = torch.randint(0, tr.n, (args.batch,), device=device)
                with amp():
                    x = tr.inputs(i)
                    loss = prior.nll(x, tr.g.R[i]).mean()
                    if args.token_weight > 0:
                        loss = loss - args.token_weight * prior.token_logprobs_soft(x, 16).gather(
                            -1, tok_tr[i, None]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            v = val_score()
            if v < best[0]:
                best = (v, e, copy.deepcopy(prior.state_dict()))
            if e - best[1] >= args.patience:
                break
        prior.load_state_dict(best[2])
        prior.eval()
        prior_epochs = (best[1], e)
        # (calibration on val's tokens: the remainder model frozen, its sampled probabilities computed once)
        with torch.no_grad():
            raw = torch.cat([prior.token_logprobs_soft(va.inputs(i), args.samples) if prior.soft
                             else prior.token_logprobs(va.inputs(i), args.samples) for i in batches(va.n, 512)])
        zd = torch.zeros(len(raw), dtype=torch.long, device=device)
        copt = torch.optim.Adam([prior.temp, prior.bias], lr=0.05)
        for _ in range(args.calib_steps):
            closs = F.cross_entropy(prior.calibrate(raw, zd), tok_va)
            copt.zero_grad(set_to_none=True)
            closs.backward()
            copt.step()
        for q_ in prior.parameters():
            q_.requires_grad_(False)
        lq = {k: token_lp(prior, c) for k, c in sets.items() if k != "train"}
        bits_prior = F.cross_entropy(lq["val"], tok_va, reduction="sum").item() / va.n / LN2

        # 2. the discriminator against the chain's own pool
        disc = RemDisc(1, V, shape, args.channels, args.disc_blocks, W).to(device)
        disc.set_scales(rms.view(1))
        dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=args.weight_decay)
        fk, fv = sets["fake"], sets["fake_val"]
        lq_fake = lq["fake"]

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
                a, b, lt, lf, qf = dloss(va, tok_va, i, fv, lq["fake_val"], i)
                tot += (a + b).sum().item()
                trust += (qf * F.logsigmoid(lf)).sum().item()
                right_r = (lt > 0).float() + 0.5 * (lt == 0).float()  # (a tie: half right)
                right_f = (qf * ((lf < 0).float() + 0.5 * (lf == 0).float())).sum(-1)
                acc += 0.5 * (right_r + right_f).sum().item()
            disc.train()
            return dict(loss=tot / n, log_trust=trust / n, acc=acc / n)

        h0 = held_out()
        dbest = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)
        e = 0
        for e in range(1, args.max_epochs + 1):
            for _ in range(args.epoch_nodes // args.batch):
                ri = torch.randint(0, tr.n, (args.batch,), device=device)
                fi = torch.randint(0, fk.n, (args.batch,), device=device)
                a, b, *_ = dloss(tr, tok_tr, ri, fk, lq_fake, fi)
                loss = a.mean() + b.mean()
                dopt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                dopt.step()
            h = held_out()
            if h["loss"] < dbest[0]:
                dbest = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
            if e - dbest[1] >= args.patience:
                break
        disc.load_state_dict(dbest[2])
        disc.eval()
        disc_epochs = (dbest[1], e)

        # 3. the corrected sampler: the pools take their depth-d tokens and every set moves a depth down
        corr = {k: lq[k] + args.weight * disc_logits(disc, sets[k]) for k in ("val", "fake", "fake_val")}
        bits_corr = F.cross_entropy(corr["val"], tok_va, reduction="sum").item() / va.n / LN2
        cells = dict(train=tok_tr, val=tok_va, base=torch.multinomial(lq["base"].exp(), 1, generator=gen)[:, 0])
        for k in ("fake", "fake_val"):
            cells[k] = torch.multinomial(corr[k].log_softmax(-1).exp(), 1, generator=gen)[:, 0]
        for k, c in sets.items():
            c.descend(cells[k])
        tot_prior += bits_prior
        tot_corr += bits_corr
        if args.save_models:
            torch.save(dict(prior=dict(config=prior.config, state_dict={k: v.half() for k, v in
                                                                         prior.state_dict().items()}),
                            disc=dict(config=disc.config, state_dict={k: v.half() for k, v in
                                                                       disc.state_dict().items()}),
                            weight=args.weight), os.path.join(out, "models", f"d{d:03d}.pt"))
        h = dbest[3]
        records["depths"].append(dict(d=d, bits_prior=bits_prior, bits_corr=bits_corr, disc=h, h0=h0,
                                      prior_epochs=prior_epochs, disc_epochs=disc_epochs, rms=rms.item(),
                                      seconds=time.time() - t0, hours=(time.time() - began) / 3600))
        log(f"depth {d}: val bits prior {bits_prior:.3f}, corrected {bits_corr:.3f} (uniform {math.log2(V):.3f}; "
            f"so far {tot_prior:.1f} and {tot_corr:.1f}); discriminator held-out loss {h['loss']:.4f} (2 ln 2 = "
            f"{2 * LN2:.4f}), log trust in the chain's children {h['log_trust']:.4f}, accuracy {h['acc'] * 100:.1f}% "
            f"(epoch {disc_epochs[0]} of {disc_epochs[1]}); prior epoch {prior_epochs[0]} of {prior_epochs[1]}; "
            f"{time.time() - t0:.1f}s")
        if (d + 1) % args.qa_every == 0 or d + 1 == K:
            qa_rows(d + 1)
        save()

    # the end: a fresh judge of each pool's full codes against real val codes
    real = va.X - va.g.R if va.X is not None else None
    assert real is not None
    codes = dict(shape=list(shape), real=real.half().cpu())  # (samples.pt: rejudge.py re-scores them)
    for key, label in (("fake_val", "corrected chain"), ("base", "priors alone")):
        z = -sets[key].g.R
        codes[key] = z.half().cpu()
        torch.save(codes, os.path.join(out, "samples.pt"))
        score = judge(real, z, shape, args.judge_patience, args.seed, device, log)
        _, nd = qa.nearest_dist(z[:500])
        records["final"][key] = dict(**score, nn_dist=nd.median().item(), val_nn=qa.val_nn)
        log(f"{label}: fresh judge's held-out log trust in its samples {score['log_trust']:.4f} (-ln 2 = "
            f"{-LN2:.4f}), accuracy {score['acc'] * 100:.1f}% (folds' sd {score['acc_sd'] * 100:.1f}%; mean epoch "
            f"{score['epoch']:.0f}); median distance to the "
            f"closest training image {nd.median().item():.4f} (val images' {qa.val_nn:.4f})")
    records["final"]["bits"] = dict(prior=tot_prior, corrected=tot_corr)
    save()
    log(f"done in {(time.time() - began) / 60:.1f} min; val bits per image: priors {tot_prior:.2f}, corrected "
        f"{tot_corr:.2f}; {out}")


def plot(records: dict, samples: dict, path: str):
    fig = plt.figure(figsize=(16, 13))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.6))
    ax_b, ax_d = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ds = records["depths"]
    if ds:
        x = [r["d"] for r in ds]
        V = records["V"]
        ax_b.plot(x, [math.log2(V) - r["bits_prior"] for r in ds], color=COMPONENT_COLORS["train"], linewidth=1.0,
                  label="prior")
        ax_b.plot(x, [math.log2(V) - r["bits_corr"] for r in ds], color=COMPONENT_COLORS["val"], linewidth=1.0,
                  label="corrected")
        ax_b.axhline(0, color=MUTED, linewidth=0.8)
        ax_b.legend(frameon=False, labelcolor=INK, fontsize=8)
        ax_d.plot(x, [r["disc"]["acc"] for r in ds], color=COMPONENT_COLORS["val"], linewidth=1.0,
                  label="held-out accuracy")
        ax_d.plot(x, [-r["disc"]["log_trust"] / math.log(2) / 2 for r in ds], color=COMPONENT_COLORS["test"],
                  linewidth=1.0, label="-log trust in the chain's children / (2 ln 2)")
        ax_d.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="can't tell")
        ax_d.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_b, "Val bits saved per token against uniform, by depth", "depth", "bits")
    _style(ax_d, "Each depth's discriminator against the chain", "depth", "")
    ax = fig.add_subplot(grid[1, :])
    rows, labels = [], []
    if samples.get("real") is not None:
        rows.append(samples["real"].numpy())
        labels.append("val, coded so far")
    for key, label in (("fake_val", "corrected chain"), ("base", "priors alone")):
        if key in samples:
            rows += [samples[key]["images"].numpy(), samples[key]["nearest"].numpy()]
            labels += [f"{label} samples", "closest training image"]
    if rows:
        ax.imshow(_rows_grid(rows), interpolation="nearest")
        H = rows[0].shape[2]
        ax.set_yticks([r * (H + 4) + H / 2 for r in range(len(rows))])
        ax.set_yticklabels(labels, color=INK, fontsize=9)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"Codes decoded at depth {samples.get('depth', '?')}", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
