"""Tune a RemPrior's calibration (dvae/remprior.py: a temperature and a bias per token at each depth) against a
discriminator of whole samples, the objective judge_prior.py scores: a * cross-entropy on real codes' tokens -
lam * E[log trust], the second by policy gradient.

Each round: --fake codes are sampled from the prior (VTree.sample, its calibrated probabilities), keeping each depth's
uncalibrated sampled probabilities (fixed: only the calibration trains) and the tokens drawn; a discriminator (the
judge's LatentDisc, on the tree's predicted mean at the full code) trains for --disc-epochs on real codes (training
images, never the judge's val images) against them; each sample's reward is its log trust (log D), and the
calibration takes --pg-steps steps on lam * (reward - mean) / std * -log p(sample) + a * CE(real tokens), the
latter over --real training images' codes (their uncalibrated probabilities computed once). The tuned prior is saved
after every round (prior.pt) and every --snapshot rounds (prior_rNN.pt): the online discriminator keeps improving, so
its scores do not compare across rounds; judge_prior.py's fresh discriminator picks among them.

What the run keeps (artifacts/<job>/): run.log, records.json, run.png (per round: the discriminator's held-out log
trust in fresh samples, the real tokens' cross-entropy, the mean temperature), prior.pt (the last calibration),
prior_rNN.pt (snapshots).

Run from the repo: python tune_prior_adv.py --prior artifacts/<train_remprior.py run>/prior.pt
"""

import argparse
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _style  # noqa: E402
from dvae.remprior import RemPrior  # noqa: E402
from dvae.vprior import CandStore, CodeQA  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import LatentDisc, load_prior  # noqa: E402

LN2 = math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior", required=True, help="a train_remprior.py prior.pt")
    p.add_argument("--a", type=float, default=1.0, help="the weight of the real tokens' cross-entropy (nats per token)")
    p.add_argument("--lam", type=float, default=1.0, help="the weight of the policy gradient term")
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--fake", type=int, default=2000, help="codes sampled each round")
    p.add_argument("--real", type=int, default=1000, help="training images whose tokens the cross-entropy reads")
    p.add_argument("--disc-real", type=int, default=8000, help="training images coded for the discriminator's reals")
    p.add_argument("--disc-epochs", type=int, default=3)
    p.add_argument("--pg-steps", type=int, default=20)
    p.add_argument("--init-temp", type=float, default=1.0,
                   help="start from the prior sampled at this temperature (its calibration divided by it)")
    p.add_argument("--lr", type=float, default=0.01, help="the calibration's")
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--snapshot", type=int, default=5, help="rounds between saved snapshots")
    p.add_argument("--chunk", type=int, default=500)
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
    log(f"=== tune_prior_adv.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()

    prior, pargs = load_prior(args.prior, device)
    assert isinstance(prior, RemPrior), "tune_prior_adv.py tunes a RemPrior's calibration"
    with torch.no_grad():  # start from sampling at --init-temp: (temp raw + bias) / T, the same distribution
        prior.temp.div_(args.init_temp)
        prior.bias.div_(args.init_temp)
    for name, q in prior.named_parameters():
        q.requires_grad_(name in ("temp", "bias"))
    tree = VTree(pargs["tree"], device, pargs["depths"], node_batch=pargs.get("node_batch", 2048))
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, 1, args.data_root, args.seed)
    lat = qa.lat
    C, H, W = lat["shape"]
    D = C * H * W
    win = prior.window
    pool = lat["train"].flatten(1)
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed + 5))

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def raw_of(store, i, d):
        with torch.no_grad(), amp():
            if prior.soft:
                return prior.token_logprobs_soft(store.inputs(i, d, win), prior.samples).float()
            return prior.token_logprobs(store.inputs(i, d, win)).float()

    # the cross-entropy's real codes: their uncalibrated probabilities and tokens, once
    t0 = time.time()
    Zr = pool[order[:args.real]].to(device).float()
    st = CandStore(args.real, K, V, D, device, tree.mean, parts=True)
    for s in range(0, args.real, args.chunk):
        rows = torch.arange(s, min(s + args.chunk, args.real), device=device)
        tree.code(Zr[rows], K, visit=st.writer(rows))
    raws, toks, ds = [], [], []
    per = max(1, 2048 // K)
    for s in range(0, args.real, per):
        r = torch.arange(s, min(s + per, args.real), device=device)
        i, d = r.repeat_interleave(K), torch.arange(K, device=device).repeat(len(r))
        raws.append(raw_of(st, i, d))
        toks.append(st.tok[i, d].long())
        ds.append(d)
    real_raw, real_tok, real_d = torch.cat(raws), torch.cat(toks), torch.cat(ds)
    del st
    log(f"real tokens: {args.real} training images' codes, uncalibrated probabilities in {time.time() - t0:.0f}s")

    # the discriminator's real codes: other training images coded to the full depth
    t0 = time.time()
    Zd = pool[order[args.real:args.real + args.disc_real]].float()
    real = []
    for s in range(0, len(Zd), args.chunk):
        X = Zd[s:s + args.chunk].to(device)
        g, _ = tree.code(X, K)
        real.append(X - g.R)
    real = torch.cat(real).view(-1, C, H, W)
    log(f"discriminator reals: {len(real)} training images coded in {time.time() - t0:.0f}s")

    gen = torch.Generator(device).manual_seed(args.seed + 1)

    def sample(n):
        """n codes from the calibrated prior: their reconstructions [n, D], tokens [n, K], depths' uncalibrated
        probabilities [n, K, V]."""
        store = CandStore(n, K, V, D, device, tree.mean)
        rows = torch.arange(n, device=device)
        put = store.writer(rows)
        raw = torch.zeros(n, K, V, device=device)

        def choose(d, cands, shares, parts):
            dd = torch.full((n,), d, dtype=torch.long, device=device)
            with torch.no_grad(), amp():
                x = store.inputs(rows, dd, win, cands.float(), parts.float())
                r = prior.token_logprobs_soft(x, prior.samples) if prior.soft else prior.token_logprobs(x)
            r = r.float()
            raw[:, d] = r
            with torch.no_grad():
                token = torch.multinomial(prior.calibrate(r, dd).exp(), 1, generator=gen)[:, 0]
            put(d, cands, token, shares, parts)
            return token
        toks, z = tree.sample(n, choose, K)
        return z, toks, raw

    def sample_many(n):
        zs, ts, rs = [], [], []
        for s in range(0, n, args.chunk):
            z, t, r = sample(min(args.chunk, n - s))
            zs.append(z)
            ts.append(t)
            rs.append(r)
        return torch.cat(zs).view(-1, C, H, W), torch.cat(ts), torch.cat(rs)

    def logp_of(toks, raw):
        """Each sample's log probability under the current calibration [n] (differentiable in temp and bias)."""
        n = len(toks)
        d = torch.arange(K, device=device).repeat(n)
        lp = prior.calibrate(raw.view(n * K, V), d).gather(-1, toks.view(-1, 1))[:, 0]
        return lp.view(n, K).sum(1)

    disc = LatentDisc(C).to(device)
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    copt = torch.optim.Adam([prior.temp, prior.bias], lr=args.lr)
    history = []
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        fake, ftok, fraw = sample_many(args.fake)
        ts = time.time() - t0
        # discriminator: reals (a random subset) against this round's fakes; held out: a fifth of each
        nh = len(fake) // 5
        ridx = torch.randperm(len(real), device=device)[:len(fake)]
        tr_x = torch.cat([real[ridx[nh:]], fake[nh:]])
        tr_y = torch.cat([torch.ones(len(fake) - nh, device=device), torch.zeros(len(fake) - nh, device=device)])
        disc.train()
        for _ in range(args.disc_epochs):
            perm = torch.randperm(len(tr_x), device=device)
            for s in range(0, len(perm), 256):
                j = perm[s:s + 256]
                loss = F.binary_cross_entropy_with_logits(disc(tr_x[j]), tr_y[j])
                dopt.zero_grad(set_to_none=True)
                loss.backward()
                dopt.step()
        disc.eval()
        with torch.no_grad():
            held_trust = F.logsigmoid(disc(fake[:nh])).mean().item()
            held_acc = 0.5 * ((disc(real[ridx[:nh]]) > 0).float().mean() + (disc(fake[:nh]) < 0).float().mean()).item()
            reward = F.logsigmoid(disc(fake))
        adv = (reward - reward.mean()) / reward.std().clamp_min(1e-6)
        # calibration: policy gradient on this round's samples plus the real tokens' cross-entropy
        for _ in range(args.pg_steps):
            pg = -(adv * logp_of(ftok, fraw)).mean() / K
            j = torch.randint(0, len(real_tok), (65536,), device=device)
            ce = -prior.calibrate(real_raw[j], real_d[j]).gather(-1, real_tok[j][:, None]).mean()
            loss = args.lam * pg + args.a * ce
            copt.zero_grad(set_to_none=True)
            loss.backward()
            copt.step()
        with torch.no_grad():
            ce_all = -prior.calibrate(real_raw, real_d).gather(-1, real_tok[:, None]).mean().item()
        history.append(dict(round=rnd, held_log_trust=held_trust, held_acc=held_acc, real_bits=ce_all * K / LN2,
                            temp_mean=prior.temp[:K].mean().item(), sample_seconds=ts,
                            seconds=time.time() - t0))
        log(f"round {rnd}: discriminator held-out log trust in the samples {held_trust:.4f} (-ln 2 = {-LN2:.4f}), "
            f"accuracy {held_acc * 100:.1f}%; real tokens {ce_all * K / LN2:.1f} bits per image; mean temperature "
            f"{prior.temp[:K].mean():.3f}; {time.time() - t0:.0f}s (sampling {ts:.0f})")
        saved = dict(config=prior.config, state_dict=prior.state_dict(), round=rnd, args=pargs, tune_args=vars(args))
        torch.save(saved, os.path.join(out, "prior.pt"))
        if rnd % args.snapshot == 0:
            torch.save(saved, os.path.join(out, f"prior_r{rnd:02d}.pt"))
        with open(os.path.join(out, "records.json"), "w") as f:
            json.dump(dict(args=vars(args), history=history), f)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        rs = [h["round"] for h in history]
        axes[0].plot(rs, [h["held_log_trust"] for h in history], color=COMPONENT_COLORS["val"], marker="o",
                     markersize=3)
        axes[0].axhline(-LN2, color=MUTED, linestyle=":", label="-ln 2 (can't tell)")
        axes[0].legend(frameon=False, labelcolor=INK, fontsize=8)
        _style(axes[0], "Discriminator's held-out log trust in the samples", "round", "mean log D")
        axes[1].plot(rs, [h["real_bits"] for h in history], color=COMPONENT_COLORS["train"], marker="o", markersize=3)
        _style(axes[1], "Real tokens under the prior", "round", "bits per image")
        axes[2].plot(rs, [h["temp_mean"] for h in history], color=COMPONENT_COLORS["test"], marker="o", markersize=3)
        _style(axes[2], "Mean calibration temperature", "round", "temperature")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "run.png"), dpi=110)
        plt.close(fig)

    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


if __name__ == "__main__":
    main()
