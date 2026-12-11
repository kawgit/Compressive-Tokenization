"""The stacked-discriminator prior solved depth by depth (the user's 11-19 spec): per-(depth, step) discriminators, as
the components branch has per-(depth, step) encoder networks.

    p(x_d = v | x_<d)  proportional to  p_0(v | x_<d) * exp(sum_s l_{d,s}(x_<d, v))

with p_0 the frozen likelihood-trained RemPrior (--init), or uniform (--init uniform --tree RUN), and l_{d,s} the logit
of depth d's step-s discriminator on the decoded image of the prefix x_<d followed by child v (log space throughout;
normalised over the V children, so any error in the prefix's own distribution cancels and each depth corrects only
its own conditional). Once depth d is done its tokens are final, so a lineage sampled to depth d stays a sample of
the final prior there: a pool of --pool lineages is extended a token per depth (the user's choice over sampling fresh
codes from the root, which costs d tokens each), and the training images' codes advance alongside (the tree's cell).

Rolling buffers (the user, 11-19): --buffer real and as many sampled depth-d prefix images. Every epoch the oldest
--rotate of each are replaced: reals by the next training images' (cycling through all of them; mirrored at random
in training, --flip), fakes by the next lineages of the pool (cycling through a shuffle of it), each with its token d
drawn from the current tilt when it enters. An epoch is --images-per-epoch real and as many sampled images drawn from
the buffers (as the encoders' epochs), then the held-out loss (val images against held-out lineages) is checked.

At depth d, step s = 1, 2, ...: the fakes buffer is refilled from the current tilt; the discriminator (DepthResDisc:
warm-started from the last step's, across depths too, or with --fresh a new one each step, its output layer zero so
an untrained one tilts nothing) trains until --patience epochs pass without a better held-out loss; its best state
joins depth d's stack if it beats chance (s = 1) or improved the held-out loss by --min-gain nats (s > 1); otherwise,
or after --max-steps, depth d ends: every lineage's token d is drawn from the final tilt.

Resumable: state.pt every --save-every depths (the lineages' tokens, the discriminator and its optimizer, the records);
a run started with --out pointing at a folder holding one replays the tokens through the tree and continues.

run.log: a line per step and per depth (seconds by part); run.png from the start (refreshed every 30 s): steps tried
and discriminators kept per depth, train against held-out accuracy and loss by depth (the depth's last best state),
seconds per depth by part with the GPU's utilization, the latest depth's sampled prefixes above val images' there.
Kept: discs/dNNN_sMM.pt (float16; the prior is p_0 plus these), state.pt, samples.pt at the end (real val + test codes
and --judge-n lineages' full codes: rejudge.py).

Run from the repo: python train_depthstack.py --init artifacts/<remprior run>/prior.pt --bf16 --compile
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
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.components import Utilization  # noqa: E402
from dvae.data import get_device  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.plots import COMPONENT_COLORS, INK, MUTED, _rows_grid, _style  # noqa: E402
from dvae.remprior import RemPrior  # noqa: E402
from dvae.vprior import CodeQA, NodeInputs  # noqa: E402
from dvae.vreplay import VTree  # noqa: E402
from judge_prior import load_prior  # noqa: E402
from train_depthwise import Codes  # noqa: E402
from train_guide import augment  # noqa: E402
from train_seqgan import make_disc  # noqa: E402

LN2 = math.log(2)
GRID_BAR = "#d9d9d9"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="p_0: a train_remprior.py prior.pt (frozen), or uniform")
    p.add_argument("--tree", default=None, help="with --init uniform: the tree run")
    p.add_argument("--depths", type=int, default=None, help="the codes' depths (default: the prior's run's)")
    p.add_argument("--pool", type=int, default=200000, help="sampled lineages extended depth by depth")
    p.add_argument("--buffer", type=int, default=32768, help="real and as many sampled images in the buffers")
    p.add_argument("--rotate", type=int, default=8192, help="each buffer's oldest images replaced every epoch")
    p.add_argument("--train", type=int, default=None, help="training images (default: all)")
    p.add_argument("--held", type=int, default=2000, help="held-out val images and as many held-out lineages")
    p.add_argument("--fresh", action="store_true", help="a new discriminator every step (default: warm-started)")
    p.add_argument("--max-steps", type=int, default=3, help="discriminators per depth at most")
    p.add_argument("--min-gain", type=float, default=0.001, help="nats of held-out loss a step after the first must "
                   "gain to join the stack")
    p.add_argument("--images-per-epoch", type=int, default=16384, help="real and as many sampled images per epoch")
    p.add_argument("--patience", type=int, default=4, help="epochs without a better held-out loss end a step")
    p.add_argument("--min-epochs", type=int, default=4, help="every step's epochs at least (886/887: a warm one at a new "
                   "depth can start ranking wrongly and needs more than patience 3 gave it; depth 5's best came at 21)")
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--disc-batch", type=int, default=256)
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True, help="real images mirrored at random")
    p.add_argument("--node-batch", type=int, default=8192, help="nodes through the base at once")
    p.add_argument("--score-batch", type=int, default=8000, help="images decoded and scored at once")
    p.add_argument("--chunk", type=int, default=20000, help="lineages whose children are scored at once")
    p.add_argument("--sample-draws", type=int, default=64)
    p.add_argument("--judge-n", type=int, default=15000, help="lineages' full codes kept for rejudge.py")
    p.add_argument("--save-every", type=int, default=8, help="depths between state.pt saves")
    p.add_argument("--stop-at", type=int, default=None, help="stop (state saved) after this depth; a later run resumes")
    p.add_argument("--compile", action="store_true", help="the base's trunk, the decoder and the scorer compiled")
    p.add_argument("--qa-n", type=int, default=12)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.dirname(artifact("run.log"))
    os.makedirs(os.path.join(out, "discs"), exist_ok=True)
    device = get_device(args.device)
    log = RunLog(os.path.join(out, "run.log"), device)
    log(f"=== train_depthstack.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()
    util = Utilization(device)

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def sync_time():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.time()

    base: RemPrior | None = None
    if args.init == "uniform":
        assert args.tree and args.depths, "--init uniform needs --tree and --depths"
        pargs: dict = dict(tree=args.tree, depths=args.depths)
    else:
        loaded, pargs = load_prior(args.init, device)
        assert isinstance(loaded, RemPrior), "--init: a RemPrior or uniform"
        base = loaded
        base.samples = args.sample_draws
        base.eval()
        for q_ in base.parameters():
            q_.requires_grad_(False)
        if args.compile:
            base.dist = torch.compile(base.dist, dynamic=True)
    torch.backends.cudnn.benchmark = True
    tree = VTree(pargs["tree"], device, args.depths or pargs.get("depths"), node_batch=pargs.get("node_batch", 2048))
    K, V = tree.K, tree.args["V"]
    qa = CodeQA(tree, args.qa_n, args.data_root, args.seed)
    lat = qa.lat
    C, H, W = shape = tuple(lat["shape"])
    D = C * H * W
    Wn = base.window if base is not None else 16
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    lmean = lat["mean"].to(device)[None, :, None, None]
    lstd = lat["std"].to(device)[None, :, None, None]
    qa.model.decoder.eval()
    for q_ in qa.model.decoder.parameters():
        q_.requires_grad_(False)
    decoder = torch.compile(qa.model.decoder) if args.compile else qa.model.decoder

    @torch.no_grad()
    def images(z):
        """Latents [n, D] -> decoded images [n, 3, h, w] in [-1, 1] (float16), in pieces."""
        outs = []
        for s in range(0, len(z), args.score_batch):
            with amp():
                outs.append((decoder(z[s:s + args.score_batch].float().view(-1, C, H, W) / lat["scale"] * lstd + lmean)
                             .clamp(0, 1) * 2 - 1).half())
        return torch.cat(outs) if outs else torch.empty(0, device=device)

    @torch.no_grad()
    def base_logprobs(codes: Codes, d0: int) -> torch.Tensor:
        """p_0's log probabilities [n, V] of the children at every code's node (answers() done for depth d0)."""
        n = codes.n
        if base is None:
            return torch.full((n, V), -math.log(V), device=device)
        assert codes.cands is not None and codes.parts is not None
        jw = torch.arange(Wn, device=device)
        outs = []
        for s in range(0, n, args.node_batch):
            m = min(args.node_batch, n - s)
            valid = (jw >= Wn - min(d0, Wn)).expand(m, -1)
            dd = torch.full((m,), d0, dtype=torch.long, device=device)
            x = NodeInputs(codes.cands[s:s + m].float(), codes.win[s:s + m].float(), valid,
                           codes.mean.new_zeros(m, D), dd.bool(), codes.mean[s:s + m], dd,
                           codes.parts[s:s + m].float(), None)
            with amp():
                outs.append(base(x).float())
        return torch.cat(outs)

    def new_disc():
        net = make_disc(K, args.disc_channels).to(device)  # (its head starts at zero: an untrained one tilts nothing)
        return net, torch.optim.AdamW(net.parameters(), lr=args.disc_lr, weight_decay=0.01)

    @torch.no_grad()
    def logits(net, imgs, d):
        """net's logits [n] for images [n, ...] of depth-d prefixes (1..K)."""
        net.eval()
        out_ = []
        for s in range(0, len(imgs), args.score_batch):
            j = torch.full((len(imgs[s:s + args.score_batch]),), d - 1, dtype=torch.long, device=device)
            with amp():
                out_.append(net(imgs[s:s + args.score_batch].float(), j).float())
        return torch.cat(out_)

    scorer_net = make_disc(K, args.disc_channels).to(device).eval()
    for q_ in scorer_net.parameters():
        q_.requires_grad_(False)
    scorer = torch.compile(scorer_net) if args.compile else scorer_net  # (each kept discriminator's weights copied in)

    # the populations: training images' codes, val images' (held out), the lineage pool (its last --held held out)
    t0 = time.time()
    Xtr = lat["train"].flatten(1)[:args.train].float().to(device)
    Xva = lat["val"].flatten(1)[:args.held].float().to(device)
    real = Codes(tree, Xtr, len(Xtr), Wn)
    real_va = Codes(tree, Xva, len(Xva), Wn)
    L = args.pool
    fake = Codes(tree, None, L + args.held, Wn)
    tokens = torch.zeros(L + args.held, K, dtype=torch.uint8, device=device)
    disc, dopt = new_disc()
    records: dict = dict(args=vars(args), K=K, V=V, depths=[])
    first = 0
    state_path = os.path.join(out, "state.pt")
    if os.path.exists(state_path):  # (resume: replay the lineages' tokens and the real codes through the tree)
        st = torch.load(state_path, map_location=device, weights_only=False)
        first = st["depth"]
        assert st["tokens"].shape[0] == L + args.held, "the pool's size differs from the saved run's"
        tokens[:, :first] = st["tokens"].to(device)
        disc.load_state_dict(st["disc"])
        dopt.load_state_dict(st["dopt"])
        gen.set_state(st["gen"].cpu())
        records = st["records"]
        for d0 in range(first):
            for codes in (real, real_va, fake):
                codes.answers(d0)
            for codes in (real, real_va):
                codes.descend(codes.nearest_cells())
            fake.descend(tokens[:, d0].long())
            if (d0 + 1) % 32 == 0:
                log.detail(f"    resume: replayed {d0 + 1} of {first} depths, {time.time() - t0:.0f}s")
        log(f"resumed from {state_path}: {first} depths replayed in {time.time() - t0:.0f}s")
    log(f"populations: {len(Xtr)} training and {len(Xva)} val images' codes, {L} + {args.held} lineages; tree "
        f"{pargs['tree']}, {K} depths, V = {V}, latents {shape}; p_0 {args.init}; {time.time() - t0:.0f}s")

    shown: dict = {}
    last_plot = [0.0]

    def refresh(force=False):
        if force or time.time() - last_plot[0] >= 30:
            last_plot[0] = time.time()
            with open(os.path.join(out, "records.json.tmp"), "w") as f:
                json.dump(records, f)
            os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
            plot(records, shown, os.path.join(out, "run.png"))

    def save_state(depth):
        torch.save(dict(depth=depth, tokens=tokens[:, :depth].cpu(), disc=disc.state_dict(), dopt=dopt.state_dict(),
                        gen=gen.get_state(), records=records), state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    def bce(lr_, lf_):
        """Loss and accuracy of logits on reals lr_ and fakes lf_ after the constant shift that minimises the loss
        (the tilt ignores a constant: normalised over the children; 883: warm discriminators began each depth shifted,
        right at ranking but above chance in loss, and were not kept), and the raw loss."""
        c = torch.zeros((), device=lr_.device)
        for _ in range(20):  # (Newton on a convex 1-d loss)
            g = -torch.sigmoid(-(lr_ + c)).mean() + torch.sigmoid(lf_ + c).mean()
            h = (torch.sigmoid(lr_ + c) * torch.sigmoid(-(lr_ + c))).mean() + \
                (torch.sigmoid(lf_ + c) * torch.sigmoid(-(lf_ + c))).mean()
            c = c - g / h.clamp_min(1e-6)
        a, b = lr_ + c, lf_ + c
        loss = (F.softplus(-a).mean() + F.softplus(b).mean()).item()
        acc = 0.5 * (((a > 0).float() + 0.5 * (a == 0).float()).mean() +  # (a tie: half right)
                     ((b < 0).float() + 0.5 * (b == 0).float()).mean()).item()
        return dict(loss=loss, acc=acc, raw=(F.softplus(-lr_).mean() + F.softplus(lf_).mean()).item(),
                    shift=c.item())

    refresh(force=True)
    B, R = args.buffer, args.rotate
    for d0 in range(first, K):
        d = d0 + 1  # (the prefix depth being decided: its token d0)
        td = time.time()
        secs = dict(tree=0.0, base=0.0, decode=0.0, score=0.0, buffers=0.0, train=0.0)
        ta = time.time()
        for codes in (real, real_va, fake):
            codes.answers(d0)
        for codes in (real, real_va):
            codes.descend(codes.nearest_cells())
        real_va_img = images(real_va.mean)
        secs["tree"] += time.time() - ta
        ta = time.time()
        lp0 = base_logprobs(fake, d0)  # [L + held, V]
        secs["base"] += time.time() - ta
        kept: list[dict] = []  # (depth d's stack: frozen state dicts)

        @torch.no_grad()
        def draw_tokens(rows):
            """Token d for lineages rows from the current tilt (their children decoded and scored by depth d's
            stack), and their depth-d prefix images."""
            assert fake.cands is not None
            toks, imgs = [], []
            for s in range(0, len(rows), args.chunk):
                r = rows[s:s + args.chunk]
                lg = lp0[r]
                if kept:
                    tq = sync_time()
                    kid = images((fake.mean[r][:, None] + fake.cands[r].float()).view(-1, D))
                    tq = sync_time() - tq
                    secs["decode"] += tq
                    secs["score"] -= tq  # (the caller times the whole; decoding is split out)
                    for sd in kept:
                        scorer_net.load_state_dict(sd)
                        lg = lg + logits(scorer, kid, d).view(len(r), V)
                    tok = torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]
                    imgs.append(kid.view(len(r), V, *kid.shape[1:])[torch.arange(len(r), device=device), tok])
                else:
                    tok = torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]
                    tq = sync_time()
                    imgs.append(images(fake.mean[r] + fake.cands[r, tok].float()))
                    tq = sync_time() - tq
                    secs["decode"] += tq
                    secs["score"] -= tq
                toks.append(tok)
            return torch.cat(toks), torch.cat(imgs)

        # the buffers: reals cycle through the training images, fakes through a shuffle of the pool
        real_order = torch.randperm(len(Xtr), device=device, generator=gen)
        pool_order = torch.randperm(L, device=device, generator=gen)
        cur = [0, 0]  # (the next real, the next lineage)

        def next_rows(i, n, order):
            idx = order[(cur[i] + torch.arange(n, device=device)) % len(order)]
            cur[i] = (cur[i] + n) % len(order)
            return idx

        ta = time.time()
        real_buf = images(real.mean[next_rows(0, B, real_order)])
        secs["buffers"] += time.time() - ta
        held_rows = torch.arange(L, L + args.held, device=device)
        steps: list[dict] = []
        final: dict = {}
        for s_ in range(1, args.max_steps + 1):
            ts = time.time()
            if args.fresh:
                disc, dopt = new_disc()
            ta = time.time()
            _, fk_buf = draw_tokens(next_rows(1, B, pool_order))  # (the fakes buffer refilled from the current tilt)
            _, va_f = draw_tokens(held_rows)
            secs["score"] += time.time() - ta
            head = [0, 0]  # (each buffer's oldest slot)

            def held_out(net):
                return bce(logits(net, real_va_img, d), logits(net, va_f, d))

            h0 = held_out(disc)
            best = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)
            stream = [torch.empty(0, dtype=torch.long, device=device)] * 2

            def draw(i, size):
                if len(stream[i]) < size:
                    stream[i] = torch.cat([stream[i], torch.randperm(B, device=device, generator=gen)])
                out_, stream[i] = stream[i][:size], stream[i][size:]
                return out_

            e = 0
            for e in range(1, args.max_epochs + 1):
                if e > 1 and R > 0:  # (rotate: the oldest R of each buffer replaced)
                    ta = time.time()
                    slots = (head[0] + torch.arange(R, device=device)) % B
                    real_buf[slots] = images(real.mean[next_rows(0, R, real_order)])
                    head[0] = (head[0] + R) % B
                    secs["buffers"] += time.time() - ta
                    ta = time.time()
                    slots = (head[1] + torch.arange(R, device=device)) % B
                    fk_buf[slots] = draw_tokens(next_rows(1, R, pool_order))[1]
                    head[1] = (head[1] + R) % B
                    secs["score"] += time.time() - ta
                ta = time.time()
                disc.train()
                tl = torch.zeros((), device=device)
                nbat = 0
                for b in range(0, args.images_per_epoch, args.disc_batch):
                    m = min(args.disc_batch, args.images_per_epoch - b)
                    ri, fi = draw(0, m), draw(1, m)
                    with amp():
                        xr = augment(real_buf[ri].float(), args.flip, 0)  # (reals mirrored at random; fakes as drawn)
                        x = torch.cat([xr, fk_buf[fi].float()])
                        j = torch.full((len(x),), d - 1, dtype=torch.long, device=device)
                        y = torch.cat([torch.ones(m), torch.zeros(m)]).to(device)
                        loss = F.binary_cross_entropy_with_logits(disc(x, j).float(), y) * 2
                    dopt.zero_grad(set_to_none=True)
                    loss.backward()
                    dopt.step()
                    tl += loss.detach()
                    nbat += 1
                h = held_out(disc)
                secs["train"] += time.time() - ta
                if h["loss"] < best[0]:
                    best = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
                if e - best[1] >= args.patience and e >= args.min_epochs:
                    break
            gain = h0["loss"] - best[0]
            joins = best[3]["loss"] < 2 * LN2 if s_ == 1 else gain >= args.min_gain
            disc.load_state_dict(best[2])  # (the next step and depth start here when warm)
            # the train / held-out verdict of this state, on (unmirrored) buffer images against held-out ones
            n_t = min(4096, B)
            final = dict(train=bce(logits(disc, real_buf[:n_t], d), logits(disc, fk_buf[:n_t], d)), held=best[3])
            if joins:
                sd = {k_: v_.detach().clone() for k_, v_ in disc.state_dict().items()}
                kept.append(sd)
                torch.save(dict(state_dict={k_: v_.half() for k_, v_ in sd.items()}, depth=d, step=s_,
                                channels=args.disc_channels, K=K, arch="res"),
                           os.path.join(out, "discs", f"d{d:03d}_s{s_:02d}.pt"))
            steps.append(dict(step=s_, joined=joins, gain=gain, loss0=h0["loss"], loss=best[0], acc0=h0["acc"],
                              acc=best[3]["acc"], epochs=e, best_epoch=best[1]))
            log.detail(f"  depth {d} step {s_}: held-out {h0['loss']:.4f} -> {best[0]:.4f} (gain {gain:+.4f}; accuracy "
                       f"{h0['acc'] * 100:.1f}% -> {best[3]['acc'] * 100:.1f}%; train {final['train']['acc'] * 100:.1f}%"
                       f"; best at epoch {best[1]} of {e}); {'joins' if joins else 'not kept'}; "
                       f"{time.time() - ts:.1f}s")
            refresh()
            if not joins:
                break
        # the depth's final tokens: every lineage's from the final tilt
        ta = time.time()
        tok, _ = draw_tokens(torch.arange(L + args.held, device=device))
        secs["score"] += time.time() - ta
        tokens[:, d0] = tok.to(torch.uint8)
        fake.descend(tok)
        dep = dict(depth=d, steps=steps, kept=len(kept), train=final["train"], held=final["held"],
                   seconds=time.time() - td, secs=secs, util=util.mean(td))
        records["depths"].append(dep)
        if d % 8 == 0 or d == 1 or d == K:
            shown.update(depth=d, fake=qa.decode(fake.mean[:args.qa_n]), real=qa.decode(real_va.mean[:args.qa_n]))
        refresh(force=d % 8 == 0)
        if d % args.save_every == 0 or d == K or d == args.stop_at:
            save_state(d)
        log(f"depth {d}: {len(kept)} discriminators kept of {len(steps)} steps; the last state's accuracy train "
            f"{final['train']['acc'] * 100:.1f}% / held-out {final['held']['acc'] * 100:.1f}%, loss "
            f"{final['train']['loss']:.4f} / {final['held']['loss']:.4f}; {dep['seconds']:.0f}s (tree "
            f"{secs['tree']:.0f}, base {secs['base']:.0f}, decoding children {secs['decode']:.0f}, discriminators on them "
            f"{secs['score']:.0f}, buffers {secs['buffers']:.0f}, "
            f"training {secs['train']:.0f}); {(time.time() - began) / 3600:.2f} h in all")
        if d == args.stop_at:
            log(f"stopped after depth {d} (--stop-at); state saved for a resume")
            return

    # the lineages' full codes: samples of the final prior
    Zr = torch.cat([lat["val"].float().flatten(1), lat["test"].float().flatten(1)])[:args.judge_n].to(device)
    realj = torch.cat([Zr[i:i + 1000] - tree.code(Zr[i:i + 1000], K)[0].R for i in range(0, len(Zr), 1000)])
    z = fake.mean[:L][torch.randperm(L, device=device, generator=gen)[:args.judge_n]]
    _, nd = qa.nearest_dist(z[:500])
    torch.save({"shape": list(shape), "real": realj.half().cpu(), "depthstack": z.half().cpu()},
               os.path.join(out, "samples.pt"))
    near, _ = qa.nearest(z[:args.qa_n])
    shown.update(depth=K, fake=qa.decode(z[:args.qa_n]), real=near)
    refresh(force=True)
    log(f"done: {len(z)} full codes kept (median distance to the closest training image {nd.median().item():.4f}, "
        f"val images' {qa.val_nn:.4f}); {sum(r['kept'] for r in records['depths'])} discriminators in all; "
        f"{(time.time() - began) / 3600:.2f} h; {out}")


def plot(records: dict, shown: dict, path: str):
    fig = plt.figure(figsize=(16, 15))
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, 0.8))
    ax_k, ax_a = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_l, ax_t = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    ds = [r for r in records["depths"] if "train" in r]
    if ds:
        x = [r["depth"] for r in ds]
        ax_k.bar(x, [len(r["steps"]) for r in ds], color=GRID_BAR, width=1.0, label="steps tried")
        ax_k.bar(x, [r["kept"] for r in ds], color=COMPONENT_COLORS["val"], width=1.0, label="discriminators kept")
        ax_k.legend(frameon=False, labelcolor=INK, fontsize=8)
        for ax, key in ((ax_a, "acc"), (ax_l, "loss")):
            ax.plot(x, [r["train"][key] for r in ds], color=COMPONENT_COLORS["train"], linewidth=0.8,
                    label="train (buffer images)")
            ax.plot(x, [r["held"][key] for r in ds], color=COMPONENT_COLORS["val"], linewidth=0.8,
                    label="held-out (val images, held-out lineages)")
            ax.axhline(0.5 if key == "acc" else 2 * LN2, color=MUTED, linestyle="--", linewidth=0.8,
                       label="can't tell")
            ax.legend(frameon=False, labelcolor=INK, fontsize=8)
        bottom = np.zeros(len(ds))
        for part, color in (("tree", MUTED), ("base", COMPONENT_COLORS["test"]), ("decode", INK),
                            ("score", COMPONENT_COLORS["val"]), ("buffers", GRID_BAR),
                            ("train", COMPONENT_COLORS["train"])):
            ys = np.array([r["secs"].get(part, 0.0) for r in ds])
            ax_t.bar(x, ys, bottom=bottom, color=color, width=1.0,
                     label=dict(decode="decoding children", score="discriminators (sampling tokens)").get(part, part))
            bottom += ys
        busy = [(r["depth"], r["util"]) for r in ds if r.get("util") is not None]
        if busy:
            twin = ax_t.twinx()
            twin.plot(*zip(*busy), color=INK, linewidth=0.8)
            twin.set_ylim(0, 105)
            twin.set_ylabel("GPU % busy (line)", color=MUTED)
            twin.tick_params(colors=MUTED)
        ax_t.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    _style(ax_k, "Steps tried and discriminators kept per depth", "depth", "")
    _style(ax_a, "Accuracy at each depth (the depth's last best state; best constant shift)", "depth", "")
    _style(ax_l, "Loss at each depth (the depth's last best state; best constant shift)", "depth", "loss")
    _style(ax_t, "Seconds per depth by part", "depth", "seconds")
    ax_q = fig.add_subplot(grid[2, :])
    if shown:
        ax_q.imshow(_rows_grid([shown["fake"].numpy(), shown["real"].numpy()]), interpolation="nearest")
        ax_q.set_title(f"Sampled codes at depth {shown['depth']} (top) above val images' codes there "
                       f"(at the end: their closest training images)", loc="left", fontsize=11, color=INK)
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for side in ax_q.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
