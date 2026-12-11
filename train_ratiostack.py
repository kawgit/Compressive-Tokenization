"""A prior made of stacked per-depth discriminators (the user's spec of 11-19): no prior training at all.

    p_0 = the likelihood-trained RemPrior (--init, frozen)
    t_k = a discriminator trained on real codes against samples from p_k, a logit l_k(x_<=d) for every prefix depth d
    p_{k+1} = t_k / (1 - t_k) * p_k = exp(l_k) * p_k

applied a token at a time: at each depth d every one of the node's V children v is scored by the whole stack, and

    p_{k+1}(x_d = v | x_<d)  proportional to  p_0(v | x_<d) * exp(sum_{i <= k} l_i(x_<d, v))

(normalised over the V children: for discriminators optimal at every depth, l_i(x_<=d) = log p_data / p_i of the
prefix and this is exactly the spec's p_{k+1}, written autoregressively). No temperature, no cap: beta = 1.

Training (the user's rolling-buffer spec, 11-19): a buffer of --fake real codes (training images, cycled) and one
of as many sampled codes, each held as its decoded prefix images at --depths-per-code random depths. Every epoch the
oldest --rotate codes of each buffer are replaced (reals by the next training images, fakes by fresh samples from the
current p_k), then the discriminator (DepthResDisc: residual blocks with GroupNorm, a depth embedding per depth 1..K) takes one pass over the
buffers. A round ends once the loss on --held codes sampled fresh from p_k at the round's start (against val codes)
has not improved for --patience epochs (a fresh discriminator: after at least --min-disc-epochs); its best state joins
the stack (p_{k+1} = exp(l_k) p_k). The buffers carry over between rounds, so a round's first epochs still see the
last p_k's fakes until rotation replaces them (logged: the share of the buffer from the current p_k). The next
round's discriminator is fresh, or with --warm-start continues from this one. p_0: --init, a RemPrior, or uniform.

run.log: the scoring cost measured at the start; per sampling chunk the seconds in the base, decoding, the stack; a
line per discriminator epoch; per round the held-out accuracy by depth. run.png from the start, refreshed every 30 s.
Kept (artifacts/<job>/): discs/rNN.pt (the stack: each round's discriminator, in order), samples.pt (real val codes
and each round's held-out samples' full codes, float16: rejudge.py), records.json.

Run from the repo: python train_ratiostack.py --init artifacts/<remprior run>/prior.pt --bf16 --compile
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="p_0: a train_remprior.py prior.pt (frozen), or uniform (--tree)")
    p.add_argument("--tree", default=None, help="with --init uniform: the tree run")
    p.add_argument("--depths", type=int, default=None, help="the codes' depths (default: the prior's run's)")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--stack", default=None, help="resume: a run's discs/ folder (its rNN.pt in order) as the stack; "
                   "rounds continue from there")
    p.add_argument("--stack-n", type=int, default=None, help="only the stack's first this many discriminators")
    p.add_argument("--compact", type=int, default=0, help="> 0: train one discriminator to stand in for the --stack "
                   "(its summed logits on the children met while sampling this many codes from it), save it as "
                   "discs/r00.pt and stop")
    p.add_argument("--compact-depths", type=int, default=128, help="--compact: distinct depths kept per sampled code "
                   "(927: 8 a code, 75k nodes, overfit by epoch 21; the stack scores every depth while sampling anyway)")
    p.add_argument("--compact-data", default=None, help="--compact: a compact_data.pt saved by an earlier --compact run "
                   "(its sampled nodes reused instead of sampling again)")
    p.add_argument("--compact-arch", choices=("res", "sib"), default="res", help="--compact: the student's network "
                   "(sib: each child beside its difference from its siblings)")
    p.add_argument("--compact-patience", type=int, default=10, help="--compact: epochs without a closer student "
                   "(926: siblings decode to nearly the same image, so the student sits near its start for a while)")
    p.add_argument("--sample-only", type=int, default=0, help="> 0: only sample this many codes from the --stack's "
                   "p_k (and as many real val + test codes) to samples.pt, for rejudge.py")
    p.add_argument("--hours", type=float, default=None, help="no new round past this")
    p.add_argument("--fake", type=int, default=10000, help="the buffers' size: real and sampled codes each")
    p.add_argument("--rotate", type=int, default=1000, help="each epoch, this many of each buffer's oldest codes "
                   "are replaced (fakes by fresh samples from the current p_k, reals by other training images)")
    p.add_argument("--warm-start", action="store_true", help="each round's discriminator continues from the last "
                   "one's (default: fresh)")
    p.add_argument("--held", type=int, default=2000, help="more, held out (early stopping, the verdict, samples.pt)")
    p.add_argument("--depths-per-code", type=int, default=128, help="random prefix depths stored per buffered code "
                   "(the buffers' VRAM: more depths per code cost decoding only, more codes cost sampling)")
    p.add_argument("--real-pool-depths", type=int, default=128, help="every training image coded once at the start "
                   "to this many random depths; reals enter the buffer from that pool (coding 1000 images through "
                   "the tree each epoch took 7.5 s of a 25 s epoch, 867)")
    p.add_argument("--eval-every", type=int, default=32, help="held-out accuracy reported at every this many depths")
    p.add_argument("--train", type=int, default=None, help="real training images (default: all)")
    p.add_argument("--disc-channels", type=int, default=64)
    p.add_argument("--disc-batch", type=int, default=256)
    p.add_argument("--disc-lr", type=float, default=3e-4)
    p.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shift", type=int, default=0, help="the discriminator's batches also translated by up to this many "
                   "pixels (reflected at the edges)")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--check-steps", type=int, default=250, help="held-out loss also checked every this many steps "
                   "within an epoch, the best state kept at that grain (869 round 2: a 5000-step epoch overfit past "
                   "its best, so only the untrained net was kept)")
    p.add_argument("--min-disc-epochs", type=int, default=50)
    p.add_argument("--max-disc-epochs", type=int, default=300)
    p.add_argument("--chunk", type=int, default=1000, help="codes sampled at once")
    p.add_argument("--score-batch", type=int, default=8000, help="children's images decoded and scored at once")
    p.add_argument("--sample-draws", type=int, default=64, help="the base's draws per node")
    p.add_argument("--compile", action="store_true", help="the base's trunk, the decoder and the stack's "
                   "discriminators (for scoring children) through torch.compile (scoring 3.6x faster, 857)")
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
    log(f"=== train_ratiostack.py {time.strftime('%Y-%m-%d')} {vars(args)}")
    torch.manual_seed(args.seed)
    began = time.time()
    util = Utilization(device)

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    base: RemPrior | None = None
    if args.init == "uniform":
        assert args.tree, "--init uniform needs --tree"
        pargs: dict = dict(tree=args.tree)
    else:
        loaded, pargs = load_prior(args.init, device)
        assert isinstance(loaded, RemPrior), "--init: a RemPrior"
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
    S = args.depths_per_code
    evals = sorted(set(range(args.eval_every, K + 1, args.eval_every)) | {K})
    gen = torch.Generator(device).manual_seed(args.seed + 1)
    lmean = lat["mean"].to(device)[None, :, None, None]
    lstd = lat["std"].to(device)[None, :, None, None]
    qa.model.decoder.eval()
    for q_ in qa.model.decoder.parameters():
        q_.requires_grad_(False)
    decoder = torch.compile(qa.model.decoder) if args.compile else qa.model.decoder

    def images(z):
        """Latents [n, D] -> decoded images [n, 3, h, w] in [-1, 1] (the discriminators' input), no gradient."""
        with torch.no_grad():
            return (decoder(z.float().view(-1, C, H, W) / lat["scale"] * lstd + lmean).clamp(0, 1) * 2 - 1)

    @torch.no_grad()
    def image_cache(pre):
        """Prefixes pre [n, S', D] decoded once [n, S', 3, h, w] (float16): the discriminator's training inputs."""
        n, s_ = pre.shape[:2]
        flat = pre.view(n * s_, D)
        with amp():
            ishape = images(flat[:1]).shape[1:]
        out_ = torch.empty(n * s_, *ishape, dtype=torch.float16, device=device)
        for i in range(0, len(flat), args.score_batch):
            with amp():
                out_[i:i + args.score_batch] = images(flat[i:i + args.score_batch]).half()
        return out_.view(n, s_, *ishape)

    stack: list[torch.nn.Module] = []
    scorers: list = []  # (the stack's discriminators as children are scored: compiled with --compile)

    def push(net):
        stack.append(net)
        scorers.append(torch.compile(net) if args.compile else net)

    @torch.no_grad()
    def stack_logits(z, dep):
        """The stack's summed logit [n] for prefixes z [n, D] at depths dep [n] (1..K)."""
        tot = torch.zeros(len(z), device=device)
        for s in range(0, len(z), args.score_batch):
            with amp():
                img = images(z[s:s + args.score_batch])
                j = dep[s:s + args.score_batch] - 1
                for net in scorers:
                    tot[s:s + len(img)] += net(img, j).float()
        return tot

    @torch.no_grad()
    def sample(dep: torch.Tensor):
        """len(dep) codes from p_k (the current stack over the base): their prefixes [n, S', D] (float16) at depths
        dep [n, S'] (1..K) and their full codes [n, D]."""
        n = len(dep)
        pre = torch.zeros(n, dep.shape[1], D, dtype=torch.float16, device=device)
        full = torch.zeros(n, D, device=device)
        jw = torch.arange(Wn, device=device)
        t_start = time.time()
        for s in range(0, n, args.chunk):
            m = min(args.chunk, n - s)
            codes = Codes(tree, None, m, Wn)
            secs = [0.0, 0.0, 0.0]  # (base, stack, the rest)
            tc = time.time()
            for d in range(K):
                ta = time.time()
                codes.answers(d)
                assert codes.cands is not None and codes.parts is not None
                valid = (jw >= Wn - min(d, Wn)).expand(m, -1)
                dd = torch.full((m,), d, dtype=torch.long, device=device)
                x = NodeInputs(codes.cands.float(), codes.win.float(), valid, codes.mean.new_zeros(m, D),
                               dd.bool(), codes.mean, dd, codes.parts.float(), None)
                sync()
                tb = time.time()
                if base is not None:
                    with amp():
                        lg = base(x).float()
                else:
                    lg = torch.zeros(m, V, device=device)  # (uniform: log p_0 a constant)
                sync()
                secs[0] += time.time() - tb
                if stack:
                    tb = time.time()
                    kids = (codes.mean[:, None] + codes.cands.float()).view(m * V, D)
                    lg = lg + stack_logits(kids, torch.full((m * V,), d + 1, device=device)).view(m, V)
                    sync()
                    secs[1] += time.time() - tb
                token = torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]
                codes.descend(token)
                hit = (dep[s:s + m] == d + 1).nonzero()
                if len(hit):
                    pre[s + hit[:, 0], hit[:, 1]] = codes.mean[hit[:, 0]].half()
                secs[2] += time.time() - ta
            full[s:s + m] = codes.mean
            log.detail(f"    sampling: {s + m} of {n} codes, {time.time() - t_start:.0f}s; this chunk {time.time() - tc:.1f}s "
                       f"({secs[0]:.1f}s in the base, {secs[1]:.1f}s decoding and scoring {m * V} children a depth "
                       f"through {len(stack)} discriminators)")
        return pre, full

    @torch.no_grad()
    def real_prefixes(X, dep):
        """Real images X [n, D] coded by the tree: their reconstructions [n, S', D] (float16) at depths dep."""
        pre = torch.zeros(len(X), dep.shape[1], D, dtype=torch.float16, device=device)
        for s in range(0, len(X), 500):
            _, shots = tree.code(X[s:s + 500], K, snapshots=set(range(1, K + 1)))
            allp = torch.stack([shots[c] for c in range(1, K + 1)], 1).to(device)  # [m, K, D]
            pre[s:s + 500] = allp.gather(1, (dep[s:s + 500] - 1)[..., None].expand(-1, -1, D))
            del allp, shots
        return pre

    def rand_depths(n, k):
        return torch.randint(1, K + 1, (n, k), device=device, generator=gen)

    def load_stack():
        files = sorted(x for x in os.listdir(args.stack) if x.startswith("r") and x.endswith(".pt"))
        for f in files[:args.stack_n]:
            saved = torch.load(os.path.join(args.stack, f), map_location=device, weights_only=False)
            net = make_disc(K, saved["args"]["disc_channels"], saved.get("arch", "plain")).to(device).eval()
            net.load_state_dict(saved["state_dict"])
            for q_ in net.parameters():
                q_.requires_grad_(False)
            push(net)

    if args.sample_only:
        # --sample-only: codes from p_k for a fixed judge (rejudge.py), beside real val + test codes
        assert args.stack, "--sample-only needs --stack"
        load_stack()
        key = f"p{len(stack)}"
        log(f"sampling {args.sample_only} codes from {key} ({len(stack)} discriminators from {args.stack} over the base)")
        Zr = torch.cat([lat["val"].float().flatten(1), lat["test"].float().flatten(1)])[:args.sample_only].to(device)
        real = torch.cat([Zr[i:i + 1000] - tree.code(Zr[i:i + 1000], K)[0].R for i in range(0, len(Zr), 1000)])
        zs = []
        for s in range(0, args.sample_only, 3000):
            _, z = sample(torch.full((min(3000, args.sample_only - s), 1), K, device=device))
            zs.append(z)
            if s == 0:
                near, _ = qa.nearest(z[:args.qa_n])
                plot(dict(rounds=[], disc_epochs=[], evals=evals), dict(round=len(stack), images=qa.decode(z[:args.qa_n]),
                                                                    nearest=near), os.path.join(out, "run.png"))
            log(f"  {s + len(z)} of {args.sample_only} codes, {(time.time() - began) / 60:.1f} min")
        z = torch.cat(zs)
        _, nd = qa.nearest_dist(z[:500])
        torch.save({"shape": list(shape), "real": real.half().cpu(), key: z.half().cpu()},
                   os.path.join(out, "samples.pt"))
        log(f"{len(z)} codes from {key}; median distance to the closest training image {nd.median().item():.4f} "
            f"(val images' {qa.val_nn:.4f}); done in {(time.time() - began) / 60:.1f} min; {out}")
        return

    if args.compact:
        # --compact: one discriminator trained to stand in for the whole --stack (its summed logits on the children
        # the stack's own samples visit), saved as out/discs/r00.pt; sample from it with --sample-only --stack
        assert args.stack, "--compact needs --stack"
        load_stack()
        Sc = args.compact_depths
        nodes_z, nodes_t, nodes_d, nodes_c = [], [], [], []  # (children's latents [V, D] float16, logits, depth, code)
        nimg = None  # (compact_data.pt files from before 11-21 hold decoded images instead of latents, and no code ids)
        jw = torch.arange(Wn, device=device)
        tc = time.time()
        if args.compact_data:
            saved = torch.load(args.compact_data, map_location=device)
            nodes_t, nodes_d = [saved["target"]], [saved["depth"]]
            if "img" in saved:
                nimg = saved["img"]
            else:
                nodes_z, nodes_c = [saved["z"]], [saved["code"]]
            log(f"compact: {len(saved['target'])} nodes loaded from {args.compact_data}")
        with torch.no_grad():
            for s in range(0, 0 if args.compact_data else args.compact, args.chunk):
                m = min(args.chunk, args.compact - s)
                codes = Codes(tree, None, m, Wn)
                pick = torch.rand(m, K, device=device, generator=gen).argsort(1)[:, :Sc] + 1  # (distinct depths)
                for d in range(K):
                    codes.answers(d)
                    assert codes.cands is not None and codes.parts is not None
                    if base is not None:
                        valid = (jw >= Wn - min(d, Wn)).expand(m, -1)
                        dd = torch.full((m,), d, dtype=torch.long, device=device)
                        x = NodeInputs(codes.cands.float(), codes.win.float(), valid, codes.mean.new_zeros(m, D),
                                       dd.bool(), codes.mean, dd, codes.parts.float(), None)
                        with amp():
                            lg = base(x).float()
                    else:
                        lg = torch.zeros(m, V, device=device)
                    kz = (codes.mean[:, None] + codes.cands.float()).view(m * V, D)
                    kid = images(kz)
                    tot = torch.zeros(m * V, device=device)
                    j = torch.full((m * V,), d, dtype=torch.long, device=device)
                    for b in range(0, m * V, args.score_batch):
                        with amp():
                            for net in scorers:
                                tot[b:b + args.score_batch] += net(kid[b:b + args.score_batch], j[b:b + args.score_batch]).float()
                    tl = tot.view(m, V)
                    rows = (pick == d + 1).any(1).nonzero()[:, 0]
                    if len(rows):
                        nodes_z.append(kz.view(m, V, D)[rows].half())
                        nodes_t.append(tl[rows])
                        nodes_d.append(torch.full((len(rows),), d + 1, device=device))
                        nodes_c.append(s + rows)
                    codes.descend(torch.multinomial((lg + tl).softmax(-1), 1, generator=gen)[:, 0])
                log.detail(f"    compact: {s + m} of {args.compact} codes sampled from p_{len(stack)}, "
                           f"{(time.time() - tc) / 60:.1f} min")
        nt, nd_ = torch.cat(nodes_t), torch.cat(nodes_d)
        nz = torch.cat(nodes_z) if nimg is None else None
        if not args.compact_data:
            assert nz is not None
            torch.save(dict(z=nz, target=nt, depth=nd_, code=torch.cat(nodes_c), stack=args.stack, stack_n=len(stack)),
                       os.path.join(out, "compact_data.pt"))
        N = len(nt)
        if nz is not None:  # (held out by code, a code's nodes being alike: every 20th code, at most 8000 of its nodes)
            nc = torch.cat(nodes_c)
            hold, trn = (nc % 20 == 0).nonzero()[:, 0], (nc % 20 != 0).nonzero()[:, 0]
            hold = hold[torch.randperm(len(hold), device=device, generator=gen)[:8000]]
        else:
            perm = torch.randperm(N, device=device, generator=gen)
            hold, trn = perm[:N // 20], perm[N // 20:]

        def inputs(r):
            """Nodes r's children's images [len(r) V, 3, h, w], node-major."""
            if nimg is not None:
                return nimg[r].flatten(0, 1).float()
            assert nz is not None
            with amp():
                return images(nz[r].flatten(0, 1)).float()

        def centred(x):
            return x - x.mean(-1, keepdim=True)

        def fidelity(net):
            """Held-out nodes: KL(stack tilt || student tilt) and the stack tilt's KL from uniform (its scale)."""
            net.eval()
            kl, scale = 0.0, 0.0
            with torch.no_grad():
                for b in range(0, len(hold), 256):
                    r = hold[b:b + 256]
                    with amp():
                        pr = net(inputs(r), (nd_[r] - 1).repeat_interleave(V)).float().view(-1, V)
                    lt, lp = nt[r].log_softmax(-1), pr.log_softmax(-1)
                    kl += (lt.exp() * (lt - lp)).sum().item()
                    scale += (lt.exp() * (lt + math.log(V))).sum().item()
            return kl / len(hold), scale / len(hold)

        student = make_disc(K, args.disc_channels, args.compact_arch).to(device)
        sopt = torch.optim.AdamW(student.parameters(), lr=args.disc_lr, weight_decay=0.01)
        k0, scale = fidelity(student)
        best = (k0, 0, copy.deepcopy(student.state_dict()))
        log(f"compact: {N} nodes ({len(trn)} training, {len(hold)} held out; epochs of {min(len(trn), 80000)}) from "
            f"{args.compact} codes of p_{len(stack)} "
            f"in {(time.time() - tc) / 60:.1f} min; the stack's tilt is KL {scale:.4f} nats a node from uniform; an "
            f"untrained student's KL from it {k0:.4f}")
        e = 0
        for e in range(1, 151):  # (an epoch: 80k training nodes, about 927's whole set, so patience reads the same)
            te = time.time()
            student.train()
            order = trn[torch.randperm(len(trn), device=device, generator=gen)[:80000]]
            tl_ = torch.zeros((), device=device)
            nb = 0
            for b in range(0, len(order), 64):
                r = order[b:b + 64]
                img = inputs(r)  # (no augmentation: the student reproduces the stack on these inputs)
                with amp():
                    pr = student(img, (nd_[r] - 1).repeat_interleave(V)).float().view(-1, V)
                loss = (centred(pr) - centred(nt[r])).square().mean()
                sopt.zero_grad(set_to_none=True)
                loss.backward()
                sopt.step()
                tl_ += loss.detach()
                nb += 1
            k, _ = fidelity(student)
            better = k < best[0]
            if better:
                best = (k, e, copy.deepcopy(student.state_dict()))
            log(f"  compact epoch {e}: training centred mse {tl_.item() / nb:.4f}; held-out KL(stack || student) {k:.4f}"
                f"{' *' if better else '  '} of the tilt's {scale:.4f}; {time.time() - te:.0f}s")
            if e - best[1] >= args.compact_patience:
                break
        student.load_state_dict(best[2])
        torch.save(dict(state_dict=student.state_dict(), K=K, arch=args.compact_arch, args=vars(args), compacted=args.stack,
                        compacted_n=len(stack)), os.path.join(out, "discs", "r00.pt"))
        log(f"compact: student kept from epoch {best[1]}: held-out KL(stack || student) {best[0]:.4f} nats a node, "
            f"{best[0] / max(scale, 1e-9) * 100:.1f}% of the tilt's own; saved {os.path.join(out, 'discs', 'r00.pt')}; "
            f"done in {(time.time() - began) / 60:.1f} min")
        return

    t0 = time.time()
    Xtr = lat["train"].flatten(1)[:args.train].float().to(device)
    Xva = lat["val"].flatten(1)[:args.held].float().to(device)
    ev = torch.tensor(evals, device=device)
    dep_va = torch.cat([ev.expand(len(Xva), -1), rand_depths(len(Xva), 1)], 1)  # (the eval depths, then a random one)
    real_va = real_prefixes(Xva, dep_va)
    real_full = real_va[:, len(evals) - 1].float()  # (depth K)
    log(f"real: {len(Xva)} val images coded to {len(evals)} eval depths and a random one; {time.time() - t0:.0f}s; "
        f"tree {pargs['tree']}, {K} depths, V = {V}, latents {shape}; p_0 {args.init}")

    # the scoring cost, measured once with a throwaway discriminator: one depth's children for a chunk
    probe = make_disc(K, args.disc_channels).to(device).eval()
    push(probe)
    z_ = real_va[:, 0].float().repeat(-(-args.chunk // len(real_va)), 1)[:args.chunk].repeat_interleave(V, 0)
    d_ = torch.full((len(z_),), K, device=device)
    stack_logits(z_, d_)
    sync()
    tp = time.time()
    for _ in range(3):
        stack_logits(z_, d_)
    sync()
    per_disc = (time.time() - tp) / 3
    stack.clear()
    scorers.clear()
    log(f"scoring cost: {len(z_)} children's images decoded and scored by one discriminator in {per_disc:.3f}s; so "
        f"about {per_disc * K / 60:.1f} min per {args.chunk} codes per discriminator in the stack, besides the base")

    records: dict = dict(args=vars(args), K=K, V=V, evals=evals, rounds=[], disc_epochs=[])
    shown: dict = {}
    last_plot = [0.0]

    def refresh(force=False):
        if force or time.time() - last_plot[0] >= 30:
            last_plot[0] = time.time()
            with open(os.path.join(out, "records.json.tmp"), "w") as f:
                json.dump(records, f)
            os.replace(os.path.join(out, "records.json.tmp"), os.path.join(out, "records.json"))
            plot(records, shown, os.path.join(out, "run.png"))

    first = 0
    if args.stack:
        load_stack()
        first = len(stack)
        log(f"resumed: {first} discriminators from {args.stack}; rounds continue at {first}")
    refresh(force=True)

    # the buffers (the user's 11-19 spec): B codes each, real and sampled, each held as its decoded prefix images at
    # S random depths; each epoch the oldest --rotate of each are replaced (a ring: slot `head` is the oldest)
    B, R = args.fake, args.rotate
    real_order = torch.randperm(len(Xtr), device=device, generator=gen)
    real_next = [0]  # (the next training image to enter the reals buffer, cycling through real_order)
    t0 = time.time()
    P = max(S, args.real_pool_depths)
    pool_dep = rand_depths(len(Xtr), P)
    pool_pre = real_prefixes(Xtr, pool_dep)  # [n, P, D] float16
    log(f"real pool: {len(Xtr)} training images coded to {P} random depths each "
        f"({pool_pre.numel() * 2 / 2**30:.1f} GiB) in {time.time() - t0:.0f}s")

    def new_reals(n):
        idx = real_order[(real_next[0] + torch.arange(n, device=device)) % len(Xtr)]
        real_next[0] = (real_next[0] + n) % len(Xtr)
        cols = torch.rand(n, P, device=device, generator=gen).argsort(1)[:, :S]  # (S of the image's P depths)
        dep = pool_dep[idx[:, None], cols]
        return image_cache(pool_pre[idx[:, None], cols]), dep

    def new_fakes(n):
        dep = rand_depths(n, S)
        pre, _ = sample(dep)
        return image_cache(pre), dep

    t0 = time.time()
    real_img, real_dep = new_reals(B)
    t1 = time.time()
    fk_img, fk_dep = new_fakes(B)
    fk_round = torch.full((B,), first, device=device)  # (the round each buffered fake was sampled in)
    head = [0]
    log(f"buffers: {B} real codes ({t1 - t0:.0f}s) and {B} codes from p_{first} ({time.time() - t1:.0f}s), "
        f"{S} prefix depths each ({(real_img.numel() + fk_img.numel()) * 2 / 2**30:.1f} GiB of images); each epoch the "
        f"oldest {R} of each replaced")

    def rotate(k, fk_img, fk_dep):
        """Replace each buffer's oldest R codes: reals by the next training images, fakes by fresh codes from p_k."""
        if R <= 0:
            return 0.0, 0.0
        slots = (head[0] + torch.arange(R, device=device)) % B
        ta = time.time()
        img, dep = new_reals(R)
        real_img[slots], real_dep[slots] = img, dep
        tb = time.time()
        img, dep = new_fakes(R)
        fk_img[slots], fk_dep[slots] = img, dep
        fk_round[slots] = k
        head[0] = (head[0] + R) % B
        return tb - ta, time.time() - tb

    samples_out: dict = dict(shape=list(shape), real=real_full.half().cpu())
    disc = make_disc(K, args.disc_channels).to(device)
    dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
    hr = len(evals)  # (the held-out examples: each code's random depth, column hr)

    @torch.no_grad()
    def logits_of(pre, deps, cols, net):
        """net's logits [n, len(cols)] for prefixes pre [n, S', D] at columns cols (depths deps [n, S'])."""
        net.eval()
        outs = []
        for c in cols:
            with amp():
                outs.append(torch.cat([net(images(pre[s:s + 4000, c]), deps[s:s + 4000, c] - 1).float()
                                       for s in range(0, len(pre), 4000)]))
        return torch.stack(outs, 1)

    for k in range(first, args.rounds):
        if args.hours is not None and time.time() - began > args.hours * 3600:
            log(f"past {args.hours} h: done")
            break
        tr = time.time()
        if k > first:  # (the user: the fakes buffer cleared after a round, refilled from the new p_k)
            fk_img, fk_dep = new_fakes(B)
            fk_round.fill_(k)
            log(f"round {k}: the fakes buffer refilled with {B} codes from p_{k} in {(time.time() - tr) / 60:.1f} min")
        th = time.time()
        dep_h = torch.cat([ev.expand(args.held, -1), rand_depths(args.held, 1)], 1)
        fh, fh_full = sample(dep_h)  # (held out: fresh from p_k, for early stopping and the verdict)
        near, nd = qa.nearest(fh_full[:args.qa_n])
        shown.update(round=k, images=qa.decode(fh_full[:args.qa_n]), nearest=near)
        samples_out[f"r{k}"] = fh_full.half().cpu()
        torch.save(samples_out, os.path.join(out, "samples.pt"))
        _, nd_all = qa.nearest_dist(fh_full[:500])
        log(f"round {k}: {args.held} held-out codes from p_{k} ({len(stack)} discriminators over the base) in "
            f"{(time.time() - th) / 60:.1f} min; their median distance to the closest training image "
            f"{nd_all.median().item():.4f} (val images' {qa.val_nn:.4f})")
        refresh(force=True)

        def held_out(net):
            lr_ = logits_of(real_va, dep_va, [hr], net)[:, 0]
            lf_ = logits_of(fh, dep_h, [hr], net)[:, 0]
            loss = (F.softplus(-lr_).mean() + F.softplus(lf_).mean()).item()
            acc = 0.5 * (((lr_ > 0).float() + 0.5 * (lr_ == 0).float()).mean() +  # (a tie: half right)
                         ((lf_ < 0).float() + 0.5 * (lf_ == 0).float()).mean()).item()
            return dict(loss=loss, acc=acc, logit_real=lr_.mean().item(), logit_fake=lf_.mean().item())

        def by_depth(net):
            lr_ = logits_of(real_va, dep_va, range(len(evals)), net)
            lf_ = logits_of(fh, dep_h, range(len(evals)), net)
            return (0.5 * (((lr_ > 0).float() + 0.5 * (lr_ == 0).float()).mean(0) +
                           ((lf_ < 0).float() + 0.5 * (lf_ == 0).float()).mean(0))).tolist()

        prev_acc = by_depth(stack[-1]) if stack else None  # (the last round's discriminator on this round's samples)
        fresh_disc = k == first or not args.warm_start
        if fresh_disc and k > first:
            disc = make_disc(K, args.disc_channels).to(device)
            dopt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=0.01)
        h0 = held_out(disc)
        best = (h0["loss"], 0, copy.deepcopy(disc.state_dict()), h0)
        records["disc_epochs"].append(dict(round=k, e=0, train=None, **h0))
        if prev_acc is not None:
            log(f"round {k}: the last round's discriminator on p_{k}'s held-out samples: full-code accuracy "
                f"{prev_acc[-1] * 100:.1f}%" + (f" (on p_{k - 1}'s: {records['rounds'][-1]['acc'][-1] * 100:.1f}%)"
                                                if records["rounds"] else ""))
        min_epochs = args.min_disc_epochs if fresh_disc else 0
        e = 0
        for e in range(1, args.max_disc_epochs + 1):
            te = time.time()
            t_real, t_fake = rotate(k, fk_img, fk_dep)
            tt = time.time()
            disc.train()
            N = B * S  # (an epoch: every stored prefix of every buffered code, real and fake, once)
            fo = torch.randperm(N, device=device)
            ro = torch.randperm(N, device=device)
            tl = torch.zeros((), device=device)
            nb = 0
            sum_f = torch.zeros(B, device=device)  # (each slot's training logits summed this epoch, by age below)
            sum_r = torch.zeros(B, device=device)
            for s in range(0, N, args.disc_batch):
                fi, ri = fo[s:s + args.disc_batch], ro[s:s + args.disc_batch]
                fs, fc, rs, rc = fi // S, fi % S, ri // S, ri % S
                with amp():
                    x = augment(torch.cat([real_img[rs, rc], fk_img[fs, fc]]).float(), args.flip, args.shift)
                    j = torch.cat([real_dep[rs, rc], fk_dep[fs, fc]]) - 1
                    y = torch.cat([torch.ones(len(ri)), torch.zeros(len(fi))]).to(device)
                    lo = disc(x, j).float()
                    loss = F.binary_cross_entropy_with_logits(lo, y) * 2
                sum_r.index_add_(0, rs, lo[:len(ri)].detach())
                sum_f.index_add_(0, fs, lo[len(ri):].detach())
                dopt.zero_grad(set_to_none=True)
                loss.backward()
                dopt.step()
                tl += loss.detach()
                nb += 1
                if args.check_steps > 0 and nb % args.check_steps == 0 and s + args.disc_batch < N:
                    hc = held_out(disc)
                    disc.train()
                    if hc["loss"] < best[0]:
                        best = (hc["loss"], round(e - 1 + (s + args.disc_batch) / N, 2), copy.deepcopy(disc.state_dict()),
                                hc)
                    log.detail(f"    round {k} epoch {e} step {nb}: held-out {hc['loss']:.4f} accuracy "
                               f"{hc['acc'] * 100:.1f}% (best {best[0]:.4f} at epoch {best[1]})")
            tl = tl.item()
            t_train = time.time() - tt
            age = (torch.arange(B, device=device) - head[0]) % B  # (0: the oldest slot, B - 1: the newest)
            bins = 20
            ab = age * bins // B
            by_age = dict(fake=[(sum_f[ab == i] / S).mean().item() for i in range(bins)],
                          real=[(sum_r[ab == i] / S).mean().item() for i in range(bins)])
            th = time.time()
            h = held_out(disc)
            t_eval = time.time() - th
            better = h["loss"] < best[0]
            if better:
                best = (h["loss"], e, copy.deepcopy(disc.state_dict()), h)
            cur = (fk_round == k).float().mean().item()
            records["disc_epochs"].append(dict(round=k, e=e, train=tl / nb, cur=cur, by_age=by_age, util=util.mean(te),
                                               timing=dict(reals=t_real, fakes=t_fake, train=t_train, eval=t_eval),
                                               **h))
            log(f"  round {k} discriminator epoch {e}: train loss {tl / nb:.4f}, held-out {h['loss']:.4f}"
                f"{' *' if better else '  '} accuracy {h['acc'] * 100:.1f}% (logits real {h['logit_real']:.2f}, "
                f"fake {h['logit_fake']:.2f}); fakes from p_{k}: {cur * 100:.0f}% of the buffer; {time.time() - te:.1f}s "
                f"({t_real:.1f}s coding reals, {t_fake:.1f}s sampling fakes, {t_train:.1f}s training)")
            refresh()
            if e - best[1] >= args.patience and e >= min_epochs:
                break
        disc.load_state_dict(best[2])
        frozen = copy.deepcopy(disc).eval()
        for q_ in frozen.parameters():
            q_.requires_grad_(False)
        acc = by_depth(frozen)
        records["rounds"].append(dict(round=k, acc=acc, prev_acc=prev_acc, best_epoch=best[1], epochs=e,
                                      held=best[3], nn_dist=nd_all.median().item(),
                                      minutes=(time.time() - tr) / 60))
        torch.save(dict(state_dict=frozen.state_dict(), K=K, arch=getattr(frozen, "arch", "plain"), args=vars(args)),
                   os.path.join(out, "discs", f"r{k:02d}.pt"))
        if args.stack and os.path.abspath(args.stack) != os.path.abspath(os.path.join(out, "discs")):
            for i, net in enumerate(stack[:first]):  # (the resumed stack beside the new ones: one discs/ folder)
                if not os.path.exists(os.path.join(out, "discs", f"r{i:02d}.pt")):
                    torch.save(dict(state_dict=net.state_dict(), K=K, arch=getattr(net, "arch", "plain"),
                                    args=vars(args)),
                               os.path.join(out, "discs", f"r{i:02d}.pt"))
        push(frozen)  # (prior.grow: p_{k+1} = exp(l_k) p_k)
        refresh(force=True)
        show = [i for i, c in enumerate(evals) if c % max(1, K // 8) == 0 or c == K]
        log(f"round {k} done in {(time.time() - tr) / 60:.1f} min: the discriminator tells p_{k} from the data "
            f"with held-out accuracy {best[3]['acc'] * 100:.1f}% (random depths; epoch {best[1]} of {e}"
            f"{', warm' if not fresh_disc else ''}); by depth "
            + ", ".join(f"{evals[i]}: {acc[i] * 100:.1f}%" for i in show) + f"; the stack now {len(stack)}")
    log(f"done in {(time.time() - began) / 60:.1f} min; {out}")


def plot(records: dict, shown: dict, path: str):
    fig = plt.figure(figsize=(16, 18))
    grid = fig.add_gridspec(4, 2, height_ratios=(1, 1, 1, 0.8))
    ax_t, ax_g = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    ax_d, ax_a = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_c, ax_l = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    de = records["disc_epochs"]
    if de:
        x = list(range(len(de)))
        ax_d.plot([i - 0.5 for i in x], [math.nan if r["train"] is None else r["train"] for r in de],
                  color=COMPONENT_COLORS["train"], linewidth=1.0, label="training (the epoch's mean: at its middle)")
        ax_d.plot(x, [r["loss"] for r in de], color=COMPONENT_COLORS["val"], linewidth=1.0, label="held-out")
        ax_l.plot(x, [r["logit_real"] for r in de], color=COMPONENT_COLORS["val"], linewidth=1.0, label="real")
        ax_l.plot(x, [r["logit_fake"] for r in de], color=COMPONENT_COLORS["test"], linewidth=1.0, label="p_k's samples")
        for ax in (ax_d, ax_l):
            for j, r in enumerate(de):
                if r["e"] == 0 and j:
                    ax.axvline(j - 0.5, color=MUTED, linestyle=":", linewidth=0.8)
        ax_d.axhline(2 * LN2, color=MUTED, linestyle="--", linewidth=0.8, label="2 ln 2 (can't tell)")
        ax_d.legend(frameon=False, labelcolor=INK, fontsize=8)
        ax_l.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_d, "Discriminator loss by epoch (dotted: a new round)", "epoch", "loss")
    _style(ax_l, "Held-out mean logit by epoch", "epoch", "logit")
    rs = records["rounds"]
    if rs:
        k = [r["round"] for r in rs]
        ax_a.plot(k, [r["acc"][-1] for r in rs], color=COMPONENT_COLORS["val"], marker="o", markersize=4,
                  linewidth=1.0, label="full code: a fresh discriminator against p_k")
        pk = [(r["round"], r["prev_acc"][-1]) for r in rs if r["prev_acc"] is not None]
        if pk:
            ax_a.plot([a for a, _ in pk], [b for _, b in pk], color=COMPONENT_COLORS["test"], marker="o", markersize=4,
                      linewidth=1.0, label="full code: round k-1's discriminator against p_k")
        cmap = plt.get_cmap("viridis")
        for i, r in enumerate(rs):
            ax_c.plot(records["evals"], r["acc"], color=cmap(i / max(1, len(rs) - 1)), linewidth=1.0,
                      marker=".", label=f"p_{r['round']}")
        ax_c.legend(frameon=False, labelcolor=INK, fontsize=8)
    for ax in (ax_a, ax_c):
        ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=0.8, label="can't tell" if ax is ax_a else None)
    ax_a.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(ax_a, "Held-out accuracy telling p_k from the data, by round", "round k", "")
    _style(ax_c, "Held-out accuracy by prefix depth (a fresh discriminator)", "depth", "")
    timed = [(i, r) for i, r in enumerate(records["disc_epochs"]) if "timing" in r]
    if timed:
        xs = np.array([i for i, _ in timed])
        bottom = np.zeros(len(timed))
        for part, color in (("fakes", COMPONENT_COLORS["test"]), ("reals", COMPONENT_COLORS["val"]),
                            ("train", COMPONENT_COLORS["train"]), ("eval", MUTED)):
            ys = np.array([r["timing"][part] for _, r in timed])
            ax_t.bar(xs, ys, bottom=bottom, color=color, width=1.0, label={"fakes": "sampling fakes from p_k",
                     "reals": "coding reals", "train": "training", "eval": "held-out"}[part])
            bottom += ys
        busy = [(i, r["util"]) for i, r in timed if r.get("util") is not None]
        if busy:
            twin = ax_t.twinx()
            twin.plot(*zip(*busy), color=INK, linewidth=1.0)
            twin.set_ylim(0, 105)
            twin.set_ylabel("GPU % busy (line)", color=MUTED)
            twin.tick_params(colors=MUTED)
        ax_t.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
        aged = [r for _, r in timed if r.get("by_age")][-6:]
        for n, r in enumerate(aged):
            last = n == len(aged) - 1
            xa = (np.arange(len(r["by_age"]["fake"])) + 0.5) / len(r["by_age"]["fake"])
            ax_g.plot(xa, r["by_age"]["fake"], color=COMPONENT_COLORS["test"], linewidth=2.0 if last else 0.8,
                      alpha=1.0 if last else 0.25 + 0.1 * n, label="fakes" if last else None)
            ax_g.plot(xa, r["by_age"]["real"], color=COMPONENT_COLORS["val"], linewidth=2.0 if last else 0.8,
                      alpha=1.0 if last else 0.25 + 0.1 * n, label="reals" if last else None)
        if aged:
            ax_g.axhline(0, color=MUTED, linestyle="--", linewidth=0.8)
            ax_g.legend(frameon=False, labelcolor=INK, fontsize=8)
            ax_g.set_title(f"Training logit by age in the buffer (round {aged[-1]['round']} epoch {aged[-1]['e']}; "
                           f"faint: the epochs before)", loc="left", fontsize=11, color=INK)
    _style(ax_t, "Seconds per epoch by part (all rounds)", "epoch", "seconds")
    _style(ax_g, ax_g.get_title() or "Training logit by age in the buffer", "age in the buffer (0: oldest, 1: newest)",
           "mean logit")
    ax_q = fig.add_subplot(grid[3, :])
    if shown:
        pics = shown["images"].numpy()
        near = shown["nearest"].numpy()
        ax_q.imshow(_rows_grid([pics, near]), interpolation="nearest")
        ax_q.set_title(f"p_{shown['round']}'s samples (top) above their closest training images", loc="left",
                       fontsize=11, color=INK)
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for side in ax_q.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
