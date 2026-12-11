"""A base flow for train_joint_rounds.py --decoder cellcorr (the user's, 12-09: our own in place of 954, which is on SCC
only and trained on our val split too): 954's flow-matching recipe (train_discflow.py --mode fm, 11-29) on CIFAR-10's
45k training split alone, data-parallel on --gpus GPUs.

Recipe (954's): DDPM's CIFAR U-Net at width --ch (dvae/unet.py), x_t = t z + (1 - t) x0, the network predicts x0 - z at
t ~ logit-normal(0, 1), images mirrored at random, Adam, gradients clipped to norm 1, bf16, a weight average (EMA) for
evaluation and the saved network. Changed for the GPUs: each GPU takes --batch images a step (--gpus x --batch a step),
the learning rate --lr (954: 2e-4 at 128 a step) after --warmup steps, and the EMA's decay per step --ema ^ (images a
step / 128), so it averages over as many images as 954's did.

Every --eval-seconds: the EMA's flow-matching loss on the val split's 5000 images (noise fixed; t at the logit-normal's
quantiles, so it weighs times as training does), and 64 samples by --sample-steps Heun steps (QA). The phase stops at
--minutes or after --patience evaluations without a lower val loss; the lowest val loss's EMA is the one kept.

Kept (artifacts/<job>/): run.log (+ run.full.log), run.png (train and val loss; the newest samples), state.pt (the best
EMA as {"ema": ...}, what --base reads), latest.pt (the networks, optimizer and step, to resume with --resume).

Run from the repo: python train_base.py --gpus 8
"""

import argparse
import copy
import datetime
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.multiprocessing.spawn import spawn  # noqa: E402

from dvae.artifacts import artifact  # noqa: E402
from dvae.data import load_images  # noqa: E402
from dvae.logs import RunLog  # noqa: E402
from dvae.unet import UNet  # noqa: E402

BLUE, ORANGE = "#0072B2", "#E69F00"  # (Okabe-Ito: the user is red-green color blind)


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", type=int, default=1, help="data-parallel GPUs (1: no process group; 0: the CPU)")
    p.add_argument("--ch", type=int, default=96, help="the U-Net's width (954's: 96)")
    p.add_argument("--batch", type=int, default=128, help="images a GPU a step")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup", type=int, default=1000, help="steps of linear learning-rate warmup")
    p.add_argument("--ema", type=float, default=0.9999, help="the EMA's decay per 128 images (954's per step)")
    p.add_argument("--minutes", type=float, default=90.0, help="training budget")
    p.add_argument("--eval-seconds", type=float, default=120.0)
    p.add_argument("--patience", type=int, default=10, help="evaluations without a lower val loss before stopping")
    p.add_argument("--val-n", type=int, default=5000)
    p.add_argument("--sample-steps", type=int, default=16)
    p.add_argument("--resume", default=None, help="a latest.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main(rank: int, args: argparse.Namespace, out: str) -> None:
    G = max(args.gpus, 1)
    cuda = args.gpus > 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    if G > 1:
        for k_, v_ in dict(NCCL_P2P_DISABLE="1", NCCL_SHM_DISABLE="1", NCCL_SOCKET_IFNAME="lo",
                           NCCL_ALGO="Ring").items():  # (this box's NCCL: sockets only, as train_joint_rounds.py's
            os.environ.setdefault(k_, v_)  # --ddp-sockets)
        dist.init_process_group("nccl" if cuda else "gloo", init_method="file://" + os.path.abspath(os.path.join(out, ".ddp_init")),
                                rank=rank, world_size=G, timeout=datetime.timedelta(minutes=10))
    lead = rank == 0
    log = RunLog(os.path.join(out, "run.log"), device) if lead else None

    def say(msg: str) -> None:
        if log is not None:
            log(msg)

    say(f"=== train_base.py {time.strftime('%Y-%m-%d')} {vars(args)} {{'device': {device!r}, 'world': {G}}}")
    began = time.time()
    bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8

    def amp():
        return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=cuda)

    train = load_images("cifar10", "train", args.data_root).to(device)  # (the 45k training split only)
    val = load_images("cifar10", "val", args.data_root)[:args.val_n].to(device).float() / 127.5 - 1
    say(f"{len(train)} training images (CIFAR-10's train split, mirrored at random), {len(val)} val images; "
        f"{G} GPU(s) x {args.batch} = {G * args.batch} images a step")
    gen = torch.Generator(device).manual_seed(args.seed * 1000 + rank)

    def batch(n: int) -> torch.Tensor:
        x = train[torch.randint(0, len(train), (n,), device=device, generator=gen)].float() / 127.5 - 1
        flip = torch.rand(n, device=device, generator=gen) < 0.5
        return torch.where(flip[:, None, None, None], x.flip(3), x)

    torch.manual_seed(args.seed)  # (the same initial weights on every rank)
    net = UNet(args.ch).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    say(f"U-Net width {args.ch}: {sum(q.numel() for q in net.parameters()) / 1e6:.2f}M parameters")
    run = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank] if cuda else None) if G > 1 else net
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)  # (fp16 GPUs without bf16: loss scaling)
    decay = args.ema ** (G * args.batch / 128)
    state: dict = dict(step=0, minutes=0.0, best=float("inf"), best_step=0, misses=0)
    hist: dict = dict(train=[], val=[])
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(saved["net"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        state, hist = saved["state"], saved["hist"]
        gen.manual_seed(args.seed * 1000 + rank + 7919 * state["step"])
        say(f"resumed {args.resume} at step {state['step']}")
    minutes0 = state["minutes"]

    def minutes() -> float:
        return minutes0 + (time.time() - began) / 60

    # the val loss's fixed noise and times (the logit-normal's quantiles, shuffled against the images)
    vg = torch.Generator(device).manual_seed(12345)
    vz = torch.randn(val.shape, device=device, generator=vg)
    q_ = (torch.arange(len(val), device=device) + 0.5) / len(val)
    vt = torch.sigmoid(torch.special.ndtri(q_))[torch.randperm(len(val), device=device, generator=vg)]
    qz = torch.randn((64, 3, 32, 32), device=device, generator=torch.Generator(device).manual_seed(777))

    @torch.no_grad()
    def val_loss() -> float:
        tot = 0.0
        for i in range(0, len(val), 500):
            x0, z, t = val[i:i + 500], vz[i:i + 500], vt[i:i + 500]
            xt = t[:, None, None, None] * z + (1 - t)[:, None, None, None] * x0
            with amp():
                pred = ema(t, xt).float()
            tot += float((pred - (x0 - z)).square().mean((1, 2, 3)).sum())
        return tot / len(val)

    @torch.no_grad()
    def samples(steps: int) -> torch.Tensor:
        """Heun from t = 1 (noise) to 0: dx/dt = -(x0 - z), the network's prediction negated."""
        x = qz.clone()
        ts = torch.linspace(1, 0, steps + 1, device=device)
        for i in range(steps):
            t, h = ts[i], ts[i] - ts[i + 1]
            with amp():
                d1 = ema(t.expand(len(x)), x).float()
            x2 = x + h * d1
            if i == steps - 1:
                x = x2
                break
            with amp():
                d2 = ema(ts[i + 1].expand(len(x)), x2).float()
            x = x + h * (d1 + d2) / 2
        return x.clamp(-1, 1)

    def plot(sm: torch.Tensor) -> None:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        a = ax[0]
        if hist["train"]:
            a.plot([r_[0] for r_ in hist["train"]], [r_[1] for r_ in hist["train"]], "o-", ms=1.5, lw=0.8, color=ORANGE,
                   label="train (the minute's mean, the network)")
        if hist["val"]:
            a.plot([r_[0] for r_ in hist["val"]], [r_[1] for r_ in hist["val"]], "s-", ms=3, lw=1.0, color=BLUE,
                   label=f"val{len(val)} (the EMA, noise fixed)")
            a.axvline(state["best_step"], color="0.35", ls="--", lw=0.8, label="the kept EMA")
        a.set_yscale("log")
        a.set_xlabel(f"step ({G * args.batch} images each)")
        a.set_ylabel("flow-matching loss")
        a.set_title("Base flow (train_base.py): flow-matching loss", fontsize=10)
        a.legend(fontsize=8)
        a.grid(alpha=0.3, which="both")
        a = ax[1]
        grid = (sm[:64].add(1).div(2).clamp(0, 1).view(8, 8, 3, 32, 32).permute(0, 3, 1, 4, 2).reshape(256, 256, 3))
        a.imshow(grid.float().cpu().numpy())
        a.axis("off")
        a.set_title(f"64 EMA samples at step {state['step']} ({args.sample_steps} Heun steps, the same noise each time)",
                    fontsize=10)
        fig.tight_layout()
        tmp = os.path.join(out, "run.tmp.png")
        fig.savefig(tmp, dpi=80)
        plt.close(fig)
        os.replace(tmp, os.path.join(out, "run.png"))

    def save_latest() -> None:
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), state=state, hist=hist,
                        args=vars(args)), os.path.join(out, "latest.tmp"))
        os.replace(os.path.join(out, "latest.tmp"), os.path.join(out, "latest.pt"))

    last_eval = time.time()
    last_log, acc, acc_n, t_log = time.time(), 0.0, 0, time.time()
    stop = torch.zeros(1, device=device)
    say(f"training: lr {args.lr:g} after {args.warmup} warmup steps, EMA decay {decay:.6f} a step, budget "
        f"{args.minutes:g} min, val every {args.eval_seconds:g} s, patience {args.patience} evaluations")
    while True:
        net.train()
        for g_ in opt.param_groups:
            g_["lr"] = args.lr * min(1.0, (state["step"] + 1) / args.warmup)
        x0 = batch(args.batch)
        z = torch.randn(x0.shape, device=device, generator=gen)
        t = torch.sigmoid(torch.randn(len(x0), device=device, generator=gen))
        xt = t[:, None, None, None] * z + (1 - t)[:, None, None, None] * x0
        with amp():
            pred = run(t, xt)
        loss = (pred.float() - (x0 - z)).square().mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            for pe, pd in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pd, 1 - decay)
        state["step"] += 1
        acc += float(loss.detach())
        acc_n += 1
        if lead and time.time() - t_log > 60:  # (a progress line a minute)
            hist["train"].append((state["step"], acc / acc_n))
            sps = acc_n / (time.time() - t_log)
            say(f"step {state['step']}: train loss {acc / acc_n:.5f} (the minute's mean), {sps:.1f} steps/s "
                f"({sps * G * args.batch:.0f} images/s), {minutes():.1f} of {args.minutes:g} min; val best "
                f"{state['best']:.5f} at step {state['best_step']}")
            acc, acc_n, t_log = 0.0, 0, time.time()
        due = torch.tensor([float(time.time() - last_eval > args.eval_seconds or minutes() >= args.minutes)],
                           device=device)
        if G > 1:
            dist.broadcast(due, 0)  # (rank 0's clock decides, so all ranks evaluate and stop together)
        if due.item():
            last_eval = time.time()
            if lead:
                te = time.time()
                v = val_loss()
                hist["val"].append((state["step"], v))
                new = v < state["best"]
                if new:
                    state["best"], state["best_step"], state["misses"] = v, state["step"], 0
                    torch.save(dict(ema=ema.state_dict(), step=state["step"], val=v, args=vars(args)),
                               os.path.join(out, "state.tmp"))
                    os.replace(os.path.join(out, "state.tmp"), os.path.join(out, "state.pt"))
                else:
                    state["misses"] += 1
                state["minutes"] = minutes()
                sm = samples(args.sample_steps)
                plot(sm)
                save_latest()
                say(f"step {state['step']} ({state['step'] * G * args.batch / 1e6:.2f}M images): val loss {v:.5f}"
                    f"{' (best: state.pt)' if new else ''}, {state['misses']} of {args.patience} evaluations "
                    f"without a new best; {minutes():.1f} min; evaluation {time.time() - te:.0f}s")
                stop[0] = float(state["misses"] >= args.patience or minutes() >= args.minutes)
            if G > 1:
                dist.broadcast(stop, 0)
            if stop.item():
                break
    say(f"done: {state['step']} steps, {minutes():.1f} min; kept the EMA of step {state['best_step']} (val loss "
        f"{state['best']:.5f}) in {os.path.join(out, 'state.pt')}")
    if G > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    args_ = parse()
    out_ = args_.out or os.path.dirname(artifact("run.log"))
    os.makedirs(out_, exist_ok=True)
    if os.path.exists(os.path.join(out_, ".ddp_init")):
        os.remove(os.path.join(out_, ".ddp_init"))
    if args_.gpus > 1:
        spawn(main, args=(args_, out_), nprocs=args_.gpus)
    else:
        main(0, args_, out_)
