"""Training progress plots: the inner encoder's (redrawn every depth) and the priors' (every epoch)."""

import math
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")  # files only, no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter  # noqa: E402

# a single-hue ordinal ramp, light to dark: later epochs are darker
RAMP = LinearSegmentedColormap.from_list("epochs", ["#86b6ef", "#3987e5", "#184f95", "#0d366b"])
INK, MUTED, GRID = "#1d1d1f", "#6b6b70", "#e2e2df"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def _log_y(ax):
    """A log y axis labelled in plain numbers at 1, 2, 3 and 5 times each power of ten."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _colorbar(fig, ax, norm, label):
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=RAMP), ax=ax, pad=0.02)
    bar.locator = MaxNLocator(integer=True)
    bar.update_ticks()
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED)


PRIOR = "#a8a8ad"  # the rest of a depth's seconds
COMPONENT_COLORS = dict(train="#e8743b", val="#2a78d6", test="#3aa57a")


def _bars(ax, xs, ys, color, label, bottom=None, log=False, floor=None):
    """A bar per x, drawn as one stepped area: with more bars than pixels, separate bars round to zero width in
    stretches and vanish. log: from floor (default just under the smallest value) up (0 has no place on a log
    axis)."""
    if log:
        lo = [floor if floor is not None else min(ys) / 2] * len(ys)
        ax.fill_between(xs, lo, ys, step="mid", color=color, linewidth=0, label=label)
        return
    lo = bottom if bottom is not None else [0.0] * len(ys)
    ax.fill_between(xs, lo, [a + b for a, b in zip(lo, ys)], step="mid", color=color, linewidth=0, label=label)


def _pair_grid(real, recon, gap=2, between=6):
    """[n, C, H, W] images over their reconstructions: originals in the top row, each one's reconstruction under
    it, [2H + gap, W', C]."""
    n, C, H, W = real.shape
    grid = np.ones((2 * H + gap, n * W + (n - 1) * between, C))
    for i in range(n):
        x = i * (W + between)
        grid[:H, x:x + W] = real[i].transpose(1, 2, 0)
        grid[H + gap:, x:x + W] = recon[i].transpose(1, 2, 0)
    return grid.clip(0, 1)


def plot_components(records, path, pairs=None):
    """Save a train_inner_components.py run's progress (its records.json): the train, val and test mse after
    every code length (the depths past the kept ones, tried for the depth patience, dashed); the val and train mse
    after the tree so far against hours; the
    cumulative val mse gain by Lloyd step at every depth (darker is deeper), each depth's chosen steps ringed;
    each depth's val and train gain against the depth threshold; the Lloyd steps chosen and tried per depth; each
    depth's seconds split into training, val and the rest, with the GPU's utilization; and, given pairs (dict of
    "real" and "recon" [n, C, H, W] arrays and "tokens"), test images beside their reconstructions so far."""
    depths = records["depths"]
    if not depths:
        return
    args, kept, root = records["args"], records["kept"], records["root"]
    fig = plt.figure(figsize=(19, 12.5 if pairs is not None else 10))
    grid = fig.add_gridspec(3 if pairs is not None else 2, 3, width_ratios=[1, 1, 1],
                            height_ratios=[1, 1, 0.42] if pairs is not None else [1, 1])
    by_depth, by_hour, by_step = (fig.add_subplot(grid[0, i]) for i in range(3))
    gain_ax, steps_ax, time_ax = (fig.add_subplot(grid[1, i]) for i in range(3))
    if pairs is not None:
        pair_ax = fig.add_subplot(grid[2, :])
        shown = _pair_grid(pairs["real"], pairs["recon"])
        pair_ax.imshow(shown[..., 0] if shown.shape[-1] == 1 else shown, cmap="gray", vmin=0, vmax=1,
                       interpolation="nearest")
        pair_ax.set_axis_off()
        pair_ax.set_title(f"Test images (top) and their reconstructions after {pairs['tokens']} tokens (bottom)", loc="left",
                          fontsize=11, color=INK)
    K = len(depths)
    for split, color in COMPONENT_COLORS.items():
        ys = [root[split]] + [h[split] for h in depths]
        by_depth.plot(range(0, kept + 1), ys[:kept + 1], color=color, linewidth=1.6, marker="o", markersize=3,
                      label=split)
        if K > kept:
            by_depth.plot(range(kept, K + 1), ys[kept:], color=color, linewidth=1.2, linestyle="--", marker="o",
                          markersize=2.5, alpha=0.6)
    px = [split for split in COMPONENT_COLORS if f"{split}_px" in depths[0]]  # (on an outer run's latents: decoded)
    for split in px:  # (a run may decode only every few depths)
        at = [(0, root[f"{split}_px"])] if f"{split}_px" in root else []
        at += [(i + 1, h[f"{split}_px"]) for i, h in enumerate(depths) if f"{split}_px" in h]
        by_depth.plot([x for x, _ in at], [y for _, y in at], color=COMPONENT_COLORS[split], linewidth=1.4,
                      linestyle=":", label=f"{split}, decoded to pixels")
    by_depth.xaxis.set_major_locator(MaxNLocator(integer=True))
    _log_y(by_depth)
    by_depth.legend(frameon=False, labelcolor=INK)
    best = depths[kept - 1] if kept else depths[-1]
    _style(by_depth, f"Mse by code length ({kept} kept: val {best['val']:.5f}"
           + (f", in pixels {best['val_px']:.5f})" if "val_px" in best else f", test {best['test']:.5f})"), "tokens", "mse")

    hours = [h["seconds"] / 3600 for h in depths]
    for split, color in COMPONENT_COLORS.items():
        by_hour.plot(hours, [h[split] for h in depths], color=color, linewidth=1.6, label=split)
    for split in px:
        at = [(h["seconds"] / 3600, h[f"{split}_px"]) for h in depths if f"{split}_px" in h]
        by_hour.plot([x for x, _ in at], [y for _, y in at], color=COMPONENT_COLORS[split], linewidth=1.4,
                     linestyle=":", label=f"{split}, decoded to pixels")
    by_hour.xaxis.set_major_locator(MaxNLocator(5))
    _log_y(by_hour)
    by_hour.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(by_hour, f"Mse after the tree so far ({K} depths)", "hours", "mse")

    deep = Normalize(vmin=0, vmax=max(K - 1, 1))
    positive = [v for h in depths for v in h["gains"] if v > 0]
    floor = min(positive) / 1e6 if positive else 1e-12
    for h in depths:
        shown = [max(v, floor) for v in h["gains"]]
        color = RAMP(deep(h["d"]))
        by_step.plot(range(1, len(shown) + 1), shown, color=color, linewidth=1.4, marker="o", markersize=2.5)
        if 1 <= h["steps"] <= len(shown):
            by_step.plot([h["steps"]], [shown[h["steps"] - 1]], "o", markersize=7, markerfacecolor="none",
                         markeredgecolor=color, markeredgewidth=1.4, zorder=3)
    _log_y(by_step)
    if positive:
        by_step.set_ylim(min(positive) / 1.3, max(positive) * 1.3)
    by_step.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style(by_step, "Cumulative val mse gain by Lloyd step (chosen ringed)", "Lloyd step",
           "val mse taken off by steps 1..t")
    _colorbar(fig, by_step, deep, "depth")

    xs = [h["d"] for h in depths]
    trains = [root["train"]] + [h["train"] for h in depths]
    # (the train gain's bar behind the val gain's: it shows above it where train gains more, as it should)
    val_gain = [max(h["gain"], 1e-12) for h in depths]
    train_gain = [max(trains[i] - trains[i + 1], 1e-12) for i in range(K)]
    floor = min(val_gain + train_gain) / 2
    _bars(gain_ax, xs, train_gain, COMPONENT_COLORS["train"], "train", log=True, floor=floor)
    _bars(gain_ax, xs, val_gain, COMPONENT_COLORS["val"], "val", log=True, floor=floor)
    if args["depth_threshold"] > 0:  # (0, the default, has no place on a log axis)
        gain_ax.axhline(args["depth_threshold"], color=INK, linestyle=":", linewidth=1.2, label="depth threshold")
    _log_y(gain_ax)
    gain_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(gain_ax, "Each depth's mse gain", "depth", "mse taken off")

    _bars(steps_ax, xs, [h["tried"] for h in depths], GRID, "tried")
    _bars(steps_ax, xs, [h["steps"] for h in depths], COMPONENT_COLORS["val"], "chosen")
    steps_ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    _style(steps_ax, "Lloyd steps per depth", "depth", "Lloyd steps")

    bottom = [0.0] * K
    for part, color in (("train", COMPONENT_COLORS["val"]), ("val", COMPONENT_COLORS["train"]), ("other", PRIOR)):
        ys = [h["timing"][part] for h in depths]
        _bars(time_ax, xs, ys, color, part, bottom)
        bottom = [a + b for a, b in zip(bottom, ys)]
    busy = [(h["d"], h["util"]) for h in depths if h.get("util") is not None]
    if busy:
        twin = time_ax.twinx()
        twin.plot(*zip(*busy), color=INK, linewidth=1.2, marker="o", markersize=2)
        twin.set_ylim(0, 105)
        twin.set_ylabel("GPU % busy", color=MUTED)
        twin.tick_params(colors=MUTED)
    time_ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    _style(time_ax, f"Seconds per depth ({hours[-1]:.2f} h in all)", "depth", "seconds")
    _save(fig, path)


def _save(fig, path):
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _smooth(ys, window):
    """A centred moving average of ys (shorter at the ends)."""
    ys = np.asarray(ys, dtype=float)
    if window <= 1 or len(ys) < 3:
        return ys
    c = np.concatenate([[0.0], np.cumsum(ys)])
    lo = np.clip(np.arange(len(ys)) - window // 2, 0, len(ys))
    hi = np.clip(np.arange(len(ys)) + window // 2 + 1, 0, len(ys))
    return (c[hi] - c[lo]) / (hi - lo)


def plot_prior(records, path, samples=None):
    """Save a prior run's progress (train_prior.py): bits per token by code position (the kept epoch's val, the
    buffer's oldest and incoming images, and test once scored, beside the constant-share and encoder's-share
    baselines; a moving average over about 2% of the depths); bits per image against hours; bits per image by age in
    the buffer (the latest epochs, oldest images left); each epoch's minutes by part with the GPU's utilization; and,
    given samples (dict of "prior" and "own" images [n, numbers] and "shape"), codes sampled from the prior (top)
    and from the encoder's own shares (bottom)."""
    history = records["history"]
    if not history:
        return
    K, B, base = records["K"], records["B"], records["baselines"]
    best = next((h for h in history if h["epoch"] == records.get("best_epoch")), history[-1])
    fig = plt.figure(figsize=(19, 12))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.62])
    by_depth, by_hour, by_age = (fig.add_subplot(grid[0, i]) for i in range(3))
    time_ax = fig.add_subplot(grid[1, 0])
    curves = [("val", "val", COMPONENT_COLORS["val"]), ("oldest", "oldest in buffer", COMPONENT_COLORS["train"]),
              ("incoming", "incoming (unseen)", PRIOR)]

    window = max(1, K // 50)
    xs = np.arange(1, K + 1)
    for key, name, color in curves:
        by_depth.plot(xs, _smooth(best[key], window), color=color, linewidth=1.6, label=name)
    if "test" in records:
        by_depth.plot(xs, _smooth(records["test"], window), color=COMPONENT_COLORS["test"], linewidth=1.6,
                      label="test")
    by_depth.plot(xs, _smooth(base["val_constant"], window), color=INK, linewidth=1.2, linestyle=":",
                  label="val, constant share per depth")
    by_depth.plot(xs, _smooth(base["val_own"], window), color=MUTED, linewidth=1.2, linestyle="--",
                  label="val, the encoder's own shares")
    by_depth.xaxis.set_major_locator(MaxNLocator(integer=True))
    by_depth.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(by_depth, f"Bits per token by code position (epoch {best['epoch']}; {window}-depth average)", "tokens",
           "bits per token")

    hours = [h["seconds"] / 3600 for h in history]
    for key, name, color in curves:
        by_hour.plot(hours, [sum(h[key]) for h in history], color=color, linewidth=1.6, marker="o", markersize=3,
                     label=name)
    by_hour.axhline(sum(base["val_constant"]), color=INK, linewidth=1.2, linestyle=":", label="val, constant share")
    by_hour.axhline(sum(base["val_own"]), color=MUTED, linewidth=1.2, linestyle="--", label="val, encoder's shares")
    by_hour.plot([best["seconds"] / 3600], [sum(best["val"])], "o", color=COMPONENT_COLORS["val"], markersize=8,
                 markerfacecolor="none", markeredgewidth=1.6, label="kept epoch")
    by_hour.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(by_hour, f"Bits per image (kept: val {sum(best['val']):.2f}; {K} tokens)", "hours", "bits per image")

    recent = [h for h in history if isinstance(h.get("by_age"), dict)][-6:]
    for i, h in enumerate(recent):
        x, y = np.asarray(h["by_age"]["x"]), np.asarray(h["by_age"]["y"])
        trend = _smooth(y, max(3, len(y) // 20))
        if i == len(recent) - 1:  # (the latest epoch: each probed image, and the trend through them)
            by_age.scatter(x, y, s=6, color=COMPONENT_COLORS["train"], alpha=0.35, linewidths=0)
            by_age.plot(x, trend, color=COMPONENT_COLORS["train"], linewidth=2.2, label=f"epoch {h['epoch']}")
        else:
            by_age.plot(x, trend, color=COMPONENT_COLORS["train"], linewidth=1.0, alpha=0.2 + 0.1 * i)
    last = history[-1]
    by_age.axhline(sum(last["val"]), color=COMPONENT_COLORS["val"], linewidth=1.2, linestyle="--", label="val")
    by_age.plot([B], [sum(last["incoming"])], "o", color=PRIOR, markersize=8, label=f"incoming ({last['swapped']})")
    if recent:  # (the middle 96% of the latest dots, the val and incoming marks inside)
        y = np.asarray(recent[-1]["by_age"]["y"])
        lo, hi = np.percentile(y, [2, 98])
        lo, hi = min(lo, sum(last["val"]), sum(last["incoming"])), max(hi, sum(last["val"]), sum(last["incoming"]))
        by_age.set_ylim(lo - 0.05 * (hi - lo + 1e-9), hi + 0.05 * (hi - lo + 1e-9))
    by_age.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(by_age, f"Bits per image by age in the buffer (gap {last['gap']:+.2f}; faint: earlier probes)",
           "images in the buffer, oldest first", "bits per image")

    epochs = [h["epoch"] for h in history]
    bottom = np.zeros(len(history))
    for part, color in (("train", COMPONENT_COLORS["val"]), ("replay", PRIOR), ("eval", COMPONENT_COLORS["train"]),
                        ("samples", COMPONENT_COLORS["test"])):
        ys = np.array([h["timing"].get(part, 0.0) / 60 for h in history])
        time_ax.bar(epochs, ys, bottom=bottom, color=color, width=0.8, label=part)
        bottom += ys
    busy = [(h["epoch"], h["util"]) for h in history if h.get("util") is not None]
    if busy:
        twin = time_ax.twinx()
        twin.plot(*zip(*busy), color=INK, linewidth=1.2, marker="o", markersize=3)
        twin.set_ylim(0, 105)
        twin.set_ylabel("GPU % busy", color=MUTED)
        twin.tick_params(colors=MUTED)
    time_ax.set_xlim(min(epochs) - 0.6, max(epochs) + 0.6)
    time_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    time_ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    _style(time_ax, f"Minutes per epoch ({hours[-1]:.2f} h in all)", "epoch", "minutes")

    if samples is not None:
        ax = fig.add_subplot(grid[1, 1:])
        shape = tuple(samples["shape"])
        shown = _pair_grid(samples["prior"].view(-1, *shape).numpy(), samples["own"].view(-1, *shape).numpy())
        ax.imshow(shown[..., 0] if shown.shape[-1] == 1 else shown, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"Sampled codes: the prior (top), the encoder's own shares (bottom); epoch {samples.get('epoch', history[-1]['epoch'])}",
                     loc="left", fontsize=11, color=INK)
    _save(fig, path)


def _rows_grid(rows, gap=4, between=2):
    """Rows of [n, C, H, W] images, one row each, [rows H + gaps, n W + gaps, C]."""
    n, C, H, W = rows[0].shape
    grid = np.ones((len(rows) * H + (len(rows) - 1) * gap, n * W + (n - 1) * between, C))
    for r, images in enumerate(rows):
        for i in range(n):
            y, x = r * (H + gap), i * (W + between)
            grid[y:y + H, x:x + W] = images[i].transpose(1, 2, 0)
    return grid.clip(0, 1)


def plot_vprior(records, path, samples=None):
    """Save a V-way prior run's progress (train_vprior.py): per epoch, val's negative log trust (the prior's
    training, then the fresh discriminator's against the kept prior), bits per image (train, incoming and val,
    beside the tree's shares, the constant share per depth and uniform), the discriminator's val loss; the kept
    prior's bits saved per token by depth against uniform, beside the baselines; and, given samples (CodeQA.samples), test images,
    their reconstructions, and codes sampled from the prior and from the tree's shares, decoded."""
    history, fresh = records["history"], records.get("fresh", [])
    if not history:
        return
    K, V, base = records["K"], records["V"], records["baselines"]["val"]
    uniform = K * math.log2(V)
    fig = plt.figure(figsize=(19, 12))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    nlt_ax, bits_ax, disc_ax = (fig.add_subplot(grid[0, i]) for i in range(3))
    depth_ax = fig.add_subplot(grid[1, 0])
    prior_c, fresh_c, train_c = COMPONENT_COLORS["val"], COMPONENT_COLORS["train"], PRIOR

    ep = [h["epoch"] for h in history]
    ep_f = [len(history) + h["epoch"] for h in fresh]
    best = min(history, key=lambda h: h["val"]["nlt"])
    nlt_ax.plot(ep, [h["val"]["nlt"] for h in history], color=prior_c, marker="o", markersize=3, linewidth=1.6,
                label="val, prior training")
    nlt_ax.plot(ep, [h["train_nlt"] for h in history], color=train_c, marker="o", markersize=3, linewidth=1.2,
                label="train, prior training")
    if fresh:
        nlt_ax.plot(ep_f, [h["val"]["nlt"] for h in fresh], color=fresh_c, marker="o", markersize=3, linewidth=1.6,
                    label="val, fresh discriminator vs the kept prior")
    nlt_ax.axhline(math.log(2), color=MUTED, linewidth=1.2, linestyle="--", label="ln 2 (no tell)")
    nlt_ax.plot([best["epoch"]], [best["val"]["nlt"]], "o", color=prior_c, markersize=9, markerfacecolor="none",
                markeredgewidth=1.6, label="kept epoch")
    final = records.get("final")
    title = "-E_p[log trust], nats per token" + (f" (score: val {final['val']['nlt']:.4f})" if final else "")
    nlt_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(nlt_ax, title, "epoch (then the fresh discriminator's)", "nats per token")

    bits_ax.plot(ep, [h["val"]["bits"] for h in history], color=prior_c, marker="o", markersize=3, linewidth=1.6,
                 label="val")
    bits_ax.plot(ep, [h["train_bits"] for h in history], color=train_c, marker="o", markersize=3, linewidth=1.2,
                 label="train")
    seen = [(h["epoch"], h["incoming"]["bits"]) for h in history if h.get("incoming")]
    if seen:
        bits_ax.plot(*zip(*seen), color=COMPONENT_COLORS["test"], marker="o", markersize=3, linewidth=1.2,
                     label="incoming (unseen train)")
    bits_ax.axhline(base["tree"], color=MUTED, linewidth=1.2, linestyle="--", label="val, tree's shares")
    bits_ax.axhline(base["constant"], color=INK, linewidth=1.2, linestyle=":", label="val, constant per depth")
    bits_ax.axhline(uniform, color=MUTED, linewidth=1.0, linestyle="-.", label=f"uniform ({uniform:.0f})")
    bits_ax.ticklabel_format(axis="y", useOffset=False)
    bits_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(bits_ax, f"Bits per image (kept: val {best['val']['bits']:.2f}; {K} tokens)", "epoch", "bits per image")

    disc_ax.plot(ep, [h["val"]["disc"] for h in history], color=prior_c, marker="o", markersize=3, linewidth=1.6,
                 label="val, prior training")
    if fresh:
        disc_ax.plot(ep_f, [h["val"]["disc"] for h in fresh], color=fresh_c, marker="o", markersize=3,
                     linewidth=1.6, label="val, fresh discriminator")
    disc_ax.axhline(2 * math.log(2), color=MUTED, linewidth=1.2, linestyle="--", label="2 ln 2 (chance)")
    disc_ax.ticklabel_format(axis="y", useOffset=False)
    nlt_ax.ticklabel_format(axis="y", useOffset=False)
    disc_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(disc_ax, "Discriminator loss per token", "epoch (then the fresh discriminator's)", "nats per token")

    by_depth = records.get("by_depth")
    if by_depth:
        window, xs = max(1, K // 50), np.arange(1, K + 1)
        top = math.log2(V)
        for key, name, color, style in (("prior", f"val, kept prior (epoch {by_depth['epoch']})", prior_c, "-"),
                                        ("tree", "val, tree's shares", MUTED, "--"),
                                        ("constant", "val, constant per depth", INK, ":")):
            depth_ax.plot(xs, _smooth(top - np.asarray(by_depth[key]), window), color=color, linewidth=1.4,
                          linestyle=style, label=name)
        depth_ax.axhline(0, color=GRID, linewidth=1.0)
        depth_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
        _style(depth_ax, f"Bits saved per token against uniform, by depth ({window}-depth average)", "depth",
               "bits saved")
    else:
        depth_ax.set_axis_off()
        depth_ax.set_title("(no per-depth record in this run)", loc="left", fontsize=11, color=MUTED)

    if samples is not None:
        ax = fig.add_subplot(grid[1, 1:])
        last = "nearest" if "nearest" in samples else "shares"
        rows = [samples[k].numpy() for k in ("real", "recon", "prior", last)]
        shown = _rows_grid(rows)
        ax.imshow(shown[..., 0] if shown.shape[-1] == 1 else shown, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        H = rows[0].shape[2]
        ax.set_yticks([r * (H + 4) + H / 2 for r in range(4)])
        near = (f"closest training image\n(rms {samples['nn_dist']:.3f}; val's {samples['val_nn']:.3f})"
                if last == "nearest" else "tree's shares samples")
        ax.set_yticklabels(["test", f"tree, {samples['K']} depths", "prior samples", near], color=INK)
        ax.set_xticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"Test images and sampled codes, decoded (prior of epoch {samples.get('epoch', '?')})",
                     loc="left", fontsize=11, color=INK)
    _save(fig, path)



def plot_remprior(records, path, samples=None):
    """Save a remainder-model prior's progress (train_remprior.py): per epoch, the remainders' negative log
    likelihood (train, incoming, val, beside the isotropic baseline's) and the bits per image of the scored val
    images (beside the isotropic baseline's and uniform); the kept prior's bits saved per token by depth against
    uniform (beside the baseline's); and, given samples (CodeQA.samples), test images, their reconstructions, and
    codes sampled from the prior and from the tree's shares, decoded."""
    history = records["history"]
    if not history:
        return
    K, V = records["K"], records["V"]
    uniform = K * math.log2(V)
    fig = plt.figure(figsize=(19, 12))
    grid = fig.add_gridspec(2, 3)
    nll_ax, bits_ax, depth_ax = (fig.add_subplot(grid[0, i]) for i in range(3))
    val_c, train_c = COMPONENT_COLORS["val"], COMPONENT_COLORS["train"]
    ep = [h["epoch"] for h in history]
    nll_ax.plot(ep, [h["val"] for h in history], color=val_c, marker="o", markersize=3, linewidth=1.6, label="val")
    nll_ax.plot(ep, [h["train"] for h in history], color=train_c, linewidth=1.2, label="train")
    inc = [(h["epoch"], h["incoming"]) for h in history if h.get("incoming") is not None]
    if inc:
        nll_ax.plot([x for x, _ in inc], [y for _, y in inc], color=PRIOR, linewidth=1.2, label="incoming")
    nll_ax.plot(ep, [h["val_iso"] for h in history], color=INK, linestyle="--", linewidth=1.2,
                label="val, isotropic baseline")
    nll_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(nll_ax, "Remainder negative log likelihood", "epoch", "nats per latent number")
    nll_ax.ticklabel_format(useOffset=False, axis="y")

    bits_ax.plot(ep, [h["bits"] for h in history], color=val_c, marker="o", markersize=3, linewidth=1.6,
                 label="val (scored images)")
    bits_ax.axhline(records["baseline"]["bits"], color=INK, linestyle="--", linewidth=1.2, label="isotropic baseline")
    bits_ax.axhline(uniform, color=MUTED, linestyle=":", linewidth=1.2, label=f"uniform ({uniform:.0f})")
    if records.get("final"):
        f = records["final"]
        bits_ax.set_title(f"Bits per image (kept: val {f['val']['bits']:.1f}, test {f['test']['bits']:.1f})",
                          loc="left", fontsize=11, color=INK)
    bits_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    _style(bits_ax, bits_ax.get_title(loc="left") or "Bits per image", "epoch", "bits per image")
    bits_ax.ticklabel_format(useOffset=False, axis="y")

    by_depth = records.get("by_depth")
    if by_depth:
        top = math.log2(V)
        window = max(1, K // 50)
        xs = list(range(K))
        depth_ax.plot(xs, _smooth(top - np.asarray(by_depth["prior"]), window), color=val_c, linewidth=1.4,
                      label=f"kept prior (epoch {by_depth['epoch']})")
        depth_ax.plot(xs, _smooth(top - np.asarray(by_depth["baseline"]), window), color=INK, linewidth=1.2,
                      linestyle="--", label="isotropic baseline")
        depth_ax.axhline(0, color=GRID, linewidth=1.0)
        depth_ax.legend(frameon=False, labelcolor=INK, fontsize=8)
        _style(depth_ax, f"Bits saved per token against uniform, by depth ({window}-depth average)", "depth",
               "bits saved")
    else:
        depth_ax.set_axis_off()

    if samples is not None:
        ax = fig.add_subplot(grid[1, :])
        last = "nearest" if "nearest" in samples else "shares"
        rows = [samples[k].numpy() for k in ("real", "recon", "prior", last)]
        shown = _rows_grid(rows)
        ax.imshow(shown[..., 0] if shown.shape[-1] == 1 else shown, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        H = rows[0].shape[2]
        ax.set_yticks([r * (H + 4) + H / 2 for r in range(4)])
        near = (f"closest training image\n(rms {samples['nn_dist']:.3f}; val's {samples['val_nn']:.3f})"
                if last == "nearest" else "tree's shares samples")
        ax.set_yticklabels(["test", f"tree, {samples['K']} depths", "prior samples", near], color=INK)
        ax.set_xticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"Test images and sampled codes, decoded (prior of epoch {samples.get('epoch', '?')})",
                     loc="left", fontsize=11, color=INK)
    _save(fig, path)


if __name__ == "__main__":  # (python -m dvae.plots RECORDS PNG: a components run's redraw, in a process of its own
    import json  # so that it never holds the training process's interpreter lock; test_pairs.pt beside RECORDS
    import sys  # adds its sample test images)

    import torch

    if sys.argv[1] == "--prior":  # (python -m dvae.plots --prior RECORDS PNG SAMPLES: train_prior.py's redraw)
        with open(sys.argv[2]) as f:
            records = json.load(f)
        plot_prior(records, sys.argv[3], torch.load(sys.argv[4], weights_only=False)
                   if os.path.exists(sys.argv[4]) else None)
        sys.exit(0)
    with open(sys.argv[1]) as f:
        records = json.load(f)
    pairs_path = os.path.join(os.path.dirname(sys.argv[1]), "test_pairs.pt")
    pairs = None
    if os.path.exists(pairs_path):
        saved = torch.load(pairs_path, weights_only=False)
        shape = tuple(saved["shape"])
        pairs = dict(real=saved["real"].view(-1, *shape).numpy(), recon=saved["recon"].view(-1, *shape).numpy(),
                     tokens=saved["tokens"])
    plot_components(records, sys.argv[2], pairs)
