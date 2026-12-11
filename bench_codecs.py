"""Rate-distortion benchmark of standard lossy image codecs (Pillow's JPEG, WebP, JPEG 2000 and AVIF) on our CIFAR-10
val images (dvae.data's fixed 5000 of the training set), for comparison with our learned fixed-length codes.

Each codec encodes every 32 x 32 image at each setting of a quality sweep; per image we record the full encoded file
size, a header-stripped size (the codec's payload, without the container and the fixed headers that the same settings
always repeat; see strip_* below) and the mse on [0, 1] (over pixels and channels). Averages over images give each
setting's (bits, mse) point; the Pareto front of those points, interpolated in log-log, gives each codec's mse at our
bit points and the bits it needs for our mse values. A fixed-budget variant picks, per image, the best setting whose
size fits the budget (as a fixed-length code must). Writes artifacts/1046-bench-codecs/{results.json, rd.png, log.txt}.

CPU only, multiprocess over images. Usage: .venv/bin/python bench_codecs.py [--limit N] [--workers W]
"""

import argparse
import io
import json
import math
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from typing import TypedDict

import numpy as np
from PIL import Image

OUT = os.path.join("artifacts", "1046-bench-codecs")
OUR_BITS = (129, 255, 510, 1005)


class Curve(TypedDict):
    bits: list[int]
    mse: list[float]
    subset: str


# our codecs: bits per image -> mean mse on [0, 1]
OURS: dict[str, Curve] = {
    "569 binary tree (val 5000)": Curve(bits=[129, 255, 510, 1005], mse=[0.011179, 0.007602, 0.004669, 0.002595],
                                        subset="val5000"),
    "V=8 tree, leaf mean (val 5000; 1005 bits: val 500)": Curve(bits=[1005, 1026], mse=[0.00245, 0.002498],
                                                                subset="val5000"),
    "V=8 tree + tilt, mean of 4 (val 500)": Curve(bits=[129, 255, 510, 1005], mse=[0.00994, 0.00669, 0.00395, 0.00212],
                                                  subset="val500"),
    "V=8 tree + tilt, 1 sample (val 500)": Curve(bits=[129, 255, 510, 1005], mse=[0.01030, 0.00687, 0.00418, 0.00236],
                                                 subset="val500"),
}
PLOTTED_OURS = list(OURS)[:3]


def strip_jpeg(d: bytes) -> int:
    """Entropy-coded scan bytes: everything after the SOS segment, without the EOI marker. Dropped: SOI, APP0/JFIF,
    the quantisation tables (fixed by the quality setting), SOF, the standard Huffman tables, the SOS header."""
    i = 2
    while True:
        assert d[i] == 0xFF, "bad JPEG marker"
        marker, length = d[i + 1], struct.unpack(">H", d[i + 2:i + 4])[0]
        if marker == 0xDA:
            start = i + 2 + length
            assert d[-2:] == b"\xff\xd9"
            return len(d) - start - 2
        i += 2 + length


def strip_webp(d: bytes) -> int:
    """The VP8 bitstream without its 10-byte key-frame header (3-byte frame tag, 3-byte start code, 4 bytes of
    dimensions); also dropped: the 12-byte RIFF/WEBP header and the 8-byte VP8 chunk header. Kept: the first partition
    (segment, filter and quantiser headers, probability updates, modes) and the token partition."""
    assert d[:4] == b"RIFF" and d[8:16] == b"WEBPVP8 ", d[:16]
    return struct.unpack("<I", d[16:20])[0] - 10


def strip_j2k(d: bytes) -> int:
    """Tile-part bodies (packet headers and code-block data) after each SOD marker. Dropped: SOC, the main header
    (SIZ, COD, QCD, COM...), each tile-part's SOT segment and SOD marker, and EOC."""
    i, total = 2, 0
    while d[i:i + 2] != b"\xff\x90":  # main header
        i += 2 + struct.unpack(">H", d[i + 2:i + 4])[0]
    while d[i:i + 2] == b"\xff\x90":
        psot = struct.unpack(">I", d[i + 6:i + 10])[0]
        end = i + psot if psot else len(d) - 2
        j = i + 12
        while d[j:j + 2] != b"\xff\x93":  # tile-part header markers
            j += 2 + struct.unpack(">H", d[j + 2:j + 4])[0]
        total += end - (j + 2)
        i = end
    assert d[i:i + 2] == b"\xff\xd9" and i + 2 == len(d)
    return total


def _leb128(d: bytes, i: int) -> tuple[int, int]:
    value, shift = 0, 0
    while True:
        b = d[i]
        value |= (b & 0x7F) << shift
        i += 1
        if not b & 0x80:
            return value, i
        shift += 7


def strip_avif(d: bytes) -> int:
    """The AV1 OBUs in the mdat box other than the sequence header and temporal delimiter (fixed by the settings and
    the image size): the frame header and tile data. Dropped: the ISOBMFF boxes (ftyp, meta with its item, property and
    av1C boxes, the mdat box header)."""
    i, payload = 0, None
    while i < len(d):
        size, kind = struct.unpack(">I4s", d[i:i + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", d[i + 8:i + 16])[0], 16
        elif size == 0:
            size = len(d) - i
        if kind == b"mdat":
            payload = d[i + head:i + size]
        i += size
    assert payload is not None, "no mdat box"
    j, total = 0, 0
    while j < len(payload):
        h = payload[j]
        obu_type, ext, has_size = (h >> 3) & 15, (h >> 2) & 1, (h >> 1) & 1
        k = j + 1 + ext
        size, k = _leb128(payload, k) if has_size else (len(payload) - k, k)
        if obu_type not in (1, 2, 15):  # sequence header, temporal delimiter, padding
            total += k + size - j
        j = k + size
    return total


CODECS = {
    "JPEG 4:2:0": dict(fmt="JPEG", strip=strip_jpeg, param="quality",
                       values=list(range(1, 21)) + list(range(25, 96, 5)),
                       fixed=dict(subsampling=2, optimize=False, progressive=False),
                       note="libjpeg-turbo baseline, standard Huffman tables, 4:2:0 chroma"),
    "JPEG 4:4:4": dict(fmt="JPEG", strip=strip_jpeg, param="quality",
                       values=list(range(1, 21)) + list(range(25, 96, 5)),
                       fixed=dict(subsampling=0, optimize=False, progressive=False),
                       note="libjpeg-turbo baseline, standard Huffman tables, 4:4:4 chroma"),
    "WebP": dict(fmt="WEBP", strip=strip_webp, param="quality",
                 values=list(range(0, 11)) + list(range(15, 101, 5)),
                 fixed=dict(method=6, lossless=False),
                 note="libwebp lossy (VP8), method 6 (slowest, best)"),
    "JPEG 2000": dict(fmt="JPEG2000", strip=strip_j2k, param="rate",
                      values=[round(1.5 * 1.15 ** k, 3) for k in range(28)],
                      fixed=dict(quality_mode="rates", irreversible=True, mct=1, num_resolutions=3, no_jp2=True),
                      note="OpenJPEG raw codestream (no JP2 boxes), 9/7 wavelet, colour transform, 3 resolutions, "
                           "one layer at compression ratio `rate` (vs 24 bits a pixel)"),
    "AVIF": dict(fmt="AVIF", strip=strip_avif, param="quality",
                 values=list(range(0, 21, 2)) + list(range(25, 76, 5)),
                 fixed=dict(speed=0, subsampling="4:2:0"),
                 note="libavif + libaom, speed 0 (slowest, best), 4:2:0 chroma"),
}


def encode_chunk(job: tuple[str, np.ndarray]) -> tuple[str, np.ndarray]:
    """[settings, 3, images] of (full bits, stripped bits, mse) for one codec on a chunk of [n, 32, 32, 3] images."""
    name, images = job
    c = CODECS[name]
    out = np.zeros((len(c["values"]), 3, len(images)))
    for s, v in enumerate(c["values"]):
        kw = dict(c["fixed"])
        if c["param"] == "rate":
            kw["quality_layers"] = [v]
        else:
            kw["quality"] = v
        for n, a in enumerate(images):
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, c["fmt"], **kw)
            d = buf.getvalue()
            y = np.asarray(Image.open(io.BytesIO(d)).convert("RGB"), dtype=np.float64)
            out[s, :, n] = 8 * len(d), 8 * c["strip"](d), np.mean((y - a) ** 2) / 255 ** 2
    return name, out


def load_val(root: str, limit: int) -> np.ndarray:
    """The first limit val images as [n, 32, 32, 3] uint8."""
    from dvae.data import load_images
    return load_images("cifar10", "val", root)[:limit].permute(0, 2, 3, 1).contiguous().numpy()


def front(bits: np.ndarray, mse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Pareto front of (bits, mse) points, by increasing bits (so decreasing mse)."""
    order = np.argsort(bits)
    fb, fm = [], []
    for b, m in zip(bits[order], mse[order]):
        if not fm or m < fm[-1]:
            fb.append(float(b))
            fm.append(float(m))
    return np.array(fb), np.array(fm)


def mse_at(fb: np.ndarray, fm: np.ndarray, b: float) -> dict:
    if b < fb[0]:
        return dict(mse=None, why=f"below the codec's minimum rate ({fb[0]:.0f} bits, mse {fm[0]:.5f})")
    if b > fb[-1]:
        return dict(mse=None, why=f"above the sweep's maximum rate ({fb[-1]:.0f} bits)")
    m = float(np.exp(np.interp(math.log(b), np.log(fb), np.log(fm))))
    return dict(mse=m, psnr=10 * math.log10(1 / m))


def bits_for(fb: np.ndarray, fm: np.ndarray, m: float) -> dict:
    if m >= fm[0]:
        return dict(bits=None, why=f"already beaten at the codec's minimum rate ({fb[0]:.0f} bits, mse {fm[0]:.5f})")
    if m < fm[-1]:
        return dict(bits=None, why=f"not reached in the sweep (best mse {fm[-1]:.6f} at {fb[-1]:.0f} bits)")
    # mse decreases along the front: interpolate log bits against -log mse
    return dict(bits=float(np.exp(np.interp(-math.log(m), -np.log(fm), np.log(fb)))))


def fixed_budget(bits: np.ndarray, mse: np.ndarray, budget: float) -> dict:
    """Per image, the lowest mse among settings whose size fits the budget ([settings, images] arrays)."""
    fits = bits <= budget
    ok = fits.any(0)
    if not ok.all():
        return dict(mse=None, fraction_fitting=float(ok.mean()))
    m = float(np.where(fits, mse, np.inf).min(0).mean())
    return dict(mse=m, psnr=10 * math.log10(1 / m), fraction_fitting=1.0)


def summarise(arr: np.ndarray, name: str) -> dict:
    c = CODECS[name]
    res: dict = dict(settings={c["param"]: c["values"], **{k: v for k, v in c["fixed"].items()}}, note=c["note"],
                     stripped=(c["strip"].__doc__ or "").strip(), subsets={})
    for subset, n in (("val5000", arr.shape[2]), ("val500", min(500, arr.shape[2]))):
        a = arr[:, :, :n]
        mean = a.mean(2)
        sub: dict = dict(images=n, mean_bits_full=mean[:, 0].tolist(), mean_bits_stripped=mean[:, 1].tolist(),
                         mean_mse=mean[:, 2].tolist(), psnr=(10 * np.log10(1 / mean[:, 2])).tolist())
        for kind, col in (("full", 0), ("stripped", 1)):
            fb, fm = front(mean[:, col], mean[:, 2])
            sub[f"mse_at_our_bits_{kind}"] = {str(b): mse_at(fb, fm, b) for b in OUR_BITS}
            sub[f"fixed_budget_{kind}"] = {str(b): fixed_budget(a[:, col], a[:, 2], b) for b in OUR_BITS}
            sub[f"bits_for_our_mse_{kind}"] = {
                label: {str(b): dict(target_mse=m, **bits_for(fb, fm, m)) for b, m in zip(o["bits"], o["mse"])}
                for label, o in OURS.items()}
        res["subsets"][subset] = sub
    return res


def plot(results: dict, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # dataviz reference categorical slots 1-5
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for b in OUR_BITS:
        ax.axvline(b, color="#d0cfca", lw=1, zorder=0)
    for color, (name, r) in zip(colors, results["codecs"].items()):
        s = r["subsets"]["val5000"]
        for kind, style in (("full", "-"), ("stripped", "--")):
            fb, fm = front(np.array(s[f"mean_bits_{kind}"]), np.array(s["mean_mse"]))
            ax.plot(fb, fm, style, color=color, lw=2, marker="o", ms=3,
                    label=f"{name} ({'full file' if kind == 'full' else 'header-stripped'})")
    for (label, marker), color in zip(((PLOTTED_OURS[0], "o"), (PLOTTED_OURS[1], "s"), (PLOTTED_OURS[2], "*")),
                                      ("#6b6b6b", "#008300", "#111111")):
        o = OURS[label]
        ax.plot(o["bits"], o["mse"], "-", color=color, lw=2, marker=marker, ms=9 if marker == "*" else 7,
                label=f"ours: {label}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(80, 30000)
    ax.set_ylim(1e-4, 0.06)
    ax.set_xlabel("bits per image (32 x 32 x 3)")
    ax.set_ylabel("mse per pixel and channel, [0, 1] scale")
    n = results["codecs"][next(iter(results["codecs"]))]["subsets"]["val5000"]["images"]
    ax.set_title(f"CIFAR-10 val ({n} images): standard codecs vs ours (grey lines: 129, 255, 510, 1005 bits)")
    ax.grid(True, which="major", color="#ecebe7", lw=0.8)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=5000, help="the first N val images")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--codecs", nargs="*", default=list(CODECS))
    p.add_argument("--data-root", default="data")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "log.txt"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"bench_codecs: {vars(args)}")
    with ProcessPoolExecutor(1) as ex:  # torch only in a short-lived process: the parent and workers stay small
        images = ex.submit(load_val, args.data_root, args.limit).result()
    log(f"{len(images)} val images {images.shape}, {images.dtype}")
    chunks = [images[i:i + args.chunk] for i in range(0, len(images), args.chunk)]
    results: dict = dict(images=dict(
        source="dvae.data.load_images('cifar10', 'val'): CIFAR-10 training set, torch.randperm(50000, "
               "Generator().manual_seed(0))[:5000], in that order", count=len(images),
        subsets=dict(val5000=f"all {len(images)}", val500="the first 500")),
        mse="mean over images of the per-image mse on [0, 1] (pixels and channels); psnr = 10 log10(1 / mse)",
        ours=OURS, codecs={})
    for name in args.codecs:
        t0 = time.time()
        parts = []
        with ProcessPoolExecutor(args.workers) as ex:
            for k, (_, arr) in enumerate(ex.map(encode_chunk, [(name, c) for c in chunks])):
                parts.append(arr)
                done = sum(a.shape[2] for a in parts)
                el = time.time() - t0
                if k % max(1, len(chunks) // 10) == 0 or done == len(images):
                    log(f"  {name}: {done}/{len(images)} images, {el:.0f}s, eta {el / done * (len(images) - done):.0f}s")
        arr = np.concatenate(parts, 2)
        results["codecs"][name] = summarise(arr, name)
        s = results["codecs"][name]["subsets"]["val5000"]
        log(f"{name}: {time.time() - t0:.0f}s; min mean bits full {min(s['mean_bits_full']):.0f}, stripped "
            f"{min(s['mean_bits_stripped']):.0f}; mse at our bits (stripped) "
            + ", ".join(f"{b}: {v['mse']:.5f}" if v["mse"] is not None else f"{b}: -"
                        for b, v in s["mse_at_our_bits_stripped"].items()))
        with open(os.path.join(OUT, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
        plot(results, os.path.join(OUT, "rd.png"))
    log(f"wrote {OUT}/results.json and rd.png")


if __name__ == "__main__":
    main()
