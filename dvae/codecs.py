"""Progressive codecs in pixel space, behind one interface, so eval_codec.py can run the same test on any of them.

A codec turns an image into tokens one at a time; each token picks one of a cell's children, so the first n tokens
name a cell, and decoding returns the mean image of that cell (its mse-optimal reconstruction). The decoder retraces
the encoder's work from the tokens alone.

    encode(images [B, D] in [-1, 1], n) -> tokens [B, n] (ints in [0, V)), reconstructions [B, n + 1, D]
    decode(tokens [B, n]) -> reconstructions [B, n + 1, D] (after 0, 1, ..., n tokens)

Codecs here:
- RealTree: Lloyd (2-means) on the real images in the cell (a fixed training set); the cell's mean is theirs. It runs
  out of images deep down (a cell with fewer than 2 images stops splitting).
- RejectionTree: one pool of unguided generator samples; a cell's samples are the pool's samples inside it (the
  generator's exact conditional, no guidance error), until fewer than min_inside remain. The reference for guidance.
- GeneratorTree: Lloyd on samples a flow-matching generator draws inside the cell, guided analytically (no trained
  classifier: the denoiser's posterior mean and Tweedie covariance give each facet's probability); the cell's mean is
  the samples' mean. Every node's noise is seeded by its depth alone, so a decoder draws the same samples.
- ESSTree: particles in the noise space of a deterministic generator x = G(z), z ~ N(0, I) (e.g. a one-step model). A
  cell is {z : G(z) in the cell}; elliptical slice sampling moves particles within it exactly (no guidance error).
  After a split the particles that fall in the chosen child are kept, resampled back to M, and moved by --moves ESS
  steps; the cell's mean is the particles' mean. Randomness is seeded by the node (depth and token prefix), so a decoder
  repeats it.
- SamplerTree: ESSTree's scheme with any sampler from dvae/cellsample.py (plain, block or generalized-block ESS),
  each image's randomness in its own stream seeded by its node.
- BoxTree: a box in the unit cube that holds the image's noise mapped through the normal CDF, halved one coordinate
  per token. No sampling inside cells: the box is the cell exactly.
"""

import math

import torch
from torch import Tensor

from dvae.unet import UNet


def two_means(x: Tensor, iters: int = 15) -> tuple[Tensor, Tensor]:
    """2-means of x [M, D] started from the top principal direction split at the mean: the facet (a, b), |a| = 1, with
    a . y >= b on child 1's side (the side of the mean further along a)."""
    m = x.mean(0)
    xc = x - m
    u = torch.randn(x.shape[1], device=x.device, generator=torch.Generator(device=x.device).manual_seed(0))
    for _ in range(20):
        u = xc.T @ (xc @ u)
        u = u / u.norm().clamp_min(1e-12)
    lab = xc @ u >= 0
    c = torch.stack([x[~lab].mean(0) if (~lab).any() else m, x[lab].mean(0) if lab.any() else m])
    for _ in range(iters):
        lab = ((x - c[1]) ** 2).sum(1) < ((x - c[0]) ** 2).sum(1)
        if lab.all() or (~lab).all():
            break
        c = torch.stack([x[~lab].mean(0), x[lab].mean(0)])
    a = c[1] - c[0]
    n = a.norm().clamp_min(1e-12)
    return a / n, 0.5 * ((c[1] ** 2).sum() - (c[0] ** 2).sum()) / n


def choose(images: Tensor | None, tokens: Tensor | None, i: int, k: int, a: Tensor, b: Tensor) -> int:
    """Image i's k-th token: the side of facet (a, b) it is on (encoding), or the token given (decoding)."""
    if images is not None:
        return int(images[i] @ a >= b)
    assert tokens is not None
    return int(tokens[i, k])


def batch_size(images: Tensor | None, tokens: Tensor | None) -> int:
    src = images if images is not None else tokens
    assert src is not None
    return len(src)


class Codec:
    """The interface (V children per cell; bits per token = log2 V)."""

    name = "codec"
    V = 2

    def encode(self, images: Tensor, n: int) -> tuple[Tensor, Tensor]:
        return self._walk(images, None, n)

    def decode(self, tokens: Tensor) -> Tensor:
        return self._walk(None, tokens, tokens.shape[1])[1]

    def _walk(self, images: Tensor | None, tokens: Tensor | None, n: int) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


class PointTree(Codec):
    """Lloyd on a fixed set of points (real images, or a pool of generator samples): a cell's points are the set's
    points inside it, its mean theirs. Nodes are cached by their token prefix, so images that share a prefix share
    the work. Splitting stops where fewer than min_points remain."""

    def __init__(self, points: Tensor, name: str, min_points: int = 2, log=None):
        self.points, self.name, self.min_points, self.log = points, name, min_points, log
        self.inside: list = []  # (points left in each image's cell, by depth)
        self.cache: dict = {}

    def _node(self, prefix: tuple, idx: Tensor):
        if prefix not in self.cache:
            pts = self.points[idx]
            split = two_means(pts) if len(idx) >= self.min_points else None
            self.cache[prefix] = (pts.mean(0), split)
        return self.cache[prefix]

    def _walk(self, images, tokens, n):
        B = batch_size(images, tokens)
        dev = self.points.device
        out = torch.zeros(B, n + 1, self.points.shape[1], device=dev)
        toks = torch.zeros(B, n, dtype=torch.long, device=dev)
        left = torch.zeros(B, n + 1)
        idxs = [torch.arange(len(self.points), device=dev) for _ in range(B)]
        stopped = [False] * B
        for k in range(n + 1):
            for i in range(B):
                if stopped[i]:
                    out[i, k], left[i, k] = out[i, k - 1], left[i, k - 1]
                    continue
                mean, split = self._node(tuple(toks[i, :k].tolist()), idxs[i])
                out[i, k], left[i, k] = mean, len(idxs[i])
                if k == n:
                    continue
                if split is None:
                    stopped[i] = True
                    continue
                a, b = split
                tok = choose(images, tokens, i, k, a, b)
                toks[i, k] = tok
                side = self.points[idxs[i]] @ a >= b
                keep = idxs[i][side if tok == 1 else ~side]
                if len(keep) == 0:
                    stopped[i] = True
                    continue
                idxs[i] = keep
            if self.log:
                self.log(self.name, k, n, out[:, k], left[:, k])
        self.inside = left.T.tolist()
        return toks, out


class RealTree(PointTree):
    def __init__(self, real: Tensor, log=None):
        super().__init__(real, f"real-data tree ({len(real)} images)", 2, log)


class GeneratorTree(Codec):
    def __init__(self, net: UNet, samples: int = 256, steps: int = 16, gamma: float = 1.0, s_batch: int = 2,
                 fd: float = 0.05, chunk: int = 1024, min_inside: int = 8, log=None):
        self.net, self.M, self.steps, self.gamma = net, samples, steps, gamma
        self.s_batch, self.fd, self.chunk, self.min_inside = s_batch, fd, chunk, min_inside
        self.log = log
        self.name = f"generator tree ({samples} samples, {steps} Heun steps, gamma {gamma:g})"
        self.inside: list = []  # (share of each node's samples inside its cell, by depth, after a walk)

    def _f(self, t: float, x: Tensor) -> Tensor:
        dev = x.device
        with torch.no_grad():
            return torch.cat([self.net(torch.full((len(c),), t, device=dev), c.view(-1, 3, 32, 32)).flatten(1)
                              for c in x.split(self.chunk)])

    def _guided(self, t: float, x: Tensor, A: Tensor, bb: Tensor) -> Tensor:
        """x0 - eps predicted for x [B * M, D] at t, guided toward each image's cell (facets A [B, F, D], bb [B, F])."""
        e = self._f(t, x)
        if A.shape[1] == 0 or t <= 0:
            return e
        B, F, Dm = A.shape
        M, fd = self.M, self.fd
        Dx = (x + t * e).view(B, M, Dm)
        xs = x.view(B, M, Dm)[:, :self.s_batch]
        k = xs.shape[1]
        both = torch.cat([(xs[:, :, None] + fd * A[:, None]).reshape(-1, Dm), (xs[:, :, None] - fd * A[:, None]).reshape(-1, Dm)])
        eb = self._f(t, both)
        ep, em = eb[:len(eb) // 2].view(B, k, F, Dm), eb[len(eb) // 2:].view(B, k, F, Dm)
        Ja = A[:, None] + t * (ep - em) / (2 * fd)
        s = ((t * t / (1 - t)) * (Ja * A[:, None]).sum(-1).mean(1)).clamp_min(1e-8).sqrt()  # [B, F]
        z = (torch.einsum("bmd,bfd->bmf", Dx, A) - bb[:, None]) / s[:, None]
        ratio = torch.exp(-0.5 * z * z - torch.special.log_ndtr(z)) / math.sqrt(2 * math.pi)
        w = torch.einsum("bmf,bfd->bmd", ratio / s[:, None], A).reshape(-1, Dm)
        wn = w.norm(dim=1, keepdim=True).clamp_min(1e-12)
        u = w / wn
        Ju = u + t * (self._f(t, x + fd * u) - self._f(t, x - fd * u)) / (2 * fd)
        return e + self.gamma * t / (1 - t) * wn * Ju

    def _walk(self, images, tokens, n):
        dev = next(self.net.parameters()).device
        B = batch_size(images, tokens)
        Dm, M = 3 * 32 * 32, self.M
        A = torch.zeros(B, 0, Dm, device=dev)
        bb = torch.zeros(B, 0, device=dev)
        out = torch.zeros(B, n + 1, Dm, device=dev)
        toks = torch.zeros(B, n, dtype=torch.long, device=dev)
        ts = [1 - 1e-3 - (1 - 1e-3) * i / self.steps for i in range(self.steps + 1)]
        ts[-1] = 0.0
        self.inside = []
        for k in range(n + 1):
            z = torch.randn(M, Dm, device=dev, generator=torch.Generator(device=dev).manual_seed(1000 + k))
            x = z[None].expand(B, M, Dm).reshape(B * M, Dm).clone()  # (the same noise for every image: seeded by depth)
            for i in range(self.steps):
                t, u = ts[i], ts[i + 1]
                h = t - u
                v1 = self._guided(t, x, A, bb)
                xe = x + h * v1
                v2 = self._guided(u, xe, A, bb) if u > 0 else self._f(u, xe)
                x = x + h * 0.5 * (v1 + v2)
            x = x.clamp(-1, 1).view(B, M, Dm)
            ins = torch.ones(B, M, dtype=torch.bool, device=dev)
            for j in range(A.shape[1]):
                ins &= torch.einsum("bmd,bd->bm", x, A[:, j]) >= bb[:, j, None]
            self.inside.append(ins.float().mean(1).tolist())
            newA, newb = [], []
            for i in range(B):
                pts = x[i][ins[i]] if ins[i].sum() >= self.min_inside else x[i]
                out[i, k] = pts.mean(0)
                if k < n:
                    a, b = two_means(pts)
                    tok = choose(images, tokens, i, k, a, b)
                    toks[i, k] = tok
                    newA.append(a if tok == 1 else -a)
                    newb.append(b if tok == 1 else -b)
            if k < n:
                A = torch.cat([A, torch.stack(newA)[:, None]], 1)
                bb = torch.cat([bb, torch.stack(newb)[:, None]], 1)
            if self.log:
                self.log(k, n, out[:, k], ins)
        return toks, out


class RejectionTree(PointTree):
    def __init__(self, pool: Tensor, min_inside: int = 16, log=None):
        super().__init__(pool, f"rejection tree ({len(pool)} unguided samples)", min_inside, log)


def sample_pool(net: UNet, n: int, steps: int, chunk: int = 1024, seed: int = 7, log=None) -> Tensor:
    """n unguided samples [n, D] in [-1, 1] (Heun, steps steps from t = 1 - 1e-3, as GeneratorTree draws them)."""
    dev = next(net.parameters()).device
    ts = [1 - 1e-3 - (1 - 1e-3) * i / steps for i in range(steps + 1)]
    ts[-1] = 0.0
    g = torch.Generator(device=dev).manual_seed(seed)
    outs = []
    with torch.no_grad():
        for s in range(0, n, chunk):
            x = torch.randn(min(chunk, n - s), 3 * 32 * 32, device=dev, generator=g)
            for i in range(steps):
                t, u = ts[i], ts[i + 1]
                f1 = net(torch.full((len(x),), t, device=dev), x.view(-1, 3, 32, 32)).flatten(1)
                xe = x + (t - u) * f1
                f2 = net(torch.full((len(x),), u, device=dev), xe.view(-1, 3, 32, 32)).flatten(1)
                x = x + (t - u) * 0.5 * (f1 + f2)
            outs.append(x.clamp(-1, 1))
            if log:
                log(s + len(x), n)
    return torch.cat(outs)


class ESSTree(Codec):
    def __init__(self, G, samples: int = 256, moves: int = 4, tries: int = 24, chunk: int = 2048, dim: int = 3072,
                 log=None, name: str = "ESS tree", adapt: float = 0.0):
        self.G, self.M, self.moves, self.tries, self.chunk, self.dim = G, samples, moves, tries, chunk, dim
        # adapt > 0: each move's angle bracket starts at a width set per image, at a random offset around 0 (still a
        # valid slice sampler), instead of the full ellipse; the width is multiplied by exp(adapt * (first-try
        # acceptance - 0.5)) after each move, so about half the first tries land in the cell
        self.adapt = adapt
        self.log = log
        self.name = f"{name} ({samples} particles, {moves} ESS moves)"
        self.inside: list = []  # (share of each image's kept particles before resampling, by depth)
        self.stats: list = []  # (generator calls per particle per depth)
        self.distinct: list = []  # (mean share of each image's particles with distinct root ancestors, by depth)
        self.moved: list = []  # (mean squared move of a particle over its node's ESS moves / the cell's variance, by depth)
        self.facets: tuple = ()

    def _g(self, z: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat([self.G(c) for c in z.split(self.chunk)]).clamp(-1, 1)

    @staticmethod
    def _seed(k: int, prefix: tuple) -> int:
        h = 1469598103934665603
        for v in (k,) + prefix:
            h = ((h ^ (v + 1)) * 1099511628211) % (1 << 61)
        return h

    def _walk(self, images, tokens, n):
        B = batch_size(images, tokens)
        dev = next(self.G.parameters()).device
        M, D = self.M, self.dim
        out = torch.zeros(B, n + 1, D, device=dev)
        toks = torch.zeros(B, n, dtype=torch.long, device=dev)
        A = torch.zeros(B, 0, D, device=dev)
        bb = torch.zeros(B, 0, device=dev)
        gens = [torch.Generator(device=dev).manual_seed(self._seed(0, ())) for _ in range(B)]
        z = torch.stack([torch.randn(M, D, device=dev, generator=g) for g in gens])  # [B, M, D]
        x = self._g(z.view(-1, D)).view(B, M, D)
        anc = torch.arange(M, device=dev)[None].expand(B, M).clone()  # (each particle's root ancestor)
        self.inside, self.stats, self.distinct, self.moved = [], [], [], []
        width = torch.full((B,), 2 * math.pi, device=dev)
        for k in range(n + 1):
            calls = 0
            if k > 0:
                # keep the particles in the chosen child, resample to M, then move them with ESS inside the cell
                a, b = A[:, -1], bb[:, -1]
                keep = torch.einsum("bmd,bd->bm", x, a) >= b[:, None]
                self.inside.append(keep.float().mean(1).tolist())
                for i in range(B):
                    g = torch.Generator(device=dev).manual_seed(self._seed(k, tuple(toks[i, :k].tolist())))
                    gens[i] = g
                    idx = keep[i].nonzero()[:, 0]
                    if len(idx) == 0:
                        idx = torch.arange(M, device=dev)  # (no particle in the child: keep all, they start outside)
                    pick = idx[torch.randint(0, len(idx), (M,), device=dev, generator=g)]
                    z[i], x[i], anc[i] = z[i, pick], x[i, pick], anc[i, pick]
                before = x.clone()
                for _ in range(self.moves):
                    nu = torch.stack([torch.randn(M, D, device=dev, generator=gens[i]) for i in range(B)])
                    off = torch.stack([torch.rand(M, device=dev, generator=gens[i]) for i in range(B)])
                    w = width[:, None].expand(B, M)
                    lo, hi = -off * w, (1 - off) * w  # (a window of width w around 0, at a random offset)
                    u0 = torch.stack([torch.rand(M, device=dev, generator=gens[i]) for i in range(B)])
                    theta = lo + u0 * (hi - lo)
                    active = torch.ones(B, M, dtype=torch.bool, device=dev)
                    first = torch.full((B,), 0.5, device=dev)
                    for attempt in range(self.tries):
                        if not active.any():
                            break
                        bi, mi = active.nonzero(as_tuple=True)
                        th = theta[bi, mi][:, None]
                        zp = z[bi, mi] * torch.cos(th) + nu[bi, mi] * torch.sin(th)
                        xp = self._g(zp)
                        calls += len(bi)
                        ok = ((torch.einsum("pd,pfd->pf", xp, A[bi]) >= bb[bi]).all(1))
                        z[bi[ok], mi[ok]], x[bi[ok], mi[ok]] = zp[ok], xp[ok]
                        active[bi[ok], mi[ok]] = False
                        if attempt == 0:
                            first = 1 - active.float().mean(1)
                        nb, nm = bi[~ok], mi[~ok]
                        tneg = theta[nb, nm] < 0
                        lo[nb[tneg], nm[tneg]] = theta[nb[tneg], nm[tneg]]
                        hi[nb[~tneg], nm[~tneg]] = theta[nb[~tneg], nm[~tneg]]
                        u = torch.stack([torch.rand(M, device=dev, generator=gens[i]) for i in range(B)])
                        theta = torch.where(active, lo + u * (hi - lo), theta)
                    if self.adapt > 0:
                        width = (width * torch.exp(self.adapt * (first - 0.5))).clamp(1e-4, 2 * math.pi)
            self.stats.append(calls / (B * M))
            self.distinct.append(sum(len(torch.unique(anc[i])) for i in range(B)) / (B * M))
            if k > 0:
                spread = (x - x.mean(1, keepdim=True)).square().sum(2).mean(1).clamp_min(1e-12)  # [B]
                self.moved.append(((x - before).square().sum(2).mean(1) / spread).mean().item())
            else:
                self.moved.append(float("nan"))
            newA, newb = [], []
            for i in range(B):
                out[i, k] = x[i].mean(0)
                if k < n:
                    a, b = two_means(x[i])
                    tok = choose(images, tokens, i, k, a, b)
                    toks[i, k] = tok
                    newA.append(a if tok == 1 else -a)
                    newb.append(b if tok == 1 else -b)
            if k < n:
                A = torch.cat([A, torch.stack(newA)[:, None]], 1)
                bb = torch.cat([bb, torch.stack(newb)[:, None]], 1)
            if self.log:
                ins = torch.tensor(self.inside[-1]) if self.inside else torch.ones(B)
                self.log(self.name, k, n, out[:, k], ins, self.stats[-1], self.distinct[-1], self.moved[-1])
        self.facets = (A, bb)  # (each image's cell after n tokens: A x >= bb)
        return toks, out


def box_depths(n: int) -> list[int]:
    """Depths where BoxTree computes its mean image: each up to 64, every 16 up to 512, then every 64, and n."""
    ks = [k for k in range(n + 1) if k <= 64 or (k <= 512 and k % 16 == 0) or k % 64 == 0]
    return ks if ks[-1] == n else ks + [n]


class BoxTree(Codec):
    """The noise-space box codec (the user, 12-02). An image's noise z (a generator run backwards, `invert`) is mapped
    to the unit cube by u = Phi(z), coordinate by coordinate; u ~ uniform there exactly when z ~ N(0, I). A cell is a
    box in the cube; each token (V = 2) halves one coordinate of it, naming the half that holds u. The decoder replays
    the halvings from the tokens. Its image after k tokens: the one-step generator G's mean over the box (from `samples`
    points spread uniformly in it, the same relative points at every depth), at box_depths(n); and, in .extra, G at the
    box's center, at every depth.

    order "cycle": coordinates in a fixed seeded order, each halved once before any is halved again.
    order "sensitive": in each box, the coordinate whose halving most reduces the image's variance to first order,
    diag(J^T J)_j (w_j / phi(z_j))^2 at the box's center (J: G's Jacobian in z; w_j: the box's width in u; phi(z_j):
    du/dz there). diag(J^T J) is estimated from `probes` vector-Jacobian products J^T v with v ~ N(0, I) seeded by the
    depth, and refreshed every `refresh` tokens; the decoder computes the same estimate from the same box."""

    def __init__(self, G, invert, order: str = "cycle", samples: int = 64, probes: int = 16, refresh: int = 16,
                 chunk: int = 512, grad_chunk: int = 64, dim: int = 3072, log=None):
        assert order in ("cycle", "sensitive"), order
        self.G, self.invert, self.order, self.M = G, invert, order, samples
        self.probes, self.refresh, self.chunk, self.grad_chunk, self.dim, self.log = probes, refresh, chunk, grad_chunk, dim, log
        self.name = f"box tree, {'cyclic' if order == 'cycle' else 'most sensitive coordinate'}"
        self.depths: list[int] = []
        self.extra: dict = {}
        self.floor = float("nan")  # (mse, on [0, 1], of G at the image's own noise: no code can beat it)

    @staticmethod
    def _z(u: Tensor) -> Tensor:
        return torch.special.ndtri(u.clamp(1e-15, 1 - 1e-15)).float()

    def _g(self, z: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat([self.G(c) for c in z.split(self.chunk)]).clamp(-1, 1)

    def _diag(self, z: Tensor, k: int) -> Tensor:
        """Estimate diag(J^T J) [B, D] at noise z [B, D] (double)."""
        B, D, P = len(z), self.dim, self.probes
        g = torch.Generator(device=z.device).manual_seed(10_000 + k)
        v = torch.randn(P, D, device=z.device, generator=g)
        zz = z.float().repeat_interleave(P, 0)
        vv = v.repeat(B, 1)
        out = []
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True), torch.enable_grad():
            for zc, vc in zip(zz.split(self.grad_chunk), vv.split(self.grad_chunk)):
                zc = zc.detach().requires_grad_(True)
                (grad,) = torch.autograd.grad((self.G.sample(zc) * vc).sum(), zc)
                out.append(grad.double())
        return torch.cat(out).view(B, P, D).square().mean(1)

    def _walk(self, images, tokens, n):
        B, D = batch_size(images, tokens), self.dim
        dev = next(self.G.parameters()).device
        u = None
        if images is not None:
            z = torch.cat([self.invert(c) for c in images.split(self.chunk)])
            u = torch.special.ndtr(z.double())
            self.floor = ((self._g(self._z(u)) - images) ** 2).mean().item() / 4
        lo = torch.zeros(B, D, dtype=torch.float64, device=dev)
        hi = torch.ones_like(lo)
        rows = torch.arange(B, device=dev)
        toks = torch.zeros(B, n, dtype=torch.long, device=dev)
        self.depths = box_depths(n)
        at = {k: i for i, k in enumerate(self.depths)}
        mean = torch.zeros(B, len(self.depths), D, device=dev)
        center = torch.zeros(B, n + 1, D, device=dev)
        r = torch.rand(self.M, D, dtype=torch.float64, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
        perm = torch.randperm(D, generator=torch.Generator().manual_seed(1)).to(dev)
        diag = torch.zeros(B, D, dtype=torch.float64, device=dev)
        for k in range(n + 1):
            c = (lo + hi) / 2
            center[:, k] = self._g(self._z(c))
            if k in at:
                pts = lo[:, None] + (hi - lo)[:, None] * r[None]  # [B, M, D]
                mean[:, at[k]] = self._g(self._z(pts.view(-1, D))).view(B, self.M, D).mean(1)
            if self.log:
                self.log(self.name, k, n, center[:, k], mean[:, at[k]] if k in at else None)
            if k == n:
                break
            if self.order == "cycle":
                j = perm[k % D].expand(B)
            else:
                zc = torch.special.ndtri(c)
                if k % self.refresh == 0:
                    diag = self._diag(zc, k)
                w = hi - lo
                score = diag * (w / torch.exp(-zc ** 2 / 2)) ** 2  # (the constant 1 / sqrt(2 pi) dropped)
                j = torch.where(w > 1e-12, score, torch.full_like(score, -1.0)).argmax(1)
            mid = c[rows, j]
            if u is not None:
                t = (u[rows, j] >= mid).long()
            else:
                assert tokens is not None
                t = tokens[:, k].long()
            toks[:, k] = t
            lo[rows, j] = torch.where(t == 1, mid, lo[rows, j])
            hi[rows, j] = torch.where(t == 1, hi[rows, j], mid)
        self.extra = {f"{self.name}, generator at the center": (list(range(n + 1)), center)}
        return toks, mean


class SamplerTree(Codec):
    """Pixel-space 2-means tree over a one-step generator's images, the cell filled by a cellsample.Sampler: at each
    node keep the particles on the chosen side, resample them back to M, move them (sampler), then split the cell by
    2-means on their images. Randomness: one stream per image, seeded by its node (depth and token prefix)."""

    def __init__(self, G, sampler, samples: int = 128, dim: int = 3072, log=None, name: str = "sampler tree"):
        self.G, self.sampler, self.M, self.dim, self.log = G, sampler, samples, dim, log
        self.name = f"{name} ({sampler.kind}, {samples} particles, {sampler.moves} moves)"
        self.inside: list = []

    def _walk(self, images, tokens, n):
        from dvae.cellsample import Streams, gen

        B, M, D = batch_size(images, tokens), self.M, self.dim
        dev = next(self.G.parameters()).device
        out = torch.zeros(B, n + 1, D, device=dev)
        toks = torch.zeros(B, n, dtype=torch.long, device=dev)
        A = torch.zeros(B, 0, D, device=dev)
        bb = torch.zeros(B, 0, device=dev)
        gens = [torch.Generator(device=dev).manual_seed(ESSTree._seed(0, ())) for _ in range(B)]
        z = torch.stack([torch.randn(M, D, device=dev, generator=g) for g in gens])
        x = gen(self.G, z.view(-1, D)).view(B, M, D)
        anc = torch.arange(M, device=dev)[None].expand(B, M).clone()
        self.inside = []
        self.sampler.width, self.sampler.vjps = {}, 0
        for k in range(n + 1):
            calls, moved = 0, float("nan")
            if k > 0:
                keep = torch.einsum("bmd,bd->bm", x, A[:, -1]) >= bb[:, -1][:, None]
                self.inside.append(keep.float().mean(1).tolist())
                for i in range(B):
                    gens[i] = torch.Generator(device=dev).manual_seed(ESSTree._seed(k, tuple(toks[i, :k].tolist())))
                    idx = keep[i].nonzero()[:, 0]
                    if len(idx) == 0:
                        idx = torch.arange(M, device=dev)
                    pick = idx[torch.randint(0, len(idx), (M,), device=dev, generator=gens[i])]
                    z[i], x[i], anc[i] = z[i, pick], x[i, pick], anc[i, pick]
                before = x.clone()
                vjps = self.sampler.vjps
                z, x, calls = self.sampler(z, x, A, bb, Streams(gens))
                calls += 3 * (self.sampler.vjps - vjps)
                spread = (x - x.mean(1, keepdim=True)).square().sum(2).mean(1).clamp_min(1e-12)
                moved = ((x - before).square().sum(2).mean(1) / spread).mean().item()
            newA, newb = [], []
            for i in range(B):
                out[i, k] = x[i].mean(0)
                if k < n:
                    a, b = two_means(x[i])
                    tok = choose(images, tokens, i, k, a, b)
                    toks[i, k] = tok
                    newA.append(a if tok == 1 else -a)
                    newb.append(b if tok == 1 else -b)
            if k < n:
                A = torch.cat([A, torch.stack(newA)[:, None]], 1)
                bb = torch.cat([bb, torch.stack(newb)[:, None]], 1)
            if self.log:
                ins = torch.tensor(self.inside[-1]) if self.inside else torch.ones(B)
                distinct = sum(len(torch.unique(anc[i])) for i in range(B)) / (B * M)
                self.log(self.name, k, n, out[:, k], ins, calls / (B * M), distinct, moved)
        return toks, out
