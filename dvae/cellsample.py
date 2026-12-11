"""Sampling a one-step generator's images inside a pixel-space cell: z ~ N(0, I) conditioned on A G(z) >= b (rows of A
are facet normals in pixels). Particles z [B, M, D] (B images' cells, M particles each), their images x = G(z).

Moves are elliptical slice sampling (Murray et al. 2010) on a block of z: z = f + s, with f held fixed and s (the
block's part, Gaussian under the prior) moved on the ellipse s cos t + nu sin t, nu drawn from the block's prior. A
block is the whole of z, or its projection onto span(Q) or onto the complement of span(Q) for an orthonormal Q
[B, D, r]: the prior N(0, I) factorizes across the two, so each is an exact move on the cell's distribution.

Generalized ESS (Nishihara et al. 2014) inside span(Q) ("gblock"): the ellipse comes from a Gaussian N(m, C) fitted to
the particles' coordinates c = Q^T z (centered on the cell, shaped like it) instead of the prior's N(0, I), and the
slice is taken on the ratio N(c; 0, I) / N(c; m, C) (times the cell's indicator), so the target is still exact.

block ESS (the user's direction, 12-02): Q spans J^T a_i, each facet's normal pulled back through G's Jacobian at the
cell's center. To first order no facet constrains z off span(Q), so moves there can be long; moves inside span(Q) are
short but low-dimensional.
"""

import math

import torch
from torch import Tensor


class Streams:
    """Random numbers with one stream per image (generators [B]), so an image's draws don't depend on the others in
    its batch (a decoder can retrace one image alone). Without generators: the global stream."""

    def __init__(self, gens: list | None = None):
        self.gens = gens

    def rand(self, B: int, *shape: int, device, which: Tensor | None = None) -> Tensor:
        """[B, *shape] uniforms; with which [B] bool, only those images draw (the rest get zeros and their streams
        stay where they are)."""
        if self.gens is None:
            return torch.rand(B, *shape, device=device)
        assert len(self.gens) == B
        out = torch.zeros(B, *shape, device=device)
        for i, g in enumerate(self.gens):
            if which is None or which[i]:
                out[i] = torch.rand(*shape, device=device, generator=g)
        return out

    def randn(self, B: int, *shape: int, device) -> Tensor:
        if self.gens is None:
            return torch.randn(B, *shape, device=device)
        assert len(self.gens) == B
        return torch.stack([torch.randn(*shape, device=device, generator=g) for g in self.gens])


def gen(G, z: Tensor, chunk: int = 2048) -> Tensor:
    with torch.no_grad():
        return torch.cat([G(c) for c in z.split(chunk)]).clamp(-1, 1)


def inside(x: Tensor, bi: Tensor, A: Tensor, b: Tensor) -> Tensor:
    """x [P, D] belonging to images bi [P]; A [B, K, D], b [B, K] -> [P] bool (K = 0: all True). (One matrix product
    against every image's facets, then each particle's own, instead of gathering a [P, K, D] copy of A.)"""
    B, K, D = A.shape
    if K == 0:
        return torch.ones(len(x), dtype=torch.bool, device=x.device)
    v = (x @ A.reshape(B * K, D).T).view(len(x), B, K)
    return (v[torch.arange(len(x), device=x.device), bi] >= b[bi]).all(1)


def ess_move(G, fixed: Tensor, s: Tensor, nu: Tensor, x: Tensor, A: Tensor, b: Tensor, width: Tensor,
             tries: int = 24, chunk: int = 2048, rng: Streams = Streams()) -> tuple[Tensor, Tensor, int, Tensor]:
    """One slice-sampling move of every particle on its ellipse fixed + s cos t + nu sin t (all [B, M, D]), within a
    window of width[b] around t = 0 at a random offset (width 2 pi: the whole ellipse). Returns the new z, its images,
    generator calls, and each image's share of particles accepted at the first try. A particle that finds nothing in
    `tries` stays put."""
    B, M, D = s.shape
    dev = s.device
    z = fixed + s
    off = rng.rand(B, M, device=dev)
    w = width[:, None].expand(B, M)
    lo, hi = -off * w, (1 - off) * w
    theta = lo + rng.rand(B, M, device=dev) * (hi - lo)
    active = torch.ones(B, M, dtype=torch.bool, device=dev)
    first = torch.full((B,), 0.5, device=dev)
    calls = 0
    z, x = z.clone(), x.clone()
    for attempt in range(tries):
        if not active.any():
            break
        bi, mi = active.nonzero(as_tuple=True)
        th = theta[bi, mi][:, None]
        zp = fixed[bi, mi] + s[bi, mi] * torch.cos(th) + nu[bi, mi] * torch.sin(th)
        xp = gen(G, zp, chunk)
        calls += len(bi)
        ok = inside(xp, bi, A, b)
        z[bi[ok], mi[ok]], x[bi[ok], mi[ok]] = zp[ok], xp[ok]
        active[bi[ok], mi[ok]] = False
        if attempt == 0:
            first = 1 - active.float().mean(1)
        nb, nm = bi[~ok], mi[~ok]
        tneg = theta[nb, nm] < 0
        lo[nb[tneg], nm[tneg]] = theta[nb[tneg], nm[tneg]]
        hi[nb[~tneg], nm[~tneg]] = theta[nb[~tneg], nm[~tneg]]
        theta = torch.where(active, lo + rng.rand(B, M, device=dev, which=active.any(1)) * (hi - lo), theta)
    return z, x, calls, first


def gess_move(G, fixed: Tensor, Q: Tensor, c: Tensor, mu: Tensor, L: Tensor, mask: Tensor, x: Tensor, A: Tensor,
              b: Tensor, width: Tensor, tries: int = 24, chunk: int = 2048,
              rng: Streams = Streams()) -> tuple[Tensor, Tensor, Tensor, int, Tensor]:
    """Generalized ESS on the coordinates c [B, M, r] of z = fixed + Q c (Q [B, D, r]), with the Gaussian N(mu [B, r],
    L L^T) as the ellipse and the slice on log N(c; 0, I) - log N(c; mu, L L^T). Coordinates outside mask [B, r]
    (directions Q doesn't have) stay 0. Returns z, x, c, calls, first-try acceptance [B]."""
    B, M, r = c.shape
    dev = c.device

    def loglik(cc, bi):  # cc [P, r] of images bi
        d = cc - mu[bi]
        w = torch.linalg.solve_triangular(L[bi], d[..., None], upper=False)[..., 0]
        return -0.5 * cc.square().sum(1) + 0.5 * w.square().sum(1)

    all_b = torch.arange(B, device=dev)[:, None].expand(B, M).reshape(-1)
    y = (loglik(c.reshape(-1, r), all_b) + torch.log(rng.rand(B, M, device=dev).view(-1))).view(B, M)
    nu = torch.einsum("brs,bms->bmr", L, rng.randn(B, M, r, device=dev)) * mask[:, None]
    off = rng.rand(B, M, device=dev)
    w = width[:, None].expand(B, M)
    lo, hi = -off * w, (1 - off) * w
    theta = lo + rng.rand(B, M, device=dev) * (hi - lo)
    active = torch.ones(B, M, dtype=torch.bool, device=dev)
    first = torch.full((B,), 0.5, device=dev)
    calls = 0
    c, x = c.clone(), x.clone()
    z = fixed + torch.einsum("bdr,bmr->bmd", Q, c)
    for attempt in range(tries):
        if not active.any():
            break
        bi, mi = active.nonzero(as_tuple=True)
        th = theta[bi, mi][:, None]
        cp = mu[bi] + (c[bi, mi] - mu[bi]) * torch.cos(th) + nu[bi, mi] * torch.sin(th)
        cp = cp * mask[bi]
        cfull = c.clone()
        cfull[bi, mi] = cp
        zp = (fixed + torch.einsum("bdr,bmr->bmd", Q, cfull))[bi, mi]  # (per image, not a [P, D, r] gather of Q)
        ok = loglik(cp, bi) > y[bi, mi]
        xp = torch.zeros_like(zp)
        if ok.any():
            xp[ok] = gen(G, zp[ok], chunk)
            calls += int(ok.sum())
            ok[ok.clone()] = inside(xp[ok], bi[ok], A, b)
        z[bi[ok], mi[ok]], x[bi[ok], mi[ok]], c[bi[ok], mi[ok]] = zp[ok], xp[ok], cp[ok]
        active[bi[ok], mi[ok]] = False
        if attempt == 0:
            first = 1 - active.float().mean(1)
        nb, nm = bi[~ok], mi[~ok]
        tneg = theta[nb, nm] < 0
        lo[nb[tneg], nm[tneg]] = theta[nb[tneg], nm[tneg]]
        hi[nb[~tneg], nm[~tneg]] = theta[nb[~tneg], nm[~tneg]]
        theta = torch.where(active, lo + rng.rand(B, M, device=dev, which=active.any(1)) * (hi - lo), theta)
    return z, x, c, calls, first


def fit(c: Tensor, mask: Tensor, shrink: float = 0.2, inflate: float = 1.5, floor: float = 0.05) -> tuple[Tensor, Tensor]:
    """A Gaussian for the particles' coordinates c [B, M, r]: their mean, and their covariance shrunk toward its
    diagonal, inflated (a slightly wide ellipse is safer than a narrow one) and floored by floor * I (so particles
    collapsed onto a few points, e.g. after resampling, still get an ellipse that moves). Coordinates outside mask: mean 0,
    variance 1 (they never move). Returns mu [B, r] and a Cholesky factor L [B, r, r]."""
    B, M, r = c.shape
    mu = c.mean(1) * mask
    d = c - mu[:, None]
    S = d.transpose(1, 2) @ d / max(M - 1, 1)
    S = (1 - shrink) * S + shrink * torch.diag_embed(S.diagonal(dim1=1, dim2=2))
    S = inflate * S + (floor + 1e-6) * torch.eye(r, device=c.device)
    keep = mask[:, :, None] * mask[:, None, :]
    S = S * keep + torch.diag_embed(1 - mask)
    return mu, torch.linalg.cholesky(S)


def pullback(G, zc: Tensor, A: Tensor, grad_chunk: int = 128) -> Tensor:
    """J(zc)^T a for each facet: zc [B, D], A [B, K, D] -> [B, K, D] (vector-Jacobian products, K per image)."""
    B, K, D = A.shape
    zz = zc[:, None].expand(B, K, D).reshape(-1, D)
    aa = A.reshape(-1, D)
    out = []
    with torch.enable_grad():
        for zcn, ac in zip(zz.split(grad_chunk), aa.split(grad_chunk)):
            zcn = zcn.detach().requires_grad_(True)
            (g,) = torch.autograd.grad((G.sample(zcn) * ac).sum(), zcn)
            out.append(g)
    return torch.cat(out).view(B, K, D)


def basis(U: Tensor, tol: float = 1e-6) -> Tensor:
    """Orthonormal basis [B, D, K] of span(U[b]) for U [B, K, D]; columns for directions U doesn't reach are zero."""
    dev = U.device
    Q, R = torch.linalg.qr(U.transpose(1, 2).double().cpu())  # Q [B, D, K] (on the CPU: deterministic, no cusolver handle)
    Q, R = Q.to(dev, U.dtype), R.to(dev, U.dtype)
    keep = R.diagonal(dim1=1, dim2=2).abs() > tol * R.diagonal(dim1=1, dim2=2).abs().amax(1, keepdim=True).clamp_min(1e-30)
    return Q * keep[:, None, :]


def project(v: Tensor, Q: Tensor) -> Tensor:
    """v [B, M, D] onto span(Q) for Q [B, D, r]."""
    return torch.einsum("bdr,bmr->bmd", Q, torch.einsum("bdr,bmd->bmr", Q, v))


class Sampler:
    """Moves a cell's particles. kind "ess": whole-z moves; "block": alternating moves off and on span(Q) (the
    facets' pulled-back normals at the particles' mean z); "gblock": the same, with generalized ESS on span(Q). Each block's window width adapts (adapt > 0) so that about
    half of its first tries land in the cell."""

    def __init__(self, G, kind: str = "ess", moves: int = 4, tries: int = 24, adapt: float = 2.0, chunk: int = 2048):
        assert kind in ("ess", "block", "gblock"), kind
        self.G, self.kind, self.moves, self.tries, self.adapt, self.chunk = G, kind, moves, tries, adapt, chunk
        self.width: dict = {}
        self.vjps = 0
        self.first: dict = {}
        self.rng = Streams()

    def _w(self, key: str, B: int, dev) -> Tensor:
        if key not in self.width:
            self.width[key] = torch.full((B,), 2 * math.pi, device=dev)
        return self.width[key]

    def _move(self, key, fixed, s, nu, x, A, b):
        w = self._w(key, len(s), s.device)
        z, x, calls, first = ess_move(self.G, fixed, s, nu, x, A, b, w, self.tries, self.chunk, self.rng)
        if self.adapt > 0:
            self.width[key] = (w * torch.exp(self.adapt * (first - 0.5))).clamp(1e-4, 2 * math.pi)
        self.first[key] = first.mean().item()
        return z, x, calls

    def __call__(self, z: Tensor, x: Tensor, A: Tensor, b: Tensor, rng: Streams = Streams()) -> tuple[Tensor, Tensor, int]:
        self.rng = rng
        calls = 0
        if self.kind in ("block", "gblock") and A.shape[1] > 0:
            Q = basis(pullback(self.G, z.mean(1), A))
            self.vjps += A.shape[0] * A.shape[1]
        else:
            Q = None
        for _ in range(self.moves):
            if Q is None:
                z, x, c = self._move("all", torch.zeros_like(z), z, rng.randn(*z.shape, device=z.device), x, A, b)
                calls += c
                continue
            par = project(z, Q)
            nu = rng.randn(*z.shape, device=z.device)
            nu = nu - project(nu, Q)
            z, x, c = self._move("off", par, z - par, nu, x, A, b)  # (off span(Q): the long moves)
            calls += c
            if self.kind == "gblock":
                mask = (Q.square().sum(1) > 0).float()  # [B, r]
                co = torch.einsum("bdr,bmd->bmr", Q, z)
                mu, L = fit(co, mask)
                w = self._w("on", len(z), z.device)
                z, x, _, c, first = gess_move(self.G, z - torch.einsum("bdr,bmr->bmd", Q, co), Q, co, mu, L, mask, x, A,
                                              b, w, self.tries, self.chunk, rng)
                if self.adapt > 0:
                    self.width["on"] = (w * torch.exp(self.adapt * (first - 0.5))).clamp(1e-4, 2 * math.pi)
                self.first["on"] = first.mean().item()
                calls += c
                continue
            par = project(z, Q)
            nu = project(rng.randn(*z.shape, device=z.device), Q)
            z, x, c = self._move("on", z - par, par, nu, x, A, b)  # (within span(Q))
            calls += c
        return z, x, calls
