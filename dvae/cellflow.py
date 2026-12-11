"""Cell-conditioned flow matching (the user, 12-03): a frozen base flow-matching model (954's U-Net, which predicts
x0 - eps on the path x_t = (1 - t) x0 + t eps, t = 1 noise, images in [-1, 1]) plus a small correction network whose
output is added to the base's, so that the sum samples p(x | cell) for a cell of a k-means tree. The correction reads
the cell as a set of tokens, one per facet (a Voronoi wall along the cell's path: n . y <= b, n a unit normal, in
the base's [-1, 1] image space), by cross-attention.

Each facet token is an embedding of its normal plus one of its signed distance to the base's denoised estimate
y0 = x_t + t f_base (as is, and over the noise's scale t / (1 - t), where that estimate is that uncertain), and of
its age (how many depths ago its split was). Two heads: a small U-Net whose 8 x 8 middle attends to the tokens, and
a facet head, where each token, having attended to the image, gives a weight on its own normal (the guidance term
of one halfspace under a Gaussian posterior lies along its normal). Both start at zero, so an untrained correction
leaves the base as it is. With k > 0 only the k facets nearest y0 (by |distance|) are read, re-picked at each call.

Walls come from a V-way tree (dvae/vway.py): an image at a node with predicted mean mu and centroids q [V, D]
(offsets from mu) is in cell v when |x - mu - q_v| is least, so cell v's walls against siblings j are
(q_j - q_v) . x <= (q_j - q_v) . mu + (|q_j|^2 - |q_v|^2) / 2, in the tree's [0, 1] pixel space (x = (y + 1) / 2).
"""

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dvae.unet import ResBlock, sinusoid, zero_init


@torch.no_grad()
def walls_of(mu: Tensor, q: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Cell v [N]'s walls against its V - 1 siblings, for nodes with predicted means mu [N, D] and centroids q
    [N, V, D] (the tree's [0, 1] space): unit normals [N, V - 1, D] (float16) and offsets [N, V - 1] (float32) in
    the base's [-1, 1] space, so that the cell is n . y <= b."""
    N, V, D = q.shape
    q = q.float()
    others = torch.arange(V, device=q.device)[None].expand(N, V)
    others = others[others != v[:, None]].view(N, V - 1)
    qv = q[torch.arange(N, device=q.device), v]  # [N, D]
    qj = q.gather(1, others[..., None].expand(N, V - 1, D))  # [N, V - 1, D]
    n = qj - qv[:, None]
    b = (n * mu.float()[:, None]).sum(-1) + (qj.square().sum(-1) - qv.square().sum(-1)[:, None]) / 2
    # (y = 2x - 1: n . x <= b  <=>  n . y <= 2b - sum(n))
    b = 2 * b - n.sum(-1)
    norm = n.norm(dim=-1).clamp_min(1e-12)
    return (n / norm[..., None]).half(), b / norm


@torch.no_grad()
def child_of(y: Tensor, mu: Tensor, q: Tensor) -> Tensor:
    """Which of its node's V cells each image y [N, D] (the base's [-1, 1] space) is in: nearest of mu + q [N, V, D]
    (the tree's [0, 1] space), as dvae/vway.py's cells_of decides."""
    R = (y.float() + 1) / 2 - mu.float()
    q = q.float()
    return (q.square().sum(-1) - 2 * torch.einsum("nd,nvd->nv", R, q)).argmin(-1)


def signed(nhat: Tensor, off: Tensor, y: Tensor) -> Tensor:
    """Each facet's signed distance n . y - b [B, F] for images y [B, D] (positive: outside): in nhat's float16
    with float32 accumulation (never bfloat16 autocast: the distances are small next to |y|) on a GPU."""
    with torch.autocast(y.device.type, enabled=False):
        if y.device.type == "cuda":
            return torch.bmm(nhat, y.to(nhat.dtype)[..., None]).squeeze(-1).float() - off
        return torch.bmm(nhat.float(), y.float()[..., None]).squeeze(-1) - off


def _cast(x: Tensor, like: Tensor) -> Tensor:
    """x as is under autocast (which casts it), else in like's dtype."""
    return x if torch.is_autocast_enabled(x.device.type) else x.to(like.dtype)


class CrossBlock(nn.Module):
    """Image positions [B, P, C] attend to facet tokens [B, F, C] (pre-norm, residual, zero-init output), then an
    MLP."""

    def __init__(self, c, heads):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(c), nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.nf = nn.LayerNorm(c)
        self.ff = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        zero_init(self.attn.out_proj)
        zero_init(self.ff[2])

    def forward(self, h: Tensor, tok: Tensor) -> Tensor:
        k = self.nk(tok)
        h = h + self.attn(self.nq(h), k, k, need_weights=False)[0]
        return h + self.ff(self.nf(h))


class Corrector(nn.Module):
    """The correction to the base's x0 - eps prediction for an image in a cell given by its facets (see the
    module's docstring)."""

    def __init__(self, D=3072, width=128, chans=(64, 96, 128), heads=4, blocks=2, k=0):
        super().__init__()
        assert chans[-1] == width, "the 8 x 8 middle is as wide as the tokens"
        self.config = dict(D=D, width=width, chans=tuple(chans), heads=heads, blocks=blocks, k=k)
        self.k = k
        e = 4 * chans[0]
        self.e0 = chans[0]
        self.temb = nn.Sequential(nn.Linear(chans[0], e), nn.SiLU(), nn.Linear(e, e))
        self.stem = nn.Conv2d(6, chans[0], 3, padding=1)
        self.r32 = ResBlock(chans[0], chans[0], e, 0.0)
        self.d16 = nn.Conv2d(chans[0], chans[1], 3, stride=2, padding=1)
        self.r16 = ResBlock(chans[1], chans[1], e, 0.0)
        self.d8 = nn.Conv2d(chans[1], chans[2], 3, stride=2, padding=1)
        self.r8 = ResBlock(chans[2], chans[2], e, 0.0)
        self.pos = nn.Parameter(torch.randn(64, width) * 0.02)
        self.cross = nn.ModuleList(CrossBlock(width, heads) for _ in range(blocks))
        self.u8 = ResBlock(chans[2], chans[2], e, 0.0)
        self.u16 = ResBlock(chans[2] + chans[1], chans[1], e, 0.0)
        self.u32 = ResBlock(chans[1] + chans[0], chans[0], e, 0.0)
        self.out_norm, self.out = nn.GroupNorm(32, chans[0]), nn.Conv2d(chans[0], 3, 3, padding=1)
        zero_init(self.out)
        # facet tokens
        self.n_in = nn.Linear(D, width, bias=False)
        self.f_in = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.t_in = nn.Linear(e, width)
        self.tok_norm = nn.LayerNorm(width)
        # facet head: tokens attend to the image's 8 x 8 features, then each gives a weight on its normal
        self.back = CrossBlock(width, heads)
        self.w = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        zero_init(self.w[3])

    def forward(self, t: Tensor, xt: Tensor, fb: Tensor, nhat: Tensor, off: Tensor, age: Tensor) -> Tensor:
        """The correction [B, 3, 32, 32] at noise levels t [B] for x_t and the base's prediction fb (both
        [B, 3, 32, 32]), cells' facets nhat [B, F, D] (unit normals), off [B, F] and age [B, F] (depths since the
        facet's split, over the depth)."""
        B = len(xt)
        y0 = xt + t[:, None, None, None] * fb
        e = self.temb(sinusoid(t * 1000, self.e0))
        s = signed(nhat, off, y0.flatten(1))  # [B, F]
        if self.k and s.shape[1] > self.k:
            idx = s.abs().topk(self.k, dim=1, largest=False).indices
            s, age = s.gather(1, idx), age.gather(1, idx)
            nhat = nhat.gather(1, idx[..., None].expand(-1, -1, nhat.shape[2]))
        scale = (t / (1 - t).clamp_min(1e-3)).clamp_min(1e-3)[:, None]
        feats = torch.stack([s.clamp(-20, 20), (s / scale).clamp(-20, 20), age, (s > 0).float()], -1)
        tok = self.tok_norm(self.n_in(_cast(nhat, self.n_in.weight)) + self.f_in(feats) + self.t_in(e)[:, None])
        h32 = self.r32(self.stem(torch.cat([xt, y0], 1)), e)
        h16 = self.r16(self.d16(h32), e)
        h8 = self.r8(self.d8(h16), e)
        h = h8.flatten(2).transpose(1, 2) + self.pos  # [B, 64, width]
        for blk in self.cross:
            h = blk(h, tok)
        tok = self.back(tok, h)
        w = self.w(tok)  # [B, F, 1]
        along = torch.bmm(_cast(w.transpose(1, 2), w), _cast(nhat, w)).float().view(B, 3, 32, 32)
        h8 = self.u8(h.transpose(1, 2).reshape(h8.shape), e)
        u = self.u16(torch.cat([F.interpolate(h8, scale_factor=2.0, mode="nearest"), h16], 1), e)
        u = self.u32(torch.cat([F.interpolate(u, scale_factor=2.0, mode="nearest"), h32], 1), e)
        return self.out(F.silu(self.out_norm(u))).float() + along


def velocity(base: Callable[..., Tensor], corr: Corrector | None, t: Tensor, x: Tensor, walls) -> Tensor:
    """The x0 - eps prediction of base plus corr (base alone when corr is None) at x [B, 3, 32, 32], t [B];
    walls: (nhat, off, age) for corr."""
    fb = base(t, x).float()
    if corr is None:
        return fb
    return fb + corr(t, x, fb, *walls)


@torch.no_grad()
def sample(base: Callable[..., Tensor], corr: Corrector | None, walls, n: int, steps: int, gen: torch.Generator,
           amp, device) -> Tensor:
    """n images [n, 3, 32, 32] in [-1, 1] from noise by Heun steps of uniform t from 1 to 0 (denoise_leaves.py's
    sample_from), each in its own cell (walls' rows)."""
    x = torch.randn((n, 3, 32, 32), device=device, generator=gen)
    ts = [1 - i / steps for i in range(steps + 1)]
    for i in range(steps):
        s, u = ts[i], ts[i + 1]
        with amp():
            f1 = velocity(base, corr, torch.full((n,), s, device=device), x, walls)
            xe = x + (s - u) * f1
            f2 = velocity(base, corr, torch.full((n,), u, device=device), xe, walls)
        x = x + (s - u) * 0.5 * (f1 + f2)
    return x.clamp(-1, 1)


@torch.no_grad()
def project(y: Tensor, nhat: Tensor, off: Tensor, tol=1e-5, max_sweeps=200) -> Tensor:
    """y [B, D] moved into its cell (n . y <= b for each facet: nhat [B, F, D] unit normals, off [B, F]) and into
    the image range [-1, 1], by projecting onto one violated set at a time (float32). Each move is a projection onto
    a convex set holding every image of the cell (a halfspace, or the range), so none takes y further from any of
    them: the mse to an image in the cell never rises."""
    n = nhat.float()
    y = y.float().clamp(-1, 1)
    for _ in range(max_sweeps):
        s = torch.bmm(n, y[..., None]).squeeze(-1) - off  # [B, F]
        bad = (s > tol).any(0).nonzero().flatten().tolist()
        if not bad:
            break
        for j in bad:
            sj = (n[:, j] * y).sum(-1) - off[:, j]
            y = y - sj.clamp_min(0)[:, None] * n[:, j]
        y = y.clamp(-1, 1)
    return y


@torch.no_grad()
def sample_projected(base: Callable[..., Tensor], corr: Corrector | None, walls, n: int, steps: int,
                     gen: torch.Generator | None, amp, device, exact=None, noise: Tensor | None = None) -> Tensor:
    """n images [n, 3, 32, 32] in [-1, 1] from noise by deterministic DDIM steps of uniform t from 1 to 0, with
    each step's denoised estimate x0 = x + t f projected onto the cell (project) before the step: x_u = (1 - u)
    x0' + u eps', eps' the noise that x and x0' imply. The last step returns the projected estimate, so every image
    lands in its cell. walls (nhat, off, age) are what corr reads; exact (nhat, off), if given, the walls projected
    onto (else walls'). noise [n, 3, 32, 32], if given, is the starting noise (else drawn from gen)."""
    nx, bx = (walls[0], walls[1]) if exact is None else exact
    x = noise if noise is not None else torch.randn((n, 3, 32, 32), device=device, generator=gen)
    ts = [1 - i / steps for i in range(steps + 1)]
    for i in range(steps):
        t, u = ts[i], ts[i + 1]
        with amp():
            f = velocity(base, corr, torch.full((n,), t, device=device), x, walls)
        x0 = project((x + t * f).flatten(1), nx, bx)
        e = (x.flatten(1) - (1 - t) * x0) / t
        x = ((1 - u) * x0 + u * e).view(n, 3, 32, 32)
    return x


def parameters_m(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6


__all__ = ["walls_of", "child_of", "signed", "Corrector", "velocity", "sample", "project", "sample_projected",
           "parameters_m"]
