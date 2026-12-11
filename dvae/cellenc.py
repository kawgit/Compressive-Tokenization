"""A cell-conditioned flow over a node's V k-means centroids (the user, 12-04): the encoder of a generator-driven tree.
build_gentree.py splits a node by k-means on many images drawn inside it; this network learns to produce those V
centroids from the cell alone (its facets and its own centroid), by flow matching onto the k-means results, so a
split costs a few network passes instead of thousands of draws.

The centroids are a set (k-means gives them in no particular order), so the network is permutation-equivariant:
each centroid is an image run through one shared small U-Net, and at 8 x 8 all V centroids' positions attend to
each other and to the cell's facet tokens (as dvae/cellflow.py's correction reads a cell). Training is plain flow
matching: each target set gets independent noise, in the order k-means gave it (the user, 12-05; the earlier
noise-to-target pairing by cheapest assignment is gone from training). match() remains for pairing samples with
targets in evaluations.

The flow runs on the centroids' offsets from the cell's own centroid over a scale sigma(depth) (a log-linear fit to
the training data's spread at each depth): r = (c - own) / sigma, path x_t = (1 - t) r + t z, t = 1 noise, the
network predicting r - z (the base U-Net's convention). With direct=True the flow runs on the centroids themselves
(r = c, in pixel space, like the decoder's images); sigma then only enters as a conditioning feature.

How the network reads the cell (cell_enc):
  - "legacy": a wall's token is its normal's projection plus an MLP of (the own centroid's signed distance to it over
    sigma, its age, the distance), plus the time; the time and (log sigma, depth / 100) embeddings drive the U-Net.
  - "rope" (the user's, 12-05): no sigma, age or depth anywhere. A wall's token is LayerNorm(its normal's projection
    + the time's), whose channel pairs are then rotated by the own centroid's signed distance to the wall times
    geometric frequencies (wavelengths rope_min..rope_max, in [-1, 1] pixel units; RoPE-style). The time alone
    drives the U-Net. (The rotation is of the token itself; the attention blocks' pre-norm LayerNorm then sees the
    rotated token, so this is not RoPE's rotation of queries and keys inside attention.)
  - "centroids" (the user's split-set idea, 12-05, in place of walls): no walls. Every past split on the path to the
    cell gives V tokens, one per centroid: LayerNorm(the centroid's projection (the same linear map of the whole
    image as rope's normals) + a learned embedding of positive (the chosen child, whose cell this is inside) or
    negative + a learned embedding of the split's layer (1 = the root's split) + the time's). No rotation, no
    distances. The root has no past splits, so no tokens (as it has no walls). The time alone drives the U-Net.
With adaln=True the 8 x 8 attention blocks are DiT's adaLN-zero blocks driven by the time embedding (shift, scale and
gate from it); otherwise only the U-Net's ResBlocks and the tokens see the time.
Every mode has the network see the V noisy centroids (one U-Net pass each, the own centroid as 3 more channels) and
attends across them and to the wall tokens.
"""

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dvae.cellflow import CrossBlock, _cast, signed
from dvae.unet import ResBlock, sinusoid, zero_init

_PERMS: dict[tuple[int, str], Tensor] = {}


def match(z: Tensor, r: Tensor) -> Tensor:
    """r [B, V, D] reordered so that r[b, i] is the one paired with z[b, i] at the least total squared
    distance (for evaluations: pairing sampled centroids with targets) (every order tried: V! = 40320 at V = 8)."""
    B, V, _ = z.shape
    key = (V, str(z.device))
    if key not in _PERMS:
        _PERMS[key] = torch.tensor(list(itertools.permutations(range(V))), device=z.device)
    perms = _PERMS[key]  # [P, V]
    cost = torch.cdist(z.float(), r.float()).square()  # [B, V(noise), V(target)]
    tot = cost[:, torch.arange(V, device=z.device)[None], perms].sum(-1)  # [B, P]
    best = perms[tot.argmin(1)]  # [B, V]
    return r.gather(1, best[..., None].expand_as(r))


class AdaBlock(nn.Module):
    """CrossBlock with DiT's adaLN-zero: the queries' LayerNorms shifted and scaled, and the attention's and MLP's
    outputs gated, by a linear map (zero at init) of the embedding e [B, E]."""

    def __init__(self, c: int, heads: int, e: int):
        super().__init__()
        self.nq = nn.LayerNorm(c, elementwise_affine=False)
        self.nk = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.nf = nn.LayerNorm(c, elementwise_affine=False)
        self.ff = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        lin = nn.Linear(e, 6 * c)
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)
        self.mod = nn.Sequential(nn.SiLU(), lin)

    def forward(self, h: Tensor, tok: Tensor | None, e: Tensor) -> Tensor:
        """Positions h [B, P, C] attend to tok [B, F, C] (None: to themselves, modulated like the queries)."""
        b1, s1, g1, b2, s2, g2 = self.mod(e)[:, None].chunk(6, -1)
        q = self.nq(h) * (1 + s1) + b1
        k = q if tok is None else self.nk(tok)
        h = h + g1 * self.attn(q, k, k, need_weights=False)[0]
        return h + g2 * self.ff(self.nf(h) * (1 + s2) + b2)


class ConvBlock(nn.Module):
    """GN, SiLU, conv; GN, SiLU, conv (zero at first); plus a skip (ResBlock without a time embedding)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(32, cout), nn.Conv2d(cout, cout, 3, padding=1)
        zero_init(self.c2)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))


class GridTrunk(nn.Module):
    """A cell's feature grids at 32, 16 and 8 (chans[0..2] channels) from its walls alone, no time and no noisy input
    (the user's shared trunk, 12-09: trained by a decoder head on real images, then frozen under an encoder; grids
    for the convolutional inductive bias). The cell is read as images: its own centroid through a conv down-path
    (32 -> 16 -> 8); each wall's normal (an image itself, scaled by sqrt(D) to unit pixel scale) through a shared
    4 x 4 patch conv to an 8 x 8 grid, plus an embedding of the centroid's signed distance to the wall (rope's
    frequencies); at each of the 64 positions, attention from the centroid's features there over the walls (order
    free) pools them in. Then ConvBlocks and self-attention over the 64 positions at 8, and an up-path with the
    down-path's skips (8 -> 16 -> 32). A CentroidFlow(grid=True) reads the grids through forward's cell_grid."""

    omega: Tensor

    def __init__(self, D=3072, chans=(64, 96, 128), heads=4, blocks=2, rope_min=0.5, rope_max=500.0):
        super().__init__()
        c0, c1, c2 = chans
        self.config = dict(D=D, chans=tuple(chans), heads=heads, blocks=blocks, rope_min=rope_min, rope_max=rope_max)
        self.D = D
        lam = torch.exp(torch.linspace(math.log(rope_min), math.log(rope_max), c2 // 2))
        self.register_buffer("omega", 2 * math.pi / lam, persistent=False)
        self.stem = nn.Conv2d(3, c0, 3, padding=1)
        self.b32 = ConvBlock(c0, c0)
        self.d16, self.b16 = nn.Conv2d(c0, c1, 3, stride=2, padding=1), ConvBlock(c1, c1)
        self.d8, self.b8 = nn.Conv2d(c1, c2, 3, stride=2, padding=1), ConvBlock(c2, c2)
        self.w_patch = nn.Conv2d(3, c2, 4, stride=4)
        self.w_dist = nn.Sequential(nn.Linear(c2, c2), nn.SiLU(), nn.Linear(c2, c2))
        self.w_norm, self.q_norm = nn.LayerNorm(c2), nn.LayerNorm(c2)
        self.pool = nn.MultiheadAttention(c2, heads, batch_first=True)
        zero_init(self.pool.out_proj)
        self.pos = nn.Parameter(torch.randn(64, c2) * 0.02)
        self.mids = nn.ModuleList(ConvBlock(c2, c2) for _ in range(blocks))
        self.attns = nn.ModuleList(CrossBlock(c2, heads) for _ in range(blocks))
        self.u16 = ConvBlock(c2 + c1, c1)
        self.u32 = ConvBlock(c1 + c0, c0)

    def forward(self, nhat: Tensor, off: Tensor, own: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The cell's facets nhat [B, F, D], off [B, F]; own [B, D] (its centroid, in [-1, 1]): grids [B, c0, 32,
        32], [B, c1, 16, 16], [B, c2, 8, 8]."""
        B, Fw = nhat.shape[:2]
        s = signed(nhat, off, own.flatten(1))  # [B, F]
        g32 = self.b32(self.stem(own.view(B, 3, 32, 32)))
        g16 = self.b16(self.d16(g32))
        g8 = self.b8(self.d8(g16))
        C2 = g8.shape[1]
        wv = self.w_patch(_cast(nhat, self.w_patch.weight).reshape(B * Fw, 3, 32, 32) * math.sqrt(self.D))
        ang = s.float()[..., None] * self.omega  # [B, F, c2 / 2]
        de = self.w_dist(torch.cat([ang.cos(), ang.sin()], -1).to(wv.dtype))  # [B, F, c2]
        wv = wv.view(B, Fw, C2, 64).permute(0, 3, 1, 2) + de[:, None]  # [B, 64, F, c2]
        kv = self.w_norm(wv.reshape(B * 64, Fw, C2))
        q = self.q_norm(g8.flatten(2).transpose(1, 2).reshape(B * 64, 1, C2))
        pooled = self.pool(q, kv, kv, need_weights=False)[0].view(B, 64, C2)
        h = g8 + pooled.transpose(1, 2).reshape(B, C2, 8, 8)
        for cb, ab in zip(self.mids, self.attns):
            h = cb(h)
            t_ = h.flatten(2).transpose(1, 2) + self.pos
            h = ab(t_, t_).transpose(1, 2).reshape(B, C2, 8, 8)
        u16 = self.u16(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), g16], 1))
        u32 = self.u32(torch.cat([F.interpolate(u16, scale_factor=2.0, mode="nearest"), g32], 1))
        return u32, u16, h


class CentroidFlow(nn.Module):
    """The x0 - eps prediction [B, V, 3, 32, 32] for a node's centroids, on to_path's scale (see the module's
    docstring)."""

    omega: Tensor  # (a buffer: the rotary frequencies)

    def __init__(self, D=3072, V=8, width=128, chans=(64, 96, 128), heads=4, blocks=2, sig_a=0.0, sig_b=0.0,
                 direct=False, cell_enc="legacy", rope_min=0.5, rope_max=500.0, adaln=False, two_times=False,
                 grid=False, xin=0):
        super().__init__()
        assert chans[-1] == width and width % 2 == 0
        assert cell_enc in ("legacy", "rope", "centroids"), cell_enc
        self.config = dict(D=D, V=V, width=width, chans=tuple(chans), heads=heads, blocks=blocks, sig_a=sig_a,
                           sig_b=sig_b, direct=direct, cell_enc=cell_enc, rope_min=rope_min, rope_max=rope_max,
                           adaln=adaln, two_times=two_times, grid=grid, xin=xin)
        self.adaln = adaln
        self.V = V
        self.direct = direct
        self.cell_enc = cell_enc
        lam = torch.exp(torch.linspace(math.log(rope_min), math.log(rope_max), width // 2))
        self.register_buffer("omega", 2 * math.pi / lam, persistent=False)  # [width / 2] angular frequencies
        self.sig_a, self.sig_b = sig_a, sig_b
        e = 4 * chans[0]
        self.e0 = chans[0]
        self.temb = nn.Sequential(nn.Linear(chans[0], e), nn.SiLU(), nn.Linear(e, e))
        # (two_times: a second embedding, of the interval t - r for MeanFlow's average velocity u(z, r, t), added to
        # t's; its last layer zero, so the network starts as a plain flow, as dvae/unet.py's)
        self.remb = nn.Sequential(nn.Linear(chans[0], e), nn.SiLU(), nn.Linear(e, e)) if two_times else None
        if self.remb is not None:
            zero_init(self.remb[2])
        if cell_enc == "legacy":
            self.demb = nn.Sequential(nn.Linear(2, e), nn.SiLU(), nn.Linear(e, e))
        self.stem = nn.Conv2d(6 + xin, chans[0], 3, padding=1)  # (xin: forward's x_extra channels)
        self.r32 = ResBlock(chans[0], chans[0], e, 0.0)
        self.d16 = nn.Conv2d(chans[0], chans[1], 3, stride=2, padding=1)
        self.r16 = ResBlock(chans[1], chans[1], e, 0.0)
        self.d8 = nn.Conv2d(chans[1], chans[2], 3, stride=2, padding=1)
        self.r8 = ResBlock(chans[2], chans[2], e, 0.0)
        self.pos = nn.Parameter(torch.randn(64, width) * 0.02)
        blk = (lambda: AdaBlock(width, heads, e)) if adaln else (lambda: CrossBlock(width, heads))
        self.selfs = nn.ModuleList(blk() for _ in range(blocks))
        self.cross = nn.ModuleList(blk() for _ in range(blocks))
        self.u8 = ResBlock(chans[2], chans[2], e, 0.0)
        self.u16 = ResBlock(chans[2] + chans[1], chans[1], e, 0.0)
        self.u32 = ResBlock(chans[1] + chans[0], chans[0], e, 0.0)
        self.out_norm, self.out = nn.GroupNorm(32, chans[0]), nn.Conv2d(chans[0], 3, 3, padding=1)
        zero_init(self.out)
        self.n_in = nn.Linear(D, width, bias=False)
        if cell_enc == "legacy":
            self.f_in = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.t_in = nn.Linear(e, width)
        self.tok_norm = nn.LayerNorm(width)
        if cell_enc == "centroids":
            self.sign_emb = nn.Embedding(2, width)  # 0: negative, 1: positive (chosen)
            self.layer_emb = nn.Embedding(128, width)  # a past split's layer (row 0 unused: layers count from 1)
        if grid:  # (a GridTrunk's grids: added at each resolution by 1 x 1 convs, zero at first; the 8 x 8 one's
            # positions the cross-attention tokens, in place of cell_enc's)
            self.g32, self.g16, self.g8 = (nn.Conv2d(c, c, 1) for c in chans)
            for m_ in (self.g32, self.g16, self.g8):
                zero_init(m_)
            self.g_tok = nn.Linear(width, width)
            self.g_pos = nn.Parameter(torch.randn(64, width) * 0.02)

    def sigma(self, depth: Tensor) -> Tensor:
        """The offsets' scale at each depth [B] (float)."""
        return torch.exp(self.sig_a + self.sig_b * depth.float())

    def to_path(self, C: Tensor, own: Tensor, depth: Tensor) -> Tensor:
        """Centroids C [B, V, D] (own [B, D], depth [B]) in the flow's space: themselves (direct) or their offsets
        from own over sigma(depth)."""
        if self.direct:
            return C
        return (C - own[:, None]) / self.sigma(depth)[:, None, None]

    def from_path(self, r: Tensor, own: Tensor, depth: Tensor) -> Tensor:
        """to_path's inverse."""
        if self.direct:
            return r
        return own[:, None] + self.sigma(depth)[:, None, None] * r

    def forward(self, t: Tensor, xt: Tensor, own: Tensor, depth: Tensor, nhat: Tensor, off: Tensor,
                age: Tensor, splits: Tensor | None = None, chosen: Tensor | None = None,
                dt: Tensor | None = None, cell_grid: tuple[Tensor, Tensor, Tensor] | None = None,
                x_extra: Tensor | None = None) -> Tensor:
        """t [B]; xt [B, V, 3, 32, 32] (on the path, in to_path's space); own [B, 3, 32, 32] (the cell's centroid, in
        [-1, 1]); depth [B] (the node's); the cell's facets nhat [B, F, D], off [B, F], age [B, F]; (centroids) the
        path's past splits [B, K, Vs, D] and the chosen child of each [B, K] (the walls are then unused; Vs the tree's
        split size, which may differ from this network's V, e.g. a V = 1 decoder of images in the cell); dt [B]
        (two_times): t - r, the output then the average of x0 - eps over [r, t] (none: 0, the instantaneous one);
        cell_grid (grid=True): a GridTrunk's grids of the cells, the cell read only through them; x_extra [B, xin, 32,
        32]: more input channels (e.g. a frozen base's denoised estimate, for a correction head)."""
        B, V = xt.shape[:2]
        e = self.temb(sinusoid(t * 1000, self.e0))
        if self.remb is not None and dt is not None:
            e = e + self.remb(sinusoid(dt * 1000, self.e0))
        if cell_grid is not None:
            tok = self.tok_norm(self.g_tok(cell_grid[2].flatten(2).transpose(1, 2)) + self.g_pos + self.t_in(e)[:, None])
        elif self.cell_enc == "centroids":
            assert splits is not None and chosen is not None
            K, Vs = splits.shape[1], splits.shape[2]  # (a split's centroids: V, but for a V = 1 decoder the tree's)
            pos = F.one_hot(chosen, Vs)  # [B, K, Vs]: 1 at the chosen child
            lay = torch.arange(1, K + 1, device=xt.device)[None, :, None].expand(B, K, Vs)
            tok = (self.n_in(_cast(splits, self.n_in.weight)) + self.sign_emb(pos) + self.layer_emb(lay)
                   + self.t_in(e)[:, None, None]).flatten(1, 2)  # [B, K V, width]
            tok = self.tok_norm(tok)
        elif self.cell_enc == "rope":
            s = signed(nhat, off, own.flatten(1))  # [B, F]: the cell centroid's distance to each wall (<= 0)
            tok = self.tok_norm(self.n_in(_cast(nhat, self.n_in.weight)) + self.t_in(e)[:, None]).float()
            ang = s.float()[..., None] * self.omega  # [B, F, width / 2]
            cos, sin = ang.cos(), ang.sin()
            x1, x2 = tok[..., 0::2], tok[..., 1::2]
            tok = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
        else:
            s = signed(nhat, off, own.flatten(1))
            sig = self.sigma(depth)
            e = e + self.demb(torch.stack([sig.log(), depth.float() / 100], -1))
            feats = torch.stack([(s / sig[:, None]).clamp(-50, 50), age, s.clamp(-20, 20)], -1)
            tok = self.tok_norm(self.n_in(_cast(nhat, self.n_in.weight)) + self.f_in(feats) + self.t_in(e)[:, None])
        eV = e.repeat_interleave(V, 0)
        x = torch.cat([xt.flatten(0, 1), own.repeat_interleave(V, 0)]
                      + ([] if x_extra is None else [x_extra.repeat_interleave(V, 0)]), 1)  # [B V, 6 + xin, 32, 32]
        if cell_grid is not None:
            gr = [m_(g_).repeat_interleave(V, 0) for m_, g_ in zip((self.g32, self.g16, self.g8), cell_grid)]
            h32 = self.r32(self.stem(x) + gr[0], eV)
            h16 = self.r16(self.d16(h32) + gr[1], eV)
            h8 = self.r8(self.d8(h16) + gr[2], eV)
        else:
            h32 = self.r32(self.stem(x), eV)
            h16 = self.r16(self.d16(h32), eV)
            h8 = self.r8(self.d8(h16), eV)
        W = h8.shape[1]
        h = (h8.flatten(2).transpose(1, 2) + self.pos).reshape(B, V * 64, W)
        for sb, cb in zip(self.selfs, self.cross):
            if isinstance(sb, AdaBlock) and isinstance(cb, AdaBlock):
                h = sb(h, None, e)  # (every centroid's positions with every other's)
                h = cb(h, tok, e)
            else:
                h = sb(h, h)
                h = cb(h, tok)
        h8 = self.u8(h.reshape(B * V, 64, W).transpose(1, 2).reshape(h8.shape), eV)
        u = self.u16(torch.cat([F.interpolate(h8, scale_factor=2.0, mode="nearest"), h16], 1), eV)
        u = self.u32(torch.cat([F.interpolate(u, scale_factor=2.0, mode="nearest"), h32], 1), eV)
        return self.out(F.silu(self.out_norm(u))).float().view(B, V, 3, 32, 32)


@torch.no_grad()
def sample_centroids(net: CentroidFlow, own: Tensor, depth: Tensor, walls, z: Tensor, steps: int, amp,
                     method: str = "euler", splits: Tensor | None = None, chosen: Tensor | None = None,
                     fwd=None, cell_grid: tuple[Tensor, Tensor, Tensor] | None = None) -> Tensor:
    """V centroids [B, V, D] for cells (own [B, D], depth [B], walls (nhat, off, age)) from noise z [B, V, D], by
    steps of uniform t from 1 to 0: Euler (one network pass a step) or Heun (the Euler step's end point's velocity
    averaged in: two passes a step, but the last step is plain Euler, as in Karras et al. 2022 (EDM), so 2 steps - 1
    passes in all. The network only ever saw t = 0 at exact targets, so its velocity at t = 0 at an Euler end point,
    which is slightly off the targets, is meaningless; correcting there too ruined Heun at few steps, 1061f). fwd:
    net's forward to call in its place (e.g. its torch.compile'd version); cell_grid: a GridTrunk's grids of the cells."""
    B, V, D = z.shape
    f_net = net if fwd is None else fwd
    own_img = own.view(B, 3, 32, 32).float()

    def vel(t: float, x_: Tensor) -> Tensor:
        with amp():
            return f_net(torch.full((B,), t, device=z.device), x_, own_img, depth, *walls, splits, chosen,
                         cell_grid=cell_grid).float()

    x = flow_sample(vel, z.view(B, V, 3, 32, 32), steps, method)
    return net.from_path(x.view(B, V, D), own.float(), depth)


@torch.no_grad()
def flow_sample(vel, z: Tensor, steps: int, method: str = "euler") -> Tensor:
    """The flow's sample from noise z (any shape) by vel(t: float, x) -> velocity (x0 - eps), steps of uniform t from
    1 to 0: Euler, or Heun with a plain Euler last step (see sample_centroids)."""
    assert method in ("euler", "heun"), method
    x = z.float()
    for i in range(steps):
        t, u = 1 - i / steps, 1 - (i + 1) / steps
        f = vel(t, x)
        if method == "heun" and i < steps - 1:
            f = (f + vel(u, x + (t - u) * f)) / 2
        x = x + (t - u) * f
    return x


def fit_sigma(depths: Tensor, spread: Tensor) -> tuple[float, float]:
    """log sigma = a + b depth, least squares over per-depth spreads (RMS offsets)."""
    k, y = depths.double(), spread.double().log()
    b = float(((k - k.mean()) * (y - y.mean())).sum() / ((k - k.mean()).square().sum()).clamp_min(1e-12))
    return float(y.mean() - b * k.mean()), b


def parameters_m(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6


__all__ = ["match", "CentroidFlow", "sample_centroids", "flow_sample", "fit_sigma", "parameters_m", "math"]
