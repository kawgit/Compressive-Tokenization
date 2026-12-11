"""A node of a V-way tree described by its centroid and the halfspaces that bound it (the user's design,
2026-11-17), read by one encoder for every network that reads nodes: the tree's step networks (dvae/vway.py's
VHalfStepNet), the prior and the discriminator (dvae/halfprior.py).

A node's centroid is the point its parent split on (the parent's mean plus the partition centroid q_c of the cell
it is: the image's nearest); its mean is the average image that reaches it (what the tree's networks predict). The
node is the set of images nearer to q_c than to each sibling centroid q_v at every depth of its code: an
intersection of halfspaces, each bounded by the bisector of q_c and q_v. A halfspace is kept as a plane, its unit
normal n (pointing out of the cell) and offset b (n . x = b on it); seen from the node's centroid C it is the point
on the plane nearest C, C + delta n with delta = b - n . C (positive when C is inside, as it is for the node's own
sibling facets: there it is the midpoint of q_c and q_v).

A node at depth d has 7 (d + 1) such facets at V = 8. A node keeps the k nearest to its centroid (|delta|): a child
takes its parent's k, adds its own V - 1 sibling facets and keeps the k nearest to its own centroid (keep_nearest).
A facet dropped once does not come back (an approximation of the k nearest of all; train_halfprior.py measures how
often the two differ).

HalfEncoder reads a node: its centroid as one token (a linear map of the raw vector, the tree's mean a constant in
its bias), then one token per kept facet (its normal, log |delta|, whether the centroid is inside it, whether it
exists: a shallow node has fewer, and how many depths ago it was made, in powers of two), with self-attention among
them; every layer's normalized tokens are the node's memory and the centroid token's last state its summary, as
dvae/node.py's NodeEncoder.

HalfState is a Group's (dvae/components.py) per-node facets, for the tree's own step networks: every node's
centroid, mean and k planes (normals in 8 bits, a scale per plane), made for the children whenever the group descends
(dvae/vway.py's split_rows and vdescend).

Coordinates: every point is relative to the tree's mean (as a Group's remainders are: R = X - mean - the node's
mean), and the centroids q of a split are offsets from the node's mean (its remainder space).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from dvae.deltatree import EPS, Block

AGES = 16  # facet ages embedded in powers of two: 1, 2-3, 4-7, ...


def bisectors(q: Tensor, token: Tensor, mu: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The facets of the cell token [M] (long) of a split by centroids q [M, V, D] (offsets from the node's mean mu
    [M, D]): each sibling's bisector, as unit normals n [M, V, D] pointing out of the cell, offsets b [M, V] and
    whether it is one [M, V] (not the cell's own centroid, nor a centroid equal to it)."""
    q = q.float()
    qc = q[torch.arange(len(q), device=q.device), token][:, None]
    diff = q - qc
    length = diff.norm(dim=-1)
    n = diff / length.clamp_min(EPS)[..., None]
    b = (n * (mu.float()[:, None] + 0.5 * (q + qc))).sum(-1)
    valid = (length > EPS) & (torch.arange(q.shape[1], device=q.device) != token[:, None])
    return n, b, valid


def keep_nearest(n: Tensor, b: Tensor, valid: Tensor, C: Tensor, k: int) -> tuple[Tensor, Tensor, Tensor]:
    """Of candidate planes n [M, F, D], b [M, F] (valid [M, F]; F >= k), the k nearest to points C [M, D]: their
    indices [M, k], signed distances delta [M, k] (b - n . C) and validity [M, k] (an invalid one only where fewer
    than k are valid)."""
    delta = b - torch.einsum("mfd,md->mf", n, C.float())
    score = delta.abs().masked_fill(~valid, float("inf"))
    idx = score.topk(k, -1, largest=False).indices
    return idx, delta.gather(1, idx), valid.gather(1, idx)


def age_bucket(age: Tensor) -> Tensor:
    """Ages >= 1 (long) as powers of two, 0 .. AGES - 1."""
    return torch.log2(age.clamp_min(1).float()).floor().long().clamp(0, AGES - 1)


class LatentConv(nn.Module):
    """Vectors [N, D] read as the latents' C x H x W pictures by a small convolutional net: [N, W]. One reads
    images (a centroid, a mean), another deltas (a facet's direction from the centroid)."""

    def __init__(self, shape, width, channels=32):
        super().__init__()
        C, H, W = shape
        self.shape = tuple(shape)
        self.net = nn.Sequential(nn.Conv2d(C, channels, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels, channels, 3, stride=2, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels, 2 * channels, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(),
                                 nn.Linear(2 * channels * ((H + 3) // 4) * ((W + 3) // 4), width))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x.reshape(-1, *self.shape))


class CentroidConv(nn.Module):
    """(For an ablation: predicted points.) A centroid [B, D] read by a small convolutional net (a depth embedding
    added per channel): a token [B, W] and that many predicted points' offsets from it [B, points, D] (zero at
    first)."""

    def __init__(self, shape, width, channels=64, blocks=3, points=1, depths=0):
        super().__init__()
        C, H, W = shape
        self.shape, self.points = tuple(shape), points
        self.stem = nn.Conv2d(C, channels, 3, padding=1)
        self.depth = nn.Embedding(depths + 1, channels) if depths > 0 else None
        self.blocks = nn.ModuleList(nn.Sequential(nn.GroupNorm(8, channels), nn.SiLU(),
                                                  nn.Conv2d(channels, channels, 3, padding=1)) for _ in range(blocks))
        self.point = nn.Conv2d(channels, C * points, 3, padding=1)
        nn.init.zeros_(self.point.weight)
        assert self.point.bias is not None
        nn.init.zeros_(self.point.bias)

    def forward(self, x: Tensor, d: Tensor | None) -> tuple[None, Tensor]:
        B = len(x)
        h = self.stem(x.float().view(B, *self.shape))
        if self.depth is not None and d is not None:
            h = h + self.depth(d)[:, :, None, None]
        for blk in self.blocks:
            h = h + blk(h)
        return None, self.point(h).float().view(B, self.points, -1)


KINDS = dict(centroid=0, parent=1, facet=2, last=3)  # (token kinds)


class HalfEncoder(nn.Module):
    """A node's memory (each layer's normalized tokens [B, T, W], the centroid's first) and summary [B, W] (see
    the module's docstring). Tokens: the centroid; optionally the parent's mean; the k kept facets; optionally the
    last split's facets (the node's own sibling bisectors, always there). A facet token reads its direction from
    the centroid to its plane (sign(delta) n: the projection of the centroid on the plane, less the centroid, made
    a unit vector) and, beside it, log |delta|, whether the centroid is inside and whether the facet exists, its
    age in powers of two and its kind. With conv > 0 (and shape, the latents' C x H x W) the images (centroid,
    parent's mean) are read by one LatentConv of that many channels and the facets' directions by another, else by
    linear maps. depths > 0: a depth embedding on the centroid token (a network serving every depth; the tree's
    step networks serve one each). points > 0 (an ablation): given points' signed distances to each facet over the
    centroid's, as more facet features (forward's offsets: each point's offset from the centroid)."""

    def __init__(self, D=512, k=32, width=128, layers=4, heads=4, dropout=0.0, depths=0, conv=0, shape=None,
                 points=0):
        super().__init__()
        self.k, self.points = k, points
        assert not conv or shape is not None, "conv readers need the latents' shape"
        self.img = LatentConv(shape, width, conv) if conv else nn.Linear(D, width)
        self.dlt = LatentConv(shape, width, conv) if conv else nn.Linear(D, width)
        self.facet_in = nn.Linear(3 + points, width)  # (log |delta|, inside, exists, the points')
        self.age = nn.Embedding(AGES, width)
        self.kind = nn.Embedding(len(KINDS), width)
        self.depth = nn.Embedding(depths + 1, width) if depths > 0 else None
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.out_norm = nn.LayerNorm(width)

    def facets(self, n: Tensor, delta: Tensor, age: Tensor, valid: Tensor, kind: str,
               offsets: Tensor | None = None) -> Tensor:
        """Facet tokens [B, F, W] of normals n [B, F, D], signed distances delta [B, F], ages [B, F], validity
        [B, F]."""
        B, F, D = n.shape
        e = valid.float()[..., None]
        direction = n.float() * torch.where(delta >= 0, 1.0, -1.0)[..., None] * e
        feats = [delta.float().abs().clamp_min(EPS).log()[..., None] * e, (delta > 0).float()[..., None] * e, e]
        if self.points:
            assert offsets is not None, "a HalfEncoder with points reads each call's offsets"
            t = delta.float()[..., None] - torch.einsum("bfd,bmd->bfm", n.float(), offsets.float())
            feats.append((t / delta.float().abs().clamp_min(EPS)[..., None]).clamp(-10, 10) * e)
        tok = self.dlt(direction.reshape(B * F, D)).view(B, F, -1) + self.facet_in(torch.cat(feats, -1))
        return tok + (self.age(age_bucket(age)) + self.kind.weight[KINDS[kind]]) * e

    def forward(self, C: Tensor, n: Tensor, delta: Tensor, age: Tensor, valid: Tensor, d: Tensor | None = None,
                parent: Tensor | None = None, last: tuple[Tensor, Tensor, Tensor] | None = None,
                offsets: Tensor | None = None) -> tuple[list[Tensor], Tensor]:
        """C [B, D] centroids, n [B, k, D] kept facets' normals, delta [B, k] the centroid's signed distances to
        them, age [B, k] (long, >= 1 where valid) depths since each was made, valid [B, k]; d [B] (long) depths;
        parent [B, D] the parent's mean; last (normals [B, L, D], signed distances [B, L], validity [B, L]) the
        last split's facets (age 1); offsets [B, points, D] (points > 0)."""
        c = self.img(C.float()) + self.kind.weight[KINDS["centroid"]]
        if self.depth is not None:
            assert d is not None, "a HalfEncoder serving every depth reads each node's depth"
            c = c + self.depth(d)
        tokens = [c[:, None]]
        if parent is not None:
            tokens.append((self.img(parent.float()) + self.kind.weight[KINDS["parent"]])[:, None])
        tokens.append(self.facets(n, delta, age, valid, "facet", offsets))
        if last is not None:
            ln, ld, lv = last
            tokens.append(self.facets(ln, ld, torch.ones_like(ld, dtype=torch.long), lv, "last", offsets))
        m = torch.cat(tokens, 1)
        mems = []
        for blk in self.blocks:
            m, x = blk(m)
            mems.append(x)
        return mems, self.out_norm(m[:, 0])


class HalfEncoderV1(nn.Module):
    """(The first version, kept so that trees trained with it replay: --net half runs before the conv readers.) A node's memory (each layer's normalized tokens [B, 1 + k, W], the centroid's first) and summary [B, W]
    (see the module's docstring). depths > 0: a depth embedding on the centroid token (a network serving every
    depth; the tree's step networks serve one each)."""

    def __init__(self, D=512, k=32, width=128, layers=4, heads=4, dropout=0.0, depths=0):
        super().__init__()
        self.k = k
        self.cent_in = nn.Linear(D, width)
        self.facet_in = nn.Linear(D + 3, width)  # (normal, log |delta|, inside, exists)
        self.age = nn.Embedding(AGES, width)
        self.depth = nn.Embedding(depths + 1, width) if depths > 0 else None
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.out_norm = nn.LayerNorm(width)

    def forward(self, C: Tensor, n: Tensor, delta: Tensor, age: Tensor, valid: Tensor,
                d: Tensor | None = None) -> tuple[list[Tensor], Tensor]:
        """C [B, D] centroids, n [B, k, D] facet normals, delta [B, k] the centroid's signed distances to them,
        age [B, k] (long, >= 1 where valid) depths since each was made, valid [B, k]; d [B] (long) depths."""
        e = valid.float()[..., None]
        feats = torch.cat([n.float() * e, delta.abs().clamp_min(EPS).log()[..., None] * e,
                           (delta > 0).float()[..., None] * e, e], -1)
        facets = self.facet_in(feats) + self.age(age_bucket(age)) * e
        c = self.cent_in(C.float())
        if self.depth is not None:
            assert d is not None, "a HalfEncoder serving every depth reads each node's depth"
            c = c + self.depth(d)
        m = torch.cat([c[:, None], facets], 1)
        mems = []
        for blk in self.blocks:
            m, x = blk(m)
            mems.append(x)
        return mems, self.out_norm(m[:, 0])


def _q8(x: Tensor) -> tuple[Tensor, Tensor]:
    """x [..., D] in 8 bits: rows [..., D] (int8) and a scale per row [...]."""
    s = x.abs().amax(-1).clamp_min(1e-12) / 127
    return (x / s[..., None]).round_().to(torch.int8), s


@dataclass
class HalfState:
    """A Group's nodes' centroids [Nn, D], means [Nn, D] (float32, relative to the tree's mean) and k facet planes
    each: normals [Nn, k, D] (int8, a scale per plane [Nn, k]), offsets [Nn, k], the depth each was made at [Nn, k]
    (int16) and which exist [Nn, k]."""
    cent: Tensor
    mu: Tensor
    n8: Tensor
    ns: Tensor
    b: Tensor
    origin: Tensor
    valid: Tensor

    @staticmethod
    def root(D: int, k: int, device) -> "HalfState":
        """One node, the root: its centroid and mean the tree's mean, no facets."""
        z = torch.zeros(1, k, device=device)
        return HalfState(torch.zeros(1, D, device=device), torch.zeros(1, D, device=device),
                         torch.zeros(1, k, D, dtype=torch.int8, device=device), z.clone(), z.clone(),
                         torch.zeros(1, k, dtype=torch.int16, device=device),
                         torch.zeros(1, k, dtype=torch.bool, device=device))

    @property
    def k(self) -> int:
        return self.n8.shape[1]

    def take(self, nodes: Tensor, depth: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """For a step network at depth depth: nodes' centroids [B, D], facet normals [B, k, D], signed distances
        [B, k], ages [B, k], validity [B, k] and the shift from centroid to mean [B, D] (mean - centroid: a split's
        centroids q, offsets from the mean, are q + shift from the centroid)."""
        C = self.cent[nodes]
        n = self.n8[nodes].float() * self.ns[nodes][..., None]
        delta = self.b[nodes] - torch.einsum("bkd,bd->bk", n, C)
        age = depth - self.origin[nodes].long()
        return C, n, delta, age, self.valid[nodes], self.mu[nodes] - C

    @torch.no_grad()
    def children(self, parent: Tensor, token: Tensor, q: Tensor, delta: Tensor, depth: int,
                 chunk: int = 4096) -> "HalfState":
        """The children (parent [M], token [M]) made by splitting at depth depth with centroids q (each node's [Nn,
        V, D], or a view expanding one), their predicted means delta [M, D] (offsets from the parent's mean): each
        child's centroid, mean and k nearest of its parent's facets and its own sibling facets."""
        M, D, k = len(parent), self.cent.shape[1], self.k
        dev = self.cent.device
        out = HalfState(torch.empty(M, D, device=dev), torch.empty(M, D, device=dev),
                        torch.empty(M, k, D, dtype=torch.int8, device=dev), torch.empty(M, k, device=dev),
                        torch.empty(M, k, device=dev), torch.empty(M, k, dtype=torch.int16, device=dev),
                        torch.empty(M, k, dtype=torch.bool, device=dev))
        for s in range(0, M, chunk):
            j = slice(s, s + chunk)
            pa, tok = parent[j], token[j]
            mu = self.mu[pa]
            qp = q[pa].float()
            C = mu + qp[torch.arange(len(pa), device=dev), tok]
            n_new, b_new, v_new = bisectors(qp, tok, mu)
            n_old = self.n8[pa].float() * self.ns[pa][..., None]
            n_all = torch.cat([n_old, n_new], 1)
            b_all = torch.cat([self.b[pa], b_new], 1)
            v_all = torch.cat([self.valid[pa], v_new], 1)
            o_all = torch.cat([self.origin[pa], torch.full_like(b_new, depth, dtype=torch.int16)], 1)
            idx, _, valid = keep_nearest(n_all, b_all, v_all, C, k)
            n8, ns = _q8(n_all.gather(1, idx[..., None].expand(-1, -1, D)))
            out.cent[j], out.mu[j] = C, mu + delta[j].float()
            out.n8[j], out.ns[j], out.b[j] = n8, ns, b_all.gather(1, idx)
            out.origin[j], out.valid[j] = o_all.gather(1, idx), valid
        return out

    def select(self, rows: Tensor) -> "HalfState":
        return HalfState(self.cent[rows], self.mu[rows], self.n8[rows], self.ns[rows], self.b[rows],
                         self.origin[rows], self.valid[rows])

    def cat(self, other: "HalfState") -> "HalfState":
        return HalfState(*(torch.cat([a, b]) for a, b in zip(
            (self.cent, self.mu, self.n8, self.ns, self.b, self.origin, self.valid),
            (other.cent, other.mu, other.n8, other.ns, other.b, other.origin, other.valid))))

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.cent, self.mu, self.n8, self.ns, self.b, self.origin,
                                                          self.valid))


__all__ = ["AGES", "CentroidConv", "HalfEncoder", "HalfEncoderV1", "HalfState", "KINDS", "LatentConv", "age_bucket", "bisectors", "keep_nearest"]
