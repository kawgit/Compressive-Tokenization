"""A prior and a discriminator over a V-way tree's codes that read nodes as their centroids and nearest facets
(dvae/halfspace.py), for any tree (its own networks may read histories: the facets are made here, from the
partition centroids every depth's split used).

HalfStore holds n codes at every depth: each depth's partition centroids (8 bits, a scale per code and depth), the
token taken, the node's mean (the running sum of the predicted means taken, float16; relative to the tree's mean),
the ids of the k facets each node keeps (the depth each was made at and which sibling it bisects with the cell
taken) and, for codes a prior sampled, its log probabilities of every token. children() builds, for parent nodes,
all V children's descriptions (dvae/halfspace.py's rule: the parent's k facets and the child's own sibling
facets, the k nearest the child's centroid), which is what both networks read.

HalfScorer gives every child one logit [B, V] from its description (HalfEncoder serving every depth, a depth
embedding on the centroid token): as a prior, the softmax over the V siblings is p(token | node); as a
discriminator, the logit of how likely a real image's code reaches that child rather than the prior's. Its head
starts at zero: an untrained prior is uniform, an untrained discriminator trusts everything one half.
"""

import torch
import torch.nn as nn
from torch import Tensor

from dvae.deltatree import EPS
from dvae.halfspace import CentroidConv, HalfEncoder


class Kids(dict):
    """children()'s: for B parents, their V children's centroids C [B, V, D], facet normals n [B, V, k, D], signed
    distances delta [B, V, k], ages [B, V, k], validity [B, V, k], depth d [B] (the children's), the facets'
    ids (j: the depth each was made at, s: its sibling) [B, V, k], the last split's facets (each child's own
    sibling bisectors: normals ln [B, V, V, D], signed distances ld [B, V, V], validity lv [B, V, V]), the
    parent's mean P [B, D] and its own centroid Cp [B, D] (the root's: the tree's mean)."""


class HalfStore:
    def __init__(self, n: int, K: int, V: int, D: int, k: int, device: torch.device, logq: bool = False,
                 images: bool = False):
        """logq: keep a sampler's log probabilities of every token; images: keep each code's image (float16)."""
        self.n, self.K, self.V, self.D, self.k = n, K, V, D, k
        self.part = torch.zeros(n, K, V, D, dtype=torch.int8, device=device)
        self.pscale = torch.zeros(n, K, device=device)
        self.tok = torch.zeros(n, K, dtype=torch.uint8, device=device)
        self.cum = torch.zeros(n, K + 1, D, dtype=torch.float16, device=device)  # [:, j]: the node's mean at j
        self.fj = torch.full((n, K + 1, k), -1, dtype=torch.int16, device=device)
        self.fs = torch.zeros(n, K + 1, k, dtype=torch.uint8, device=device)
        self.logq = torch.zeros(n, K, V, dtype=torch.float16, device=device) if logq else None
        self.x = torch.zeros(n, D, dtype=torch.float16, device=device) if images else None

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.part, self.pscale, self.tok, self.cum, self.fj,
                                                          self.fs, self.logq, self.x) if t is not None)

    def reset(self, rows: Tensor):
        """rows start a new code: the root (its mean the tree's, no facets)."""
        self.cum[rows, 0] = 0
        self.fj[rows, 0] = -1

    def put_parts(self, rows: Tensor, d: int, parts: Tensor):
        parts = parts.float()
        s = parts.abs().amax((1, 2)).clamp_min(1e-12) / 127
        self.part[rows, d] = (parts / s[:, None, None]).round_().to(torch.int8)
        self.pscale[rows, d] = s

    def centroids(self, i: Tensor, d: Tensor) -> Tensor:
        """The partition centroids [B, V, D] that split nodes (i, d), as stored."""
        return self.part[i, d].float() * self.pscale[i, d][:, None, None]

    def planes(self, i: Tensor, d: Tensor):
        """Nodes (i, d)'s kept facets: normals [B, k, D], offsets [B, k], the depth each was made at [B, k] (long),
        validity [B, k] and sibling [B, k] (long)."""
        j = self.fj[i, d].long()
        valid = j >= 0
        j = j.clamp_min(0)
        s = self.fs[i, d].long()
        ii = i[:, None].expand_as(j)
        sc = self.pscale[ii, j][..., None]
        qv = self.part[ii, j, s].float() * sc
        qc = self.part[ii, j, self.tok[ii, j].long()].float() * sc
        diff = qv - qc
        n = diff / diff.norm(dim=-1, keepdim=True).clamp_min(EPS)
        b = (n * (self.cum[ii, j].float() + 0.5 * (qc + qv))).sum(-1)
        return n, b, j, valid, s

    def children(self, i: Tensor, d: Tensor) -> Kids:
        """Every child of parent nodes (i, d) [B] (their partition centroids already stored): see Kids."""
        n_old, b_old, j_old, v_old, s_old = self.planes(i, d)
        q = self.centroids(i, d)
        mu = self.cum[i, d].float()
        B, V, D = q.shape
        k = self.k
        C = mu[:, None] + q
        diff = q[:, None] - q[:, :, None]  # [B, child, sibling, D]
        length = diff.norm(dim=-1)
        n_new = diff / length.clamp_min(EPS)[..., None]
        b_new = (n_new * (mu[:, None, None] + 0.5 * (q[:, None] + q[:, :, None]))).sum(-1)
        eye = torch.eye(V, dtype=torch.bool, device=q.device)
        v_new = (length > EPS) & ~eye
        delta = torch.cat([b_old[:, None] - torch.einsum("bkd,bcd->bck", n_old, C),
                           b_new - torch.einsum("bcvd,bcd->bcv", n_new, C)], -1)
        valid = torch.cat([v_old[:, None].expand(-1, V, -1), v_new], -1)
        idx = delta.abs().masked_fill(~valid, float("inf")).topk(k, -1, largest=False).indices
        n_all = torch.cat([n_old[:, None].expand(-1, V, -1, -1), n_new], 2)
        n = n_all.gather(2, idx[..., None].expand(-1, -1, -1, D))
        dd = d[:, None, None].expand(-1, V, V)
        j = torch.cat([j_old[:, None].expand(-1, V, -1), dd], -1).gather(-1, idx)
        s = torch.cat([s_old[:, None].expand(-1, V, -1),
                       torch.arange(V, device=q.device).expand(B, V, -1)], -1).gather(-1, idx)
        up = (d - 1).clamp_min(0)
        qp = self.centroids(i, up)[torch.arange(B, device=q.device), self.tok[i, up].long()]
        Cp = (self.cum[i, up].float() + qp) * (d > 0).float()[:, None]
        return Kids(C=C, n=n, delta=delta.gather(-1, idx), age=(d + 1)[:, None, None] - j,
                    valid=valid.gather(-1, idx), d=d + 1, j=j, s=s, ln=n_new, ld=delta[..., k:], lv=v_new, P=mu,
                    Cp=Cp)

    def advance(self, rows: Tensor, d: int, tokens: Tensor, cands: Tensor, kids: Kids, running: Tensor,
                logq: Tensor | None = None):
        """rows take tokens [m] at depth d (cands [m, V, D]: the cells' predicted means; kids: children() of
        (rows, d)): the token, the next node's mean and its facets; running [m, D] float32 (the means' sum)."""
        ar = torch.arange(len(rows), device=rows.device)
        tokens = tokens.long()
        self.tok[rows, d] = tokens.to(torch.uint8)
        running.add_(cands[ar, tokens].float())
        self.cum[rows, d + 1] = running.half()
        self.fj[rows, d + 1] = torch.where(kids["valid"][ar, tokens], kids["j"][ar, tokens], -1).to(torch.int16)
        self.fs[rows, d + 1] = kids["s"][ar, tokens].to(torch.uint8)
        if logq is not None and self.logq is not None:
            self.logq[rows, d] = logq.half()

    def writer(self, rows: Tensor, X: Tensor | None = None):
        """A visit for VTree.code that stores rows' codes depth by depth (and their images X [m, D], if kept)."""
        self.reset(rows)
        if self.x is not None and X is not None:
            self.x[rows] = X.half()
        running = torch.zeros(len(rows), self.D, device=self.cum.device)

        def visit(d, cands, tokens, shares, parts):
            self.put_parts(rows, d, parts)
            dd = torch.full((len(rows),), d, dtype=torch.long, device=rows.device)
            self.advance(rows, d, tokens, cands, self.children(rows, dd), running)
        return visit

    def chooser(self, rows: Tensor, logits_of, gen: torch.Generator):
        """A choose for VTree.sample: each depth's token drawn from log_softmax(logits_of(kids)) and stored,
        with those log probabilities."""
        self.reset(rows)
        running = torch.zeros(len(rows), self.D, device=self.cum.device)

        def choose(d, cands, shares, parts):
            self.put_parts(rows, d, parts)
            dd = torch.full((len(rows),), d, dtype=torch.long, device=rows.device)
            kids = self.children(rows, dd)
            logq = logits_of(kids).float().log_softmax(-1)
            token = torch.multinomial(logq.exp(), 1, generator=gen)[:, 0]
            self.advance(rows, d, token, cands, kids, running, logq)
            return token
        return choose


class HalfScorer(nn.Module):
    """One logit per child [B, V] from Kids (see the module's docstring): each child read by HalfEncoder as its
    centroid, its parent's mean, its k kept facets and the last split's facets (its own sibling bisectors); conv
    > 0: images and facet directions read by convolutional nets. points > 0 (an ablation, with conv and shape): a
    convolutional net reads the parent's centroid once and predicts that many points, shared by its V children,
    whose signed distances to each facet the facet tokens also read."""

    def __init__(self, depths, V=8, D=512, k=32, width=128, layers=4, heads=4, dropout=0.0, conv=0, shape=None,
                 points=0):
        super().__init__()
        self.config = dict(kind="half_scorer", depths=depths, V=V, D=D, k=k, width=width, layers=layers,
                           heads=heads, dropout=dropout, conv=conv, shape=None if shape is None else tuple(shape),
                           points=points)
        self.V, self.k, self.points = V, k, points
        assert not points or (conv and shape is not None), "predicted points: --conv and the latents' shape"
        self.pointer = CentroidConv(shape, width, conv, points=points, depths=depths) if points else None
        self.enc = HalfEncoder(D, k, width, layers, heads, dropout, depths=depths, conv=conv, shape=shape,
                               points=points)
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, kids: Kids) -> Tensor:
        C = kids["C"]
        B, V, D = C.shape
        flat = lambda x: x.reshape(B * V, *x.shape[2:])  # noqa: E731
        d = kids["d"][:, None].expand(-1, V).reshape(-1)
        offsets = None
        if self.pointer is not None:
            Cp = kids["Cp"]
            _, pts = self.pointer(Cp, kids["d"] - 1)
            assert pts is not None
            offsets = flat((Cp[:, None, None] + pts[:, None]) - C.float()[:, :, None])  # [B V, points, D]
        P = kids["P"][:, None].expand(-1, V, -1)
        last = (flat(kids["ln"]), flat(kids["ld"]), flat(kids["lv"]))
        _, summary = self.enc(flat(C), flat(kids["n"]), flat(kids["delta"]), flat(kids["age"]),
                              flat(kids["valid"]), d, flat(P), last, offsets)
        return self.head(summary).float().view(B, V)


__all__ = ["HalfScorer", "HalfStore", "Kids"]
