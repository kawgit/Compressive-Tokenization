"""A train_inner_vway.py run's tree, replayed on any images: each image coded through the run's saved networks
(models/dDDD_sSS.pt, the kept steps of every depth as records.json gives them) exactly as the run codes test, so
the codes and remainders are the run's own (up to the arithmetic of other batch shapes and, on another GPU, another
precision). What the outer decoder's fine-tuning (finetune_outer_decoder.py) and a V-way prior read.
"""

import json
import os

import torch
from torch import Tensor

from dvae.components import Group, root_group
from dvae.vway import cells_of, is_half, make_step_net, split_rows, vanswers, vdescend, with_half


class VTree:
    def __init__(self, run: str, device: torch.device, depths: int | None = None, fp16: bool = False,
                 node_batch: int = 2048, gpu_tables: float = 0.75):
        """run's first depths depths (default: every depth its records.json has; the run may still be going, and
        a depth's networks are saved before its record). The networks are held in host memory in float16 (the
        run's own computed in bfloat16 or float32: float16 keeps either's weights to its precision or better) and
        computed under float16 autocast with fp16 (V100s), else as the run did."""
        with open(os.path.join(run, "records.json")) as f:
            rec = json.load(f)
        self.run, self.args, self.device, self.node_batch = run, rec["args"], device, node_batch
        self.K = min(depths or len(rec["depths"]), len(rec["depths"]))
        self.steps = [r["steps"] for r in rec["depths"][:self.K]]
        self.records = rec
        self.mean = torch.tensor(rec["mean"], device=device)
        self.window, self.bits = self.args["history_window"], self.args["table_bits"]
        self.cdtype = getattr(torch, self.args.get("centroid_dtype", "float32"))
        total = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
        self.budget = gpu_tables * total
        self.starts: list[Tensor] = []
        self.nets: list[list[dict]] = []
        config = None
        for d in range(self.K):
            row = []
            for t in range(self.steps[d]):
                saved = torch.load(os.path.join(run, "models", f"d{d:03d}_s{t:02d}.pt"), map_location="cpu",
                                   weights_only=False)
                if t == 0:
                    self.starts.append(saved["start"].to(device))
                config = saved["config"]
                row.append({k: v.half() if v.is_floating_point() else v for k, v in saved["state_dict"].items()})
            self.nets.append(row)
        assert config is not None, f"{run} has no networks"
        self.net = make_step_net(config).to(device)
        self.facets = config["facets"] if is_half(config) else 0  # (> 0: a halfspace tree's groups keep facets)
        self.net.fp16 = fp16
        self.net.bf16 = not fp16 and self.args.get("bf16", False)
        self.net.eval()

    @torch.no_grad()
    def code(self, X: Tensor, depths: int | None = None, snapshots=(),
             visit=None) -> tuple[Group, dict[int, Tensor]]:
        """Images X [n, D] (on the device) coded through the first depths depths: their group there (its R the
        remainders), and at each depth in snapshots (the number of depths coded so far) the reconstructions X - R
        then, in float16 on the host. visit(d, cands [n, V, D], tokens [n], shares [n, V], parts [n, V, D]), if given,
        sees each depth's candidates (the cells' predicted means at each image's node), cells, the tree's shares and
        the centroids that made the cells (the last Lloyd step's queries: each image's token is its nearest)."""
        K = self.K if depths is None else min(depths, self.K)
        g = root_group("replay", X, self.mean, self.window)
        if self.facets:
            with_half(g, self.facets)
        shots = {}
        if 0 in snapshots:
            shots[0] = (X - g.R).half().cpu()
        for d in range(K):
            q = self.starts[d].to(self.cdtype).expand(g.nodes, -1, -1)
            c, p = q, None
            for t, state in enumerate(self.nets[d]):
                self.net.load_state_dict(state)
                c, p = vanswers(self.net, g, q, self.node_batch)
                if t + 1 < len(self.nets[d]):
                    q = c
            assert p is not None
            cells = cells_of(g, q)
            if visit is not None:
                visit(d, c[g.node], cells, p[g.node], q[g.node])
            vdescend(g, cells, split_rows(g, cells, c, p, q=q), self.budget, self.bits)
            if d + 1 in snapshots:
                shots[d + 1] = (X - g.R).half().cpu()
        return g, shots

    @torch.no_grad()
    def sample(self, n: int, choose, depths: int | None = None) -> tuple[Tensor, Tensor]:
        """n codes chosen a token at a time, and their reconstructions: at each depth d, choose(d, cands [n, V, D]
        (the candidates: the cells' predicted means at each code's node), shares [n, V] (the tree's there), parts
        [n, V, D] (the centroids that make the cells, as code's visit sees them)) gives
        each code's token [n] (long) and the code moves to that cell, by its predicted mean (the networks read only
        the codes' past means, never an image). Returns the tokens [n, K] and the reconstructions [n, D] (the tree's
        mean plus the cells' means), on the device."""
        K = self.K if depths is None else min(depths, self.K)
        g = root_group("sample", self.mean.new_zeros(n, len(self.mean)), self.mean, self.window)
        if self.facets:
            with_half(g, self.facets)
        tokens = torch.zeros(n, K, dtype=torch.long, device=self.device)
        for d in range(K):
            q = self.starts[d].to(self.cdtype).expand(g.nodes, -1, -1)
            c, p = q, None
            for t, state in enumerate(self.nets[d]):
                self.net.load_state_dict(state)
                c, p = vanswers(self.net, g, q, self.node_batch)
                if t + 1 < len(self.nets[d]):
                    q = c
            assert p is not None
            cells = choose(d, c[g.node], p[g.node], q[g.node]).long()
            tokens[:, d] = cells
            vdescend(g, cells, split_rows(g, cells, c, p, q=q), self.budget, self.bits)
        return tokens, -g.R  # (R started at -mean and lost each cell's mean)

    def root(self, X: Tensor) -> Group:
        """A group at the root for images X [n, D] (their remainders R = X - mean), or for codes to be sampled
        (X zeros: R = -mean, and -R the reconstruction as they descend), to move a depth at a time (answers,
        descend)."""
        g = root_group("step", X, self.mean, self.window)
        if self.facets:
            with_half(g, self.facets)
        return g

    @torch.no_grad()
    def answers(self, g: Group, d: int) -> tuple[Tensor, Tensor, Tensor]:
        """Depth d's split of g's nodes (g at depth d): the cells' predicted means c [Nn, V, D], the tree's shares p
        [Nn, V] and the centroids q [Nn, V, D] that make the cells (each image's token is its nearest)."""
        q = self.starts[d].to(self.cdtype).expand(g.nodes, -1, -1)
        c, p = q, None
        for t, state in enumerate(self.nets[d]):
            self.net.load_state_dict(state)
            c, p = vanswers(self.net, g, q, self.node_batch)
            if t + 1 < len(self.nets[d]):
                q = c
        assert p is not None
        return c, p, q

    @torch.no_grad()
    def descend(self, g: Group, cells: Tensor, c: Tensor, p: Tensor, q: Tensor):
        """g's images move to their cells [n] (long) of answers' split (c, p, q): g goes to the next depth."""
        vdescend(g, cells, split_rows(g, cells, c, p, q=q), self.budget, self.bits)


__all__ = ["VTree"]
