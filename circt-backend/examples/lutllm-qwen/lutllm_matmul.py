import torch


class LutllmMatmul(torch.nn.Module):
    """x (M, G*V) @ W (G*V, N), done LUT-LLM style.

    codebooks         (G, CA, V)      float   activation centroids, one codebook per group
    weight_assignment (N, G)          long    which weight centroid output n uses in group g
    tables            (G, NB, CA, CW) uint8   product table; NB = ceil(N / output_group)
    """

    def __init__(self, codebooks, weight_assignment, tables, output_group):
        super().__init__()
        n = weight_assignment.shape[0]
        self.register_buffer("codebooks", codebooks)
        self.register_buffer("weight_assignment", weight_assignment)
        self.register_buffer("tables", tables)
        self.register_buffer("block", torch.arange(n) // output_group)

    def forward(self, x):
        m = x.shape[0]
        g, ca, v = self.codebooks.shape
        n = self.weight_assignment.shape[0]
        # 1. centroid search: nearest codebook entry per group (Chebyshev distance)
        dist = (x.reshape(m, g, 1, v) - self.codebooks).abs().amax(dim=-1)  # (m, g, ca)
        idx = dist.argmin(dim=-1)  # (m, g)
        # 2. table lookup and accumulate
        rows = self.tables.to(torch.int64)[
            torch.arange(g).view(1, 1, g),
            self.block.view(1, n, 1),
            idx.view(m, 1, g),
            self.weight_assignment.view(1, n, g),
        ]  # (m, n, g)
        return rows.sum(dim=-1)  # (m, n)
