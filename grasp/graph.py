"""Stage 3: typed graph over nodes, as a dense boolean adjacency tensor.

adj[b, r, i, j] == True means node i receives a message from node j over relation r.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SELF, PREV, NEXT, SIM = 0, 1, 2, 3
NUM_RELATIONS = 4
RELATION_NAMES = ["self", "prev", "next", "sim"]


def build_adjacency(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    k: int = 5,
    use_sim: bool = True,
) -> torch.Tensor:
    """x: [B, N, D] (or [N, D]); mask: [B, N] bool. Returns [B, R, N, N] bool."""
    squeeze = x.dim() == 2
    if squeeze:
        x = x.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask is not None else None
    B, N, _ = x.shape
    device = x.device
    if mask is None:
        mask = torch.ones(B, N, dtype=torch.bool, device=device)
    mask = mask.bool()

    adj = torch.zeros(B, NUM_RELATIONS, N, N, dtype=torch.bool, device=device)
    idx = torch.arange(N, device=device)
    # Self loops everywhere (padded nodes too) so every softmax row has a valid entry.
    adj[:, SELF, idx, idx] = True

    pair = mask[:, :, None] & mask[:, None, :]
    if N > 1:
        adj[:, PREV, idx[1:], idx[:-1]] = True   # i <- i-1
        adj[:, NEXT, idx[:-1], idx[1:]] = True   # i <- i+1
        adj[:, PREV] &= pair
        adj[:, NEXT] &= pair

    if use_sim and k > 0 and N > 1:
        xn = F.normalize(x.float(), dim=-1)
        sim = xn @ xn.transpose(1, 2)
        sim = sim.masked_fill(~pair, float("-inf"))
        sim.diagonal(dim1=1, dim2=2).fill_(float("-inf"))
        kk = min(k, N - 1)
        top = sim.topk(kk, dim=-1)
        valid = torch.isfinite(top.values)
        sim_adj = torch.zeros(B, N, N, dtype=torch.bool, device=device)
        sim_adj.scatter_(2, top.indices, valid)
        adj[:, SIM] = sim_adj & pair

    return adj[0] if squeeze else adj
