"""Stage 5: boundary head and grouping.

The head scores every adjacent pair (i, i+1) with a break probability. Grouping
then picks the most likely segmentation under the README's rules with an exact
dynamic programme:

* 2..max_children nodes per group,
* a single-node group only when unavoidable (heavy penalty), so leftovers merge
  into a neighbour,
* combined text of a multi-node group under ``max_group_tokens``.

Text order is preserved by construction.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryHead(nn.Module):
    def __init__(self, dim: int = 384, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, N, D] -> logits [B, N-1] for a break between i and i+1."""
        a, b = h[:, :-1], h[:, 1:]
        return self.mlp(torch.cat([a, b, a - b, a * b], dim=-1)).squeeze(-1)


def boundary_loss(logits: torch.Tensor, labels: torch.Tensor, node_mask: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    """Masked BCE. labels: [B, N-1] in {0, 1}; node_mask: [B, N] bool."""
    pair_mask = (node_mask[:, 1:] & node_mask[:, :-1]).float()
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=logits.device, dtype=torch.float32)
    loss = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none", pos_weight=pw)
    return (loss * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)


def group_by_boundaries(
    probs: Sequence[float],
    token_counts: Sequence[int],
    min_size: int = 2,
    max_size: int = 6,
    max_tokens: int = 1000,
    singleton_penalty: float = 50.0,
) -> list[list[int]]:
    """Best contiguous segmentation of len(token_counts) nodes.

    probs[t] is P(break between node t and t+1). Score = sum log p at cuts +
    sum log(1-p) at joins, minus a penalty per missing child below ``min_size``.
    """
    n = len(token_counts)
    if n == 0:
        return []
    if n == 1:
        return [[0]]
    if len(probs) != n - 1:
        raise ValueError(f"expected {n - 1} break probabilities, got {len(probs)}")

    eps = 1e-6
    log_cut = [math.log(min(max(p, eps), 1 - eps)) for p in probs]
    log_join = [math.log(1 - min(max(p, eps), 1 - eps)) for p in probs]
    J = [0.0] * n                       # J[i] = sum of log_join[0..i-1]
    for i in range(1, n):
        J[i] = J[i - 1] + log_join[i - 1]
    T = [0] * (n + 1)                   # prefix token sums
    for i, c in enumerate(token_counts):
        T[i + 1] = T[i] + int(c)

    best = [-math.inf] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0
    for end in range(1, n + 1):
        for size in range(1, max_size + 1):
            start = end - size
            if start < 0:
                break
            if best[start] == -math.inf:
                continue
            if size > 1 and T[end] - T[start] > max_tokens:
                continue
            score = best[start] + (J[end - 1] - J[start])
            if start > 0:
                score += log_cut[start - 1]
            if size < min_size:
                score -= singleton_penalty * (min_size - size)
            if score > best[end]:
                best[end], back[end] = score, start

    groups: list[list[int]] = []
    end = n
    while end > 0:
        start = back[end]
        groups.append(list(range(start, end)))
        end = start
    return groups[::-1]


def group_fixed(token_counts: Sequence[int], size: int = 4, **kwargs) -> list[list[int]]:
    """Ablation: fixed-size groups (still respecting the size and token rules)."""
    n = len(token_counts)
    probs = [0.99 if (t + 1) % size == 0 else 0.01 for t in range(max(n - 1, 0))]
    return group_by_boundaries(probs, token_counts, **kwargs)


def force_progress(groups: list[list[int]], n: int) -> list[list[int]]:
    """If grouping did not shrink the level (all singletons), pair nodes up."""
    if n <= 1 or len(groups) < n:
        return groups
    paired = [[i, i + 1] for i in range(0, n - 1, 2)]
    if n % 2:
        paired[-1].append(n - 1)
    return paired


def breaks_from_groups(groups: list[list[int]], n: int) -> list[int]:
    """Groups -> 0/1 break indicator for each of the n-1 adjacent pairs."""
    out = [0] * max(n - 1, 0)
    for g in groups[1:]:
        out[g[0] - 1] = 1
    return out
