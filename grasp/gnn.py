"""Stage 4: relational graph attention network (plain PyTorch, dense adjacency).

Each relation (self / prev / next / sim) has its own projection and attention
vectors. A node attends jointly over all of its (relation, neighbour) pairs, so
the softmax decides how much to trust order edges versus similarity edges.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import NUM_RELATIONS


class RelationalGATLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 8, num_relations: int = NUM_RELATIONS, dropout: float = 0.1, negative_slope: float = 0.2):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.dim, self.heads, self.num_relations = dim, heads, num_relations
        self.head_dim = dim // heads
        self.proj = nn.Linear(dim, num_relations * dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(num_relations, heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(num_relations, heads, self.head_dim))
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.normal_(self.att_src, std=self.head_dim ** -0.5)
        nn.init.normal_(self.att_dst, std=self.head_dim ** -0.5)

    def forward(self, h: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor, return_attention: bool = False):
        """h: [B, N, D]; adj: [B, R, N, N] bool; mask: [B, N] bool."""
        B, N, D = h.shape
        R, H, Dh = self.num_relations, self.heads, self.head_dim
        z = self.proj(h).view(B, N, R, H, Dh)

        s_src = torch.einsum("bnrhd,rhd->brhn", z, self.att_src)
        s_dst = torch.einsum("bnrhd,rhd->brhn", z, self.att_dst)
        e = F.leaky_relu(s_dst.unsqueeze(-1) + s_src.unsqueeze(-2), self.negative_slope)  # [B,R,H,Ni,Nj]
        e = e.float().masked_fill(~adj.unsqueeze(2), float("-inf"))
        e = e.permute(0, 2, 3, 1, 4).reshape(B, H, N, R * N)       # softmax over (relation, neighbour)
        alpha = torch.softmax(e, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0).to(z.dtype)
        alpha_d = self.attn_drop(alpha)

        zj = z.permute(0, 3, 2, 1, 4).reshape(B, H, R * N, Dh)      # same (relation, neighbour) order
        msg = (alpha_d @ zj).transpose(1, 2).reshape(B, N, D)
        out = self.norm(h + self.drop(self.out(F.elu(msg))))
        out = out * mask.unsqueeze(-1).to(out.dtype)
        if return_attention:
            return out, alpha.view(B, H, N, R, N)
        return out


class GraphEncoder(nn.Module):
    """Stack of relational GAT layers: 384-d sentence vectors -> 384-d context vectors."""

    def __init__(self, in_dim: int = 384, dim: int = 384, layers: int = 3, heads: int = 8, dropout: float = 0.1, num_relations: int = NUM_RELATIONS):
        super().__init__()
        self.inp = nn.Identity() if in_dim == dim else nn.Linear(in_dim, dim)
        self.layers = nn.ModuleList(RelationalGATLayer(dim, heads, num_relations, dropout) for _ in range(layers))
        self.dim = dim

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, adj, mask)
        return h
