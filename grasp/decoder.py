"""Stage 6: summary decoder. BART conditioned on the children's GNN vectors.

children's GNN vectors --attention pool--> 384-d --MLP--> 8 x 768 prefix embeddings,
which are placed in front of the group's token embeddings in BART's encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, vecs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """vecs: [B, C, D]; mask: [B, C] bool -> [B, D]."""
        s = self.score(vecs).squeeze(-1).float().masked_fill(~mask, float("-inf"))
        w = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0).to(vecs.dtype)
        return (w.unsqueeze(-1) * vecs).sum(1)


class PrefixProjector(nn.Module):
    def __init__(self, in_dim: int, d_model: int, prefix_len: int = 8, hidden: int | None = None):
        super().__init__()
        hidden = hidden or d_model
        self.prefix_len, self.d_model = prefix_len, d_model
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, prefix_len * d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(v).view(v.size(0), self.prefix_len, self.d_model))


class PrefixBart(nn.Module):
    def __init__(self, bart: nn.Module, gnn_dim: int = 384, prefix_len: int = 8):
        super().__init__()
        self.bart = bart
        d_model = bart.config.d_model
        self.prefix_len = prefix_len
        self.pool = AttentionPool(gnn_dim)
        self.projector = PrefixProjector(gnn_dim, d_model, prefix_len)

    # -- helpers ---------------------------------------------------------
    def _token_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        enc = self.bart.get_encoder()
        emb = enc.embed_tokens(input_ids)
        # Newer transformers scale inside the embedding module; older ones scale in forward().
        if not hasattr(enc.embed_tokens, "embed_scale"):
            emb = emb * getattr(enc, "embed_scale", 1.0)
        return emb

    def encoder_inputs(self, input_ids, attention_mask, child_vecs=None, child_mask=None):
        emb = self._token_embeddings(input_ids)
        if child_vecs is None:
            return emb, attention_mask
        if child_mask is None:
            child_mask = torch.ones(child_vecs.shape[:2], dtype=torch.bool, device=child_vecs.device)
        prefix = self.projector(self.pool(child_vecs, child_mask.bool())).to(emb.dtype)
        mask = torch.cat([attention_mask.new_ones(attention_mask.size(0), self.prefix_len), attention_mask], dim=1)
        return torch.cat([prefix, emb], dim=1), mask

    # -- training --------------------------------------------------------
    def forward(self, input_ids, attention_mask, labels=None, child_vecs=None, child_mask=None):
        emb, mask = self.encoder_inputs(input_ids, attention_mask, child_vecs, child_mask)
        return self.bart(inputs_embeds=emb, attention_mask=mask, labels=labels)

    # -- inference -------------------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids, attention_mask, child_vecs=None, child_mask=None, **gen_kwargs):
        emb, mask = self.encoder_inputs(input_ids, attention_mask, child_vecs, child_mask)
        encoder_outputs = self.bart.get_encoder()(inputs_embeds=emb, attention_mask=mask, return_dict=True)
        return self.bart.generate(encoder_outputs=encoder_outputs, attention_mask=mask, **gen_kwargs)
