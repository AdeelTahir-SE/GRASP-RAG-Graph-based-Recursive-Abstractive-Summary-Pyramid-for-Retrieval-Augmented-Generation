"""GraspModel: GNN + boundary head + prefix-conditioned decoder, with save/load."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .boundary import BoundaryHead
from .config import GraspConfig, load_config, save_config
from .decoder import PrefixBart
from .gnn import GraphEncoder
from .graph import build_adjacency

HEADS_FILE = "heads.pt"
CONFIG_FILE = "config.yaml"
BART_DIR = "bart"


class GraspModel(nn.Module):
    def __init__(self, cfg: GraspConfig, seq2seq: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg
        g = cfg.gnn
        self.gnn = GraphEncoder(g.in_dim, g.dim, g.layers, g.heads, g.dropout)
        self.boundary = BoundaryHead(g.dim, cfg.boundary.hidden, g.dropout)
        if seq2seq is None:
            from transformers import AutoModelForSeq2SeqLM

            seq2seq = AutoModelForSeq2SeqLM.from_pretrained(cfg.decoder.model_name)
        self.decoder = PrefixBart(seq2seq, g.dim, cfg.decoder.prefix_len)

    # -- forward pieces --------------------------------------------------
    def contextualize(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, N, in_dim] sentence vectors -> [B, N, dim] context vectors."""
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        adj = build_adjacency(x, mask, k=self.cfg.graph.k_neighbors, use_sim=self.cfg.graph.use_sim_edges)
        return self.gnn(x, adj, mask)

    def boundary_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.boundary(h)

    # -- parameter groups -------------------------------------------------
    def bart_parameters(self):
        return self.decoder.bart.parameters()

    def head_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("decoder.bart."):
                yield p

    def prefix_parameters(self):
        yield from self.decoder.pool.parameters()
        yield from self.decoder.projector.parameters()

    # -- persistence ------------------------------------------------------
    def save(self, path: str | Path, tokenizer=None) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.decoder.bart.save_pretrained(path / BART_DIR)
        if tokenizer is not None:
            tokenizer.save_pretrained(path / BART_DIR)
        heads = {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("decoder.bart.")}
        torch.save(heads, path / HEADS_FILE)
        save_config(self.cfg, path / CONFIG_FILE)

    @classmethod
    def load(cls, path: str | Path, overrides: list[str] | dict | None = None, map_location="cpu") -> "GraspModel":
        from transformers import AutoModelForSeq2SeqLM

        path = Path(path)
        cfg = load_config(path / CONFIG_FILE, overrides)
        seq2seq = AutoModelForSeq2SeqLM.from_pretrained(path / BART_DIR)
        model = cls(cfg, seq2seq)
        heads = torch.load(path / HEADS_FILE, map_location=map_location)
        missing, unexpected = model.load_state_dict(heads, strict=False)
        missing = [k for k in missing if not k.startswith("decoder.bart.")]
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch. Missing: {missing}. Unexpected: {unexpected}")
        return model


def load_tokenizer(cfg: GraspConfig, checkpoint: str | Path | None = None):
    from transformers import AutoTokenizer

    if checkpoint and (Path(checkpoint) / BART_DIR / "tokenizer_config.json").exists():
        return AutoTokenizer.from_pretrained(Path(checkpoint) / BART_DIR)
    return AutoTokenizer.from_pretrained(cfg.decoder.model_name)
