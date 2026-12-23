"""Stage 2: one vector per node, from a frozen sentence encoder."""

from __future__ import annotations

from typing import Protocol, Sequence

import torch


class NodeEncoder(Protocol):
    dim: int

    def encode(self, texts: Sequence[str]) -> torch.Tensor:  # [N, dim], float32
        ...


class SentenceEncoder:
    """Wraps sentence-transformers (all-MiniLM-L6-v2 by default, 384-d). Frozen."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | torch.device | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=str(device) if device else None)
        self.model.eval()
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        if len(texts) == 0:
            return torch.zeros(0, self.dim)
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.float()


class HashEncoder:
    """Deterministic random vectors per text. For tests and offline smoke runs only."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        import hashlib

        out = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:4], "little")
            g = torch.Generator().manual_seed(seed)
            v = torch.randn(self.dim, generator=g)
            out.append(v / v.norm())
        return torch.stack(out) if out else torch.zeros(0, self.dim)
