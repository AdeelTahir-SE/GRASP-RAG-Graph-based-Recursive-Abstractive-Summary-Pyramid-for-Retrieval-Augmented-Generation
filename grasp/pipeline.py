"""Inference loop: text -> hierarchical summary graph (stage 7).

    nodes = segment(text)
    while len(nodes) > 1:
        x = encode(nodes); h = gnn(x, build_edges(x))
        groups = split(nodes, boundary_head(h))
        parents = [decode(g.text, prefix(pool(h[g]))) for g in groups]
        link(parents, groups); nodes = parents
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import torch

from .boundary import force_progress, group_by_boundaries, group_fixed
from .segment import segment

log = logging.getLogger(__name__)


@dataclass
class TreeNode:
    id: int
    level: int
    text: str
    children: list[int] = field(default_factory=list)
    parent: int | None = None


@dataclass
class HierarchicalGraph:
    nodes: list[TreeNode]
    root: int

    def to_dict(self) -> dict:
        return {"root": self.root, "nodes": [asdict(n) for n in self.nodes]}

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> "HierarchicalGraph":
        return cls([TreeNode(**n) for n in data["nodes"]], data["root"])

    def levels(self) -> dict[int, list[TreeNode]]:
        out: dict[int, list[TreeNode]] = {}
        for n in self.nodes:
            out.setdefault(n.level, []).append(n)
        return out

    @property
    def root_text(self) -> str:
        return self.nodes[self.root].text

    def pretty(self, width: int = 100, max_depth: int | None = None) -> str:
        lines: list[str] = []

        def walk(nid: int, depth: int) -> None:
            node = self.nodes[nid]
            text = node.text if len(node.text) <= width else node.text[: width - 3] + "..."
            lines.append(f"{'  ' * depth}[L{node.level} #{node.id}] {text}")
            if max_depth is None or depth < max_depth:
                for c in node.children:
                    walk(c, depth + 1)

        walk(self.root, 0)
        return "\n".join(lines)


class GraspPipeline:
    def __init__(self, model, encoder, tokenizer, device: torch.device | str = "cpu"):
        self.model = model.to(device).eval()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.cfg = model.cfg
        if encoder.dim != self.cfg.gnn.in_dim:
            raise ValueError(f"encoder dim {encoder.dim} != gnn.in_dim {self.cfg.gnn.in_dim}")

    # ------------------------------------------------------------------
    def token_counts(self, texts: Sequence[str]) -> list[int]:
        ids = self.tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [len(x) for x in ids]

    def _group(self, h: torch.Tensor, counts: list[int]) -> list[list[int]]:
        b = self.cfg.boundary
        rules = dict(min_size=b.min_children, max_size=b.max_children, max_tokens=b.max_group_tokens, singleton_penalty=b.singleton_penalty)
        n = len(counts)
        if b.learned:
            probs = torch.sigmoid(self.model.boundary_logits(h.unsqueeze(0))[0].float()).tolist() if n > 1 else []
            groups = group_by_boundaries(probs, counts, **rules)
        else:
            groups = group_fixed(counts, size=b.fixed_size, **rules)
        return force_progress(groups, n)

    @torch.no_grad()
    def summarize_groups(self, texts: Sequence[str], vecs: Sequence[torch.Tensor] | None) -> list[str]:
        d = self.cfg.decoder
        use_prefix = d.use_prefix and vecs is not None
        max_src = d.max_input_tokens - (d.prefix_len if use_prefix else 0)
        outputs: list[str] = []
        for i in range(0, len(texts), d.batch_size):
            batch_texts = list(texts[i : i + d.batch_size])
            enc = self.tokenizer(batch_texts, max_length=max_src, truncation=True, padding=True, return_tensors="pt").to(self.device)
            kwargs = dict(
                num_beams=d.num_beams,
                max_new_tokens=d.max_new_tokens,
                min_new_tokens=d.min_new_tokens,
                no_repeat_ngram_size=d.no_repeat_ngram_size,
                length_penalty=d.length_penalty,
                early_stopping=True,
            )
            if use_prefix:
                cv, cm = pad_vectors(vecs[i : i + d.batch_size], self.device)
                ids = self.model.decoder.generate(enc["input_ids"], enc["attention_mask"], cv, cm, **kwargs)
            else:
                ids = self.model.decoder.generate(enc["input_ids"], enc["attention_mask"], **kwargs)
            outputs.extend(s.strip() for s in self.tokenizer.batch_decode(ids, skip_special_tokens=True))
        return outputs

    # ------------------------------------------------------------------
    @torch.no_grad()
    def build(self, text: str | None = None, segments: Sequence[str] | None = None) -> HierarchicalGraph:
        if segments is None:
            if text is None:
                raise ValueError("pass text or segments")
            segments = segment(text, self.cfg.segment.max_tokens, self.cfg.segment.min_words)
        if not segments:
            raise ValueError("no text to summarise")

        nodes = [TreeNode(id=i, level=0, text=t) for i, t in enumerate(segments)]
        current = [n.id for n in nodes]
        level = 0
        while len(current) > 1:
            texts = [nodes[i].text for i in current]
            x = self.encoder.encode(texts).to(self.device)
            h = self.model.contextualize(x.unsqueeze(0))[0]
            counts = self.token_counts(texts)

            if level + 1 >= self.cfg.max_levels:
                groups = [list(range(len(current)))]          # hard stop: one root over the rest
            else:
                groups = self._group(h, counts)

            group_texts = [" ".join(texts[j] for j in g) for g in groups]
            group_vecs = [h[g] for g in groups]
            summaries = self.summarize_groups(group_texts, group_vecs)

            parents = []
            for g, summ, gtext in zip(groups, summaries, group_texts):
                if not summ:
                    log.warning("empty summary at level %d; falling back to leading text", level + 1)
                    summ = " ".join(gtext.split()[:60])
                pid = len(nodes)
                child_ids = [current[j] for j in g]
                nodes.append(TreeNode(id=pid, level=level + 1, text=summ, children=child_ids))
                for c in child_ids:
                    nodes[c].parent = pid
                parents.append(pid)
            log.info("level %d: %d -> %d nodes", level, len(current), len(parents))
            current = parents
            level += 1

        return HierarchicalGraph(nodes, current[0])


def pad_vectors(vecs: Sequence[torch.Tensor], device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """List of [n_i, D] tensors -> padded [B, max_n, D] plus bool mask [B, max_n]."""
    B = len(vecs)
    n = max(v.shape[0] for v in vecs)
    D = vecs[0].shape[-1]
    out = vecs[0].new_zeros(B, n, D)
    mask = torch.zeros(B, n, dtype=torch.bool, device=vecs[0].device)
    for i, v in enumerate(vecs):
        out[i, : v.shape[0]] = v
        mask[i, : v.shape[0]] = True
    if device is not None:
        out, mask = out.to(device), mask.to(device)
    return out, mask
