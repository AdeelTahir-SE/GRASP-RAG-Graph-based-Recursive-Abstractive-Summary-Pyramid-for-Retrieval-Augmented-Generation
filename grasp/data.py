"""Data: arXiv loading, summary examples, boundary examples, batching.

Boundary labels
---------------
Neither common arXiv release on the Hub exposes which paragraph belongs to which
section (ccdv/arxiv-summarization has no section field; armanc/scientific_papers
only lists section names and is script-based). Two label sources are supported:

* ``synthetic`` (default): Choi-style documents built from arXiv paragraphs. Each
  example stitches 2-6 runs of 2-8 consecutive paragraphs. With probability
  ``synthetic_same_doc_prob`` the runs come from distant parts of the *same*
  paper (a section-like jump, the hard case); otherwise from different papers.
  A break is labelled between runs.
* ``markdown``: your own JSONL file, one {"text": ...} per line, with Markdown
  headings (lines starting with '#'). A break is labelled at each heading.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from itertools import islice
from typing import Iterator, Sequence

import torch

from .config import GraspConfig
from .segment import segment

# ---------------------------------------------------------------------------
# Loading


def clean_arxiv(text: str) -> str:
    """Tidy the pre-tokenized arXiv text (keeps paragraph newlines)."""
    text = re.sub(r"@xmath\d+", "[math]", text)
    text = re.sub(r"@xcite", "[cite]", text)
    text = re.sub(r" +([,.;:!?)\]])", r"\1", text)
    text = re.sub(r"([(\[]) +", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_arxiv(cfg: GraspConfig, split: str, n: int) -> list[dict]:
    """First n documents of a split, streamed (no full download)."""
    from datasets import load_dataset

    ds = load_dataset(cfg.data.dataset, cfg.data.dataset_config, split=split, streaming=True)
    docs = []
    for row in islice(ds, n):
        article = clean_arxiv(row["article"])
        abstract = clean_arxiv(row["abstract"]).replace("\n", " ")
        if article and abstract:
            docs.append({"id": row.get("id", str(len(docs))), "article": article, "abstract": abstract})
    return docs


def doc_paragraphs(doc: dict, cfg: GraspConfig) -> list[str]:
    return segment(doc["article"], cfg.segment.max_tokens, cfg.segment.min_words)


# ---------------------------------------------------------------------------
# Examples


@dataclass
class SummaryExample:
    paragraphs: list[str]   # leading paragraphs that fit the decoder input
    target: str             # abstract


@dataclass
class BoundaryExample:
    paragraphs: list[str]
    breaks: list[int]       # len(paragraphs) - 1, 1 = break between i and i+1


def make_summary_examples(docs: Sequence[dict], cfg: GraspConfig, tokenizer) -> list[SummaryExample]:
    budget = cfg.decoder.max_input_tokens - cfg.decoder.prefix_len - 2
    out = []
    for doc in docs:
        paras = doc_paragraphs(doc, cfg)[: cfg.data.max_paragraphs]
        if not paras:
            continue
        counts = [len(x) for x in tokenizer(paras, add_special_tokens=False)["input_ids"]]
        keep, total = [], 0
        for p, c in zip(paras, counts):
            if keep and total + c > budget:
                break
            keep.append(p)
            total += c
        out.append(SummaryExample(keep, doc["abstract"]))
    return out


def _runs_same_doc(paras: list[str], k: int, rng: random.Random, min_run: int, max_run: int):
    L = len(paras)
    bounds = [i * L // k for i in range(k + 1)]
    runs = []
    for i in range(k):
        lo, hi = bounds[i], bounds[i + 1]
        chunk = hi - lo
        if chunk - 1 < min_run:
            return None
        r = rng.randint(min_run, min(max_run, chunk - 1))
        start = rng.randint(lo, hi - 1 - r)     # leaves >= 1 paragraph gap before the next run
        runs.append(paras[start : start + r])
    return runs


def make_synthetic_boundary_examples(doc_paras: Sequence[list[str]], cfg: GraspConfig, n: int, seed: int = 0) -> list[BoundaryExample]:
    d = cfg.data
    rng = random.Random(seed)
    pool = [p for p in doc_paras if len(p) >= d.min_run]
    if not pool:
        raise ValueError("no documents with enough paragraphs for boundary examples")
    out = []
    while len(out) < n:
        k = rng.randint(d.min_segments, d.max_segments)
        runs = None
        if rng.random() < d.synthetic_same_doc_prob:
            runs = _runs_same_doc(rng.choice(pool), k, rng, d.min_run, d.max_run)
        if runs is None:
            runs = []
            for paras in rng.sample(pool, min(k, len(pool))):
                r = rng.randint(d.min_run, min(d.max_run, len(paras)))
                start = rng.randint(0, len(paras) - r)
                runs.append(paras[start : start + r])
        paragraphs, breaks = [], []
        for i, run in enumerate(runs):
            if i:
                breaks.append(1)
            breaks.extend([0] * (len(run) - 1))
            paragraphs.extend(run)
        cap = d.max_paragraphs
        out.append(BoundaryExample(paragraphs[:cap], breaks[: max(cap - 1, 0)]))
    return out


def markdown_boundary_example(text: str, cfg: GraspConfig) -> BoundaryExample | None:
    paragraphs: list[str] = []
    breaks: list[int] = []
    pending_break = False
    for block in re.split(r"(?m)^(?=#)", text):
        lines = block.strip().split("\n")
        if not lines or not lines[0].strip():
            continue
        if lines[0].lstrip().startswith("#"):
            pending_break = bool(paragraphs)
            body = "\n".join(lines[1:])
        else:
            body = block
        for p in segment(body, cfg.segment.max_tokens, cfg.segment.min_words):
            if paragraphs:
                breaks.append(1 if pending_break else 0)
            pending_break = False
            paragraphs.append(p)
    if len(paragraphs) < 2:
        return None
    cap = cfg.data.max_paragraphs
    return BoundaryExample(paragraphs[:cap], breaks[: cap - 1])


def load_markdown_boundary_examples(path: str, cfg: GraspConfig) -> list[BoundaryExample]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ex = markdown_boundary_example(json.loads(line)["text"], cfg)
                if ex:
                    out.append(ex)
    return out


def boundary_pos_weight(examples: Sequence[BoundaryExample]) -> float:
    pos = sum(sum(e.breaks) for e in examples)
    total = sum(len(e.breaks) for e in examples)
    return max((total - pos) / max(pos, 1), 1.0)


# ---------------------------------------------------------------------------
# Batching


def infinite_batches(items: Sequence, batch_size: int, seed: int = 0) -> Iterator[list]:
    rng = random.Random(seed)
    idx = list(range(len(items)))
    while True:
        rng.shuffle(idx)
        for i in range(0, len(idx), batch_size):
            chunk = idx[i : i + batch_size]
            if len(chunk) < batch_size and len(idx) >= batch_size:
                continue  # drop the ragged last batch
            yield [items[j] for j in chunk]


def encode_node_batch(paragraph_lists: Sequence[list[str]], encoder, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode every paragraph once, then pad into [B, N, D] and a bool mask."""
    flat = [p for ps in paragraph_lists for p in ps]
    vecs = encoder.encode(flat).to(device)
    B, N = len(paragraph_lists), max(len(ps) for ps in paragraph_lists)
    x = vecs.new_zeros(B, N, vecs.shape[-1])
    mask = torch.zeros(B, N, dtype=torch.bool, device=device)
    pos = 0
    for i, ps in enumerate(paragraph_lists):
        x[i, : len(ps)] = vecs[pos : pos + len(ps)]
        mask[i, : len(ps)] = True
        pos += len(ps)
    return x, mask


def collate_summary(batch: Sequence[SummaryExample], tokenizer, cfg: GraspConfig, encoder, device) -> dict:
    d = cfg.decoder
    src = [" ".join(e.paragraphs) for e in batch]
    enc = tokenizer(src, max_length=d.max_input_tokens - d.prefix_len, truncation=True, padding=True, return_tensors="pt")
    labels = tokenizer(text_target=[e.target for e in batch], max_length=d.max_target_tokens, truncation=True, padding=True, return_tensors="pt")["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    out = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device), "labels": labels.to(device)}
    if encoder is not None:
        out["x"], out["node_mask"] = encode_node_batch([e.paragraphs for e in batch], encoder, device)
    return out


def collate_boundary(batch: Sequence[BoundaryExample], encoder, device) -> dict:
    x, mask = encode_node_batch([e.paragraphs for e in batch], encoder, device)
    labels = torch.zeros(len(batch), max(x.shape[1] - 1, 1), device=device)
    for i, e in enumerate(batch):
        if e.breaks:
            labels[i, : len(e.breaks)] = torch.tensor(e.breaks, dtype=torch.float32, device=device)
    return {"x": x, "node_mask": mask, "labels": labels[:, : max(x.shape[1] - 1, 0)]}
