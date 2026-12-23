"""Evaluation: boundary quality, root summaries, factual consistency, ablations."""

from __future__ import annotations

import logging
from statistics import mean
from typing import Sequence

import torch

from .boundary import breaks_from_groups, group_by_boundaries, group_fixed
from .data import BoundaryExample, collate_boundary
from .pipeline import GraspPipeline, HierarchicalGraph

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Segmentation metrics


def boundary_prf(ref: Sequence[int], hyp: Sequence[int]) -> tuple[float, float, float]:
    tp = sum(1 for r, h in zip(ref, hyp) if r and h)
    fp = sum(1 for r, h in zip(ref, hyp) if h and not r)
    fn = sum(1 for r, h in zip(ref, hyp) if r and not h)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _window_k(ref: Sequence[int]) -> int:
    n_nodes = len(ref) + 1
    n_segments = sum(ref) + 1
    return max(2, round(n_nodes / n_segments / 2))


def window_diff(ref: Sequence[int], hyp: Sequence[int], k: int | None = None) -> float:
    """Pevzner & Hearst (2002). ref/hyp: break indicators over the n-1 gaps. Lower is better."""
    n = len(ref) + 1
    k = k or _window_k(ref)
    if n <= k:
        return float(sum(ref) != sum(hyp))
    errs = sum(1 for i in range(n - k) if sum(ref[i : i + k]) != sum(hyp[i : i + k]))
    return errs / (n - k)


def pk(ref: Sequence[int], hyp: Sequence[int], k: int | None = None) -> float:
    """Beeferman et al. (1999). Lower is better."""
    n = len(ref) + 1
    k = k or _window_k(ref)
    if n <= k:
        return float((sum(ref) > 0) != (sum(hyp) > 0))
    errs = sum(1 for i in range(n - k) if (sum(ref[i : i + k]) > 0) != (sum(hyp[i : i + k]) > 0))
    return errs / (n - k)


@torch.no_grad()
def evaluate_boundaries(model, encoder, tokenizer, examples: Sequence[BoundaryExample], device, batch_size: int = 16) -> dict:
    """Two views: the head's raw decisions (p > 0.5) and the DP grouping actually used."""
    cfg = model.cfg
    b = cfg.boundary
    rules = dict(min_size=b.min_children, max_size=b.max_children, max_tokens=b.max_group_tokens, singleton_penalty=b.singleton_penalty)
    model.eval()
    raw, grp = [], []
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        batch = collate_boundary(chunk, encoder, device)
        h = model.contextualize(batch["x"], batch["node_mask"])
        probs = torch.sigmoid(model.boundary_logits(h).float()).cpu()
        for j, ex in enumerate(chunk):
            n = len(ex.paragraphs)
            p = probs[j, : n - 1].tolist()
            counts = [len(t) for t in tokenizer(ex.paragraphs, add_special_tokens=False)["input_ids"]]
            groups = group_by_boundaries(p, counts, **rules) if b.learned else group_fixed(counts, b.fixed_size, **rules)
            raw.append((ex.breaks, [int(x > 0.5) for x in p]))
            grp.append((ex.breaks, breaks_from_groups(groups, n)))

    def summarise(pairs):
        prf = [boundary_prf(r, h) for r, h in pairs]
        return {
            "precision": mean(x[0] for x in prf),
            "recall": mean(x[1] for x in prf),
            "f1": mean(x[2] for x in prf),
            "window_diff": mean(window_diff(r, h) for r, h in pairs),
            "pk": mean(pk(r, h) for r, h in pairs),
        }

    return {"head": summarise(raw), "grouping": summarise(grp)}


# ---------------------------------------------------------------------------
# Summary metrics


def rouge_scores(preds: Sequence[str], refs: Sequence[str]) -> dict:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    return {k: mean(s[k].fmeasure for s in scores) for k in ["rouge1", "rouge2", "rougeLsum"]}


def bert_scores(preds: Sequence[str], refs: Sequence[str], model_type: str, device) -> dict:
    from bert_score import score

    p, r, f = score(list(preds), list(refs), model_type=model_type, device=str(device), verbose=False)
    return {"bertscore_p": p.mean().item(), "bertscore_r": r.mean().item(), "bertscore_f1": f.mean().item()}


class NLIConsistency:
    """P(entailment) of each parent summary given its children's text (premise truncated)."""

    def __init__(self, model_name: str, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.device = device
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail = next(i for name, i in labels.items() if "entail" in name)

    @torch.no_grad()
    def score(self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 16) -> list[float]:
        out = []
        for i in range(0, len(premises), batch_size):
            enc = self.tok(list(premises[i : i + batch_size]), list(hypotheses[i : i + batch_size]), truncation="only_first", max_length=512, padding=True, return_tensors="pt").to(self.device)
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, self.entail]
            out.extend(probs.tolist())
        return out

    def tree_consistency(self, tree: HierarchicalGraph) -> float:
        premises, hyps = [], []
        for node in tree.nodes:
            if node.children:
                premises.append(" ".join(tree.nodes[c].text for c in node.children))
                hyps.append(node.text)
        return mean(self.score(premises, hyps)) if premises else float("nan")


def evaluate_summaries(pipeline: GraspPipeline, docs: Sequence[dict], cfg, device, nli: NLIConsistency | None = None) -> dict:
    trees, preds, refs = [], [], []
    for i, doc in enumerate(docs):
        tree = pipeline.build(doc["article"])
        trees.append(tree)
        preds.append(tree.root_text)
        refs.append(doc["abstract"])
        log.info("doc %d/%d: %d nodes, %d levels", i + 1, len(docs), len(tree.nodes), max(tree.levels()) + 1)
    out = rouge_scores(preds, refs)
    if cfg.eval.run_bertscore:
        out.update(bert_scores(preds, refs, cfg.eval.bertscore_model, device))
    if nli is not None:
        out["nli_parent_entailment"] = mean(nli.tree_consistency(t) for t in trees)
    out["avg_levels"] = mean(max(t.levels()) + 1 for t in trees)
    out["avg_nodes"] = mean(len(t.nodes) for t in trees)
    return out, trees


ABLATIONS = {
    "full": {},
    "no_prefix": {"decoder": {"use_prefix": False}},
    "no_sim_edges": {"graph": {"use_sim_edges": False}},
    "fixed_grouping": {"boundary": {"learned": False}},
}
