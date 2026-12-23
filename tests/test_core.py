"""Torch-only tests: segmenter, graph builder, GNN, boundary grouping, metrics, data."""

import random

import pytest
import torch

from grasp.boundary import BoundaryHead, boundary_loss, breaks_from_groups, force_progress, group_by_boundaries, group_fixed
from grasp.config import GraspConfig, load_config, parse_override
from grasp.evaluate import boundary_prf, pk, window_diff
from grasp.gnn import GraphEncoder
from grasp.graph import NEXT, NUM_RELATIONS, PREV, SELF, SIM, build_adjacency
from grasp.segment import segment, split_paragraphs


# --- segmenter ---------------------------------------------------------------

def test_split_paragraphs_blank_lines_and_single_newlines():
    assert split_paragraphs("a b\n\nc d\n\n\ne") == ["a b", "c d", "e"]
    assert split_paragraphs("line one\nline two") == ["line one", "line two"]


def test_segment_splits_long_paragraph_by_sentence():
    long_para = " ".join(f"Sentence number {i} is here." for i in range(100))   # 500 words
    nodes = segment(long_para, max_tokens=60, min_words=3)
    assert len(nodes) > 5
    assert all(len(n.split()) <= 60 for n in nodes)
    assert " ".join(nodes).split() == long_para.split()


def test_segment_merges_short_heading():
    nodes = segment("Introduction\n\nThis is the first real paragraph of text.", max_tokens=50, min_words=3)
    assert len(nodes) == 1 and nodes[0].startswith("Introduction")


# --- graph -------------------------------------------------------------------

def test_adjacency_edges_and_padding():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 16)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    adj = build_adjacency(x, mask, k=2)
    assert adj.shape == (2, NUM_RELATIONS, 6, 6)
    assert adj[0, PREV, 3, 2] and not adj[0, PREV, 2, 3]
    assert adj[0, NEXT, 2, 3]
    assert adj[:, SELF].diagonal(dim1=1, dim2=2).all()
    assert (adj[0, SIM].sum(-1) == 2).all()
    assert not adj[0, SIM].diagonal().any()
    # no edges touch padded nodes except their self loop
    assert not adj[1, PREV:, 4:, :].any() and not adj[1, PREV:, :, 4:].any()


def test_adjacency_without_sim():
    adj = build_adjacency(torch.randn(5, 8), k=3, use_sim=False)
    assert not adj[SIM].any()


# --- GNN ---------------------------------------------------------------------

def test_gnn_shapes_padding_and_gradients():
    torch.manual_seed(0)
    gnn = GraphEncoder(in_dim=32, dim=32, layers=3, heads=8)
    x = torch.randn(2, 7, 32, requires_grad=True)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[1, 5:] = False
    h = gnn(x, build_adjacency(x.detach(), mask, k=3), mask)
    assert h.shape == (2, 7, 32)
    assert torch.isfinite(h).all()
    assert (h[1, 5:] == 0).all()
    h.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_gnn_padding_does_not_change_real_nodes():
    torch.manual_seed(0)
    gnn = GraphEncoder(in_dim=16, dim=16, layers=2, heads=4).eval()
    x = torch.randn(1, 4, 16)
    h1 = gnn(x, build_adjacency(x, k=2))
    xp = torch.cat([x, torch.randn(1, 3, 16)], 1)
    mp = torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    h2 = gnn(xp, build_adjacency(xp, mp, k=2), mp)
    assert torch.allclose(h1, h2[:, :4], atol=1e-5)


# --- boundary + grouping -------------------------------------------------------

def test_boundary_head_and_loss():
    head = BoundaryHead(dim=16, hidden=8)
    h = torch.randn(2, 5, 16)
    logits = head(h)
    assert logits.shape == (2, 4)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[1, 3:] = False
    loss = boundary_loss(logits, torch.zeros(2, 4), mask, pos_weight=3.0)
    assert loss.ndim == 0 and torch.isfinite(loss)


def _check_rules(groups, n, counts, max_size=6, max_tokens=1000):
    assert [i for g in groups for i in g] == list(range(n))           # order kept, full cover
    for g in groups:
        assert len(g) <= max_size
        if len(g) > 1:
            assert sum(counts[i] for i in g) <= max_tokens


def test_grouping_follows_probabilities():
    probs = [0.1, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1]                      # breaks after 1 and 4
    groups = group_by_boundaries(probs, [10] * 8)
    assert groups == [[0, 1], [2, 3, 4], [5, 6, 7]]


def test_grouping_never_leaves_singletons_when_avoidable():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(2, 40)
        probs = [rng.random() for _ in range(n - 1)]
        counts = [rng.randint(5, 150) for _ in range(n)]
        groups = group_by_boundaries(probs, counts)
        _check_rules(groups, n, counts)
        assert all(len(g) >= 2 for g in groups)        # every pair fits in 1000 tokens here
        assert len(groups) < n


def test_grouping_token_limit_forces_singletons():
    groups = group_by_boundaries([0.1, 0.1, 0.1], [900, 900, 50, 50], max_tokens=1000)
    _check_rules(groups, 4, [900, 900, 50, 50])
    assert [0] in groups


def test_force_progress_and_fixed():
    assert force_progress([[0], [1], [2]], 3) == [[0, 1, 2]]
    assert force_progress([[0], [1]], 2) == [[0, 1]]
    assert group_fixed([10] * 9, size=4) in ([[0, 1, 2, 3], [4, 5, 6, 7, 8]], [[0, 1, 2, 3], [4, 5], [6, 7, 8]])
    assert breaks_from_groups([[0, 1], [2, 3, 4]], 5) == [0, 1, 0, 0]


# --- metrics -----------------------------------------------------------------

def test_metrics_perfect_and_wrong():
    ref = [0, 0, 1, 0, 0, 1, 0, 0]
    assert boundary_prf(ref, ref)[2] == 1.0
    assert window_diff(ref, ref) == 0.0 and pk(ref, ref) == 0.0
    wrong = [1, 0, 0, 0, 1, 0, 0, 1]
    assert window_diff(ref, wrong) > 0 and boundary_prf(ref, wrong)[2] == 0.0


# --- config + data -------------------------------------------------------------

def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train:\n  batch_size: 7\n")
    cfg = load_config(p, ["gnn.layers=2", "graph.use_sim_edges=false"])
    assert cfg.train.batch_size == 7 and cfg.gnn.layers == 2 and cfg.graph.use_sim_edges is False
    assert parse_override("a.b=3") == {"a": {"b": 3}}
    with pytest.raises(KeyError):
        load_config(None, ["train.nope=1"])


def test_synthetic_boundary_examples():
    from grasp.data import boundary_pos_weight, make_synthetic_boundary_examples

    cfg = GraspConfig()
    docs = [[f"doc{d} para{i}" for i in range(30)] for d in range(10)]
    exs = make_synthetic_boundary_examples(docs, cfg, 100, seed=0)
    assert len(exs) == 100
    for e in exs:
        assert len(e.breaks) == len(e.paragraphs) - 1
        assert sum(e.breaks) >= 1
        # within a run, paragraphs are consecutive in the source doc
        for i, b in enumerate(e.breaks):
            a, c = e.paragraphs[i], e.paragraphs[i + 1]
            da, pa = a.split(); dc, pc = c.split()
            consecutive = da == dc and int(pc[4:]) == int(pa[4:]) + 1
            assert consecutive == (b == 0)
    assert boundary_pos_weight(exs) > 1


def test_markdown_boundary_example():
    from grasp.data import markdown_boundary_example

    cfg = GraspConfig()
    text = "# Intro\n\nFirst paragraph has enough words here.\n\nSecond paragraph has enough words too.\n\n# Methods\n\nThird paragraph has enough words as well."
    ex = markdown_boundary_example(text, cfg)
    assert len(ex.paragraphs) == 3 and ex.breaks == [0, 1]
