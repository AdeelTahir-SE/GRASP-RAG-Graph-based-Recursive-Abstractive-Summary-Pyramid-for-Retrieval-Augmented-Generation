"""Decoder, model save/load, pipeline and a training step, with tiny random models (no downloads)."""

import pytest
import torch

pytest.importorskip("transformers")

from grasp.data import BoundaryExample, SummaryExample, make_summary_examples  # noqa: E402
from grasp.encoder import HashEncoder  # noqa: E402
from grasp.model import GraspModel  # noqa: E402
from grasp.pipeline import GraspPipeline, HierarchicalGraph  # noqa: E402

from .conftest import make_text  # noqa: E402


def test_prefix_changes_encoder_inputs_and_loss_backprops(tiny_model, tiny_tokenizer):
    m = tiny_model
    enc = tiny_tokenizer(["the graph node summary", "a paper model"], padding=True, return_tensors="pt")
    child = torch.randn(2, 3, 32, requires_grad=True)
    cmask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    emb, mask = m.decoder.encoder_inputs(enc["input_ids"], enc["attention_mask"], child, cmask)
    assert emb.shape[1] == enc["input_ids"].shape[1] + 4 and mask.shape == emb.shape[:2]

    labels = tiny_tokenizer(["root summary", "tree"], padding=True, return_tensors="pt")["input_ids"]
    labels[labels == tiny_tokenizer.pad_token_id] = -100
    out = m.decoder(enc["input_ids"], enc["attention_mask"], labels, child, cmask)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert child.grad is not None and child.grad.abs().sum() > 0          # summary loss reaches the GNN via the prefix
    assert m.decoder.projector.net[0].weight.grad is not None


def test_generate_with_and_without_prefix(tiny_model, tiny_tokenizer):
    enc = tiny_tokenizer(["the graph node summary"], return_tensors="pt")
    ids = tiny_model.decoder.generate(enc["input_ids"], enc["attention_mask"], torch.randn(1, 2, 32), max_new_tokens=4, num_beams=2)
    assert ids.shape[0] == 1
    ids = tiny_model.decoder.generate(enc["input_ids"], enc["attention_mask"], max_new_tokens=4)
    assert ids.shape[0] == 1


def test_save_and_load_roundtrip(tiny_model, tiny_tokenizer, tmp_path):
    tiny_model.save(tmp_path / "ckpt", tiny_tokenizer)
    loaded = GraspModel.load(tmp_path / "ckpt")
    for (k, a), (_, b) in zip(tiny_model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k
    assert loaded.cfg.gnn.dim == 32


@pytest.mark.parametrize("overrides", [{}, {"decoder": {"use_prefix": False}}, {"boundary": {"learned": False}}, {"graph": {"use_sim_edges": False}}])
def test_pipeline_builds_single_rooted_tree(tiny_model, tiny_tokenizer, overrides):
    from grasp.config import _update

    _update(tiny_model.cfg, overrides)
    pipe = GraspPipeline(tiny_model, HashEncoder(32), tiny_tokenizer, "cpu")
    tree = pipe.build(make_text(23))
    _check_tree(tree, n_leaves=23)
    again = HierarchicalGraph.from_dict(tree.to_dict())
    assert again.root == tree.root and len(again.nodes) == len(tree.nodes)
    assert tree.pretty().startswith(f"[L{tree.nodes[tree.root].level}")


def test_pipeline_max_levels_still_one_root(tiny_model, tiny_tokenizer):
    tiny_model.cfg.max_levels = 2
    tree = GraspPipeline(tiny_model, HashEncoder(32), tiny_tokenizer, "cpu").build(make_text(40))
    _check_tree(tree, n_leaves=40)
    assert max(tree.levels()) <= 2


def _check_tree(tree, n_leaves):
    levels = tree.levels()
    assert len(levels[0]) == n_leaves
    roots = [n for n in tree.nodes if n.parent is None]
    assert len(roots) == 1 and roots[0].id == tree.root
    for n in tree.nodes:
        if n.level > 0:
            assert 1 <= len(n.children) <= tree_max_children(n, tree)
            assert all(tree.nodes[c].parent == n.id and tree.nodes[c].level == n.level - 1 for c in n.children)
            assert n.text.strip()
        # children are contiguous in text order
        if n.children:
            leaves = _leaves(tree, n.id)
            assert leaves == list(range(leaves[0], leaves[-1] + 1))


def tree_max_children(node, tree):
    return 10_000 if node.id == tree.root else 6 + 1   # force_progress may make one triple; max_levels root takes all


def _leaves(tree, nid):
    n = tree.nodes[nid]
    if not n.children:
        return [nid]
    return [leaf for c in n.children for leaf in _leaves(tree, c)]


def test_one_training_step_each_stage(tiny_cfg, tiny_model, tiny_tokenizer, tmp_path):
    from grasp.train import Trainer

    tiny_cfg.train.output_dir = str(tmp_path / "out")
    tiny_cfg.train.batch_size = 2
    tiny_cfg.train.boundary_batch_size = 2
    tiny_cfg.train.grad_accum = 1
    tiny_cfg.train.log_every = 1
    tiny_cfg.train.save_every = 0
    for s in ["a", "b", "c1", "c2"]:
        setattr(tiny_cfg.train, f"stage_{s}_steps", 2)

    docs = [{"id": str(i), "article": make_text(10, seed=i), "abstract": "the root summary of the paper ."} for i in range(4)]
    bnd = [BoundaryExample([f"the node {i} text level" for i in range(6)], [0, 0, 1, 0, 0]) for _ in range(4)]

    trainer = Trainer.__new__(Trainer)    # skip base-model download in __init__
    trainer.cfg, trainer.device = tiny_cfg, torch.device("cpu")
    trainer.out_root = tmp_path / "out"
    trainer.model, trainer.tokenizer, trainer.encoder = tiny_model, tiny_tokenizer, HashEncoder(32)
    trainer._docs, trainer._summary, trainer._boundary, trainer._pos_weight = docs, None, bnd, None

    exs = make_summary_examples(docs, tiny_cfg, tiny_tokenizer)
    assert all(isinstance(e, SummaryExample) and e.paragraphs for e in exs)

    before = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    final = trainer.run(["a", "b", "c1", "c2"])
    after = tiny_model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert any(k.startswith("decoder.bart.") for k in changed)
    assert any(k.startswith("gnn.") for k in changed)
    assert any(k.startswith("boundary.") for k in changed)
    assert any(k.startswith("decoder.projector.") for k in changed)
    for s in ["a", "b", "c1", "c2"]:
        assert (tmp_path / "out" / f"stage_{s}" / "heads.pt").exists()
    GraspModel.load(final)
