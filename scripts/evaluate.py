"""Evaluate a trained checkpoint on arXiv test documents, with ablations.

    python scripts/evaluate.py --checkpoint checkpoints/final --ablations full no_prefix no_sim_edges fixed_grouping

Note: inference-time ablations switch a component off in a model trained with it.
For a clean ablation, also train with the same flag (e.g. --set decoder.use_prefix=false)
and evaluate that checkpoint with "full".
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grasp.config import _update, resolve_device  # noqa: E402
from grasp.data import doc_paragraphs, load_arxiv, load_markdown_boundary_examples, make_synthetic_boundary_examples  # noqa: E402
from grasp.encoder import SentenceEncoder  # noqa: E402
from grasp.evaluate import ABLATIONS, NLIConsistency, evaluate_boundaries, evaluate_summaries  # noqa: E402
from grasp.model import GraspModel, load_tokenizer  # noqa: E402
from grasp.pipeline import GraspPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ablations", nargs="+", default=["full"], choices=list(ABLATIONS))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="results JSON (default <checkpoint>/eval.json)")
    ap.add_argument("--save-trees", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    base = GraspModel.load(args.checkpoint, args.set)
    cfg = base.cfg
    device = resolve_device(cfg.device)
    encoder = SentenceEncoder(cfg.encoder.model_name, device, cfg.encoder.batch_size)
    tokenizer = load_tokenizer(cfg, args.checkpoint)
    docs = load_arxiv(cfg, "test", cfg.eval.docs)
    if cfg.data.boundary_source == "markdown":
        bnd = load_markdown_boundary_examples(cfg.data.boundary_path, cfg)[: max(cfg.eval.docs * 4, 100)]
    else:
        bnd = make_synthetic_boundary_examples([doc_paragraphs(d, cfg) for d in docs], cfg, max(cfg.eval.docs * 4, 100), seed=1234)
    nli = NLIConsistency(cfg.eval.nli_model, device) if cfg.eval.run_nli else None

    results = {}
    out_dir = Path(args.checkpoint)
    for name in args.ablations:
        logging.info("=== ablation: %s ===", name)
        model = GraspModel.load(args.checkpoint, args.set) if name != "full" else base
        _update(model.cfg, ABLATIONS[name])
        model.to(device)
        res = {"boundaries": evaluate_boundaries(model, encoder, tokenizer, bnd, device)}
        pipe = GraspPipeline(model, encoder, tokenizer, device)
        res["summaries"], trees = evaluate_summaries(pipe, docs, cfg=model.cfg, device=device, nli=nli)
        results[name] = res
        print(json.dumps({name: res}, indent=2))
        if args.save_trees:
            tdir = out_dir / f"trees_{name}"
            tdir.mkdir(exist_ok=True)
            for doc, tree in zip(docs, trees):
                tree.save_json(tdir / f"{doc['id']}.json")

    out = Path(args.out) if args.out else out_dir / "eval.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
