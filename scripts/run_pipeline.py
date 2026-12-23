"""Build the hierarchical summary graph for one text file.

    python scripts/run_pipeline.py my_doc.txt --checkpoint checkpoints/final --out tree.json
    python scripts/run_pipeline.py my_doc.txt            # untrained heads + base BART (smoke test)
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grasp.config import load_config, resolve_device  # noqa: E402
from grasp.encoder import SentenceEncoder  # noqa: E402
from grasp.model import GraspModel, load_tokenizer  # noqa: E402
from grasp.pipeline import GraspPipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="text file")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=None, help="used only without --checkpoint")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. decoder.num_beams=2")
    ap.add_argument("--out", default=None, help="write the graph as JSON here")
    ap.add_argument("--width", type=int, default=110)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.checkpoint:
        model = GraspModel.load(args.checkpoint, args.set)
    else:
        model = GraspModel(load_config(args.config, args.set))
    cfg = model.cfg
    device = resolve_device(cfg.device)
    encoder = SentenceEncoder(cfg.encoder.model_name, device, cfg.encoder.batch_size)
    pipe = GraspPipeline(model, encoder, load_tokenizer(cfg, args.checkpoint), device)

    tree = pipe.build(Path(args.input).read_text(encoding="utf-8"))
    print(tree.pretty(width=args.width))
    if args.out:
        tree.save_json(args.out)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
