"""Train GRASP.

    python scripts/train.py --config configs/colab.yaml --stages a b c1 c2
    python scripts/train.py --config configs/colab.yaml --stages c1 c2 --init checkpoints/stage_b
    python scripts/train.py --config configs/colab.yaml --set train.stage_a_steps=500 data.train_docs=2000
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grasp.config import load_config  # noqa: E402
from grasp.train import STAGES, Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/colab.yaml")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--init", default=None, help="checkpoint dir to start from (e.g. checkpoints/stage_a)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.batch_size=8")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.set)
    final = Trainer(cfg, init=args.init).run(args.stages)
    print(f"saved final model to {final}")


if __name__ == "__main__":
    main()
