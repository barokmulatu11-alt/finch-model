"""Train the Stage C decoder-only Transformer.

Usage:
    python scripts/train_transformer.py                               # configs/transformer.yaml
    python scripts/train_transformer.py --set training.max_steps=200  # quick trial
    python scripts/train_transformer.py --resume                      # continue after Ctrl+C

Ctrl+C at any time saves checkpoints/<exp>/latest.pt; --resume continues exactly
where it stopped (same data order, same dropout masks, same optimizer state).
All the work happens in src/jackdaw/training/experiment.py (shared with the bigram).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jackdaw.training.experiment import run_experiment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "transformer.yaml"))
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true", help="continue from latest.pt")
    args = parser.parse_args()
    return run_experiment(args.config, args.overrides, args.resume, ROOT)


if __name__ == "__main__":
    sys.exit(main())
