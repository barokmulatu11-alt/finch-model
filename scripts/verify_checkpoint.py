"""Check that a checkpoint's weights came from Jackdaw's own random initialisation and were trained.

Usage:
    python scripts/verify_checkpoint.py --checkpoint checkpoints/bigram_char/best.pt

Steps
  1. Load the checkpoint safely (weights_only=True: no code can run from the file).
  2. Rebuild the untrained model from the stored config and seed.
  3. Compare its fingerprint with the one recorded at initialisation time.
  4. Report how much every parameter tensor moved during training.
Exit code 0 only if the initialisation is reproduced AND the weights changed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jackdaw.evaluation.provenance import (  # noqa: E402
    parameter_change,
    parameter_fingerprint,
    rebuild_initial_model,
    verify_chain,
)
from jackdaw.training.checkpoint import load_trained_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    model, tokenizer, payload = load_trained_model(args.checkpoint)
    prov = payload["provenance"]
    chain = verify_chain(payload, ROOT)  # follows init_from parents back to a seeded random init
    reproduced = all(r["ok"] for r in chain)
    rebuilt = rebuild_initial_model(payload, ROOT)
    change = parameter_change(rebuilt, model)
    trained = all(c["l2_distance"] > 0 for c in change.values())

    print(f"checkpoint:            {args.checkpoint} (step {payload['trainer_state']['step']})")
    print(f"init method:           {prov['init_method']}"
          + (f" / seed {prov['init_seed']}" if "init_seed" in prov else ""))
    print(f"recorded fingerprint:  {prov['init_fingerprint']}")
    print(f"rebuilt fingerprint:   {parameter_fingerprint(rebuilt)}")
    for record in chain:
        print(f"  [{'OK' if record['ok'] else 'FAIL'}] {record['stage']}: {record['detail']}")
    print(f"provenance verified:   {reproduced}")
    for name, c in change.items():
        rel = f"{c['relative_change']:.2f}x init norm" if c["relative_change"] is not None else "init was 0"
        print(f"  {name:<30} L2 moved {c['l2_distance']:8.3f} | {rel:<17} | "
              f"{c['fraction_changed']:.1%} of values changed")
    n_total = sum(p.numel() for p in model.parameters())
    n_changed = sum(c["fraction_changed"] * p.numel() for (_, c), p in zip(change.items(), model.parameters()))
    print(f"parameters:            {n_total:,} trainable, {n_changed:,.0f} changed ({n_changed / n_total:.2%})")
    print(f"weights trained:       {trained}")
    return 0 if reproduced and trained else 1


if __name__ == "__main__":
    sys.exit(main())
