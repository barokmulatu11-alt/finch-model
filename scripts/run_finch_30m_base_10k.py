#!/usr/bin/env python3
"""Preflight, 10K-step pretraining runner, and post-run validator for Finch 30M Base v1."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jackdaw.generation.generate import generate
from jackdaw.models import build_model
from jackdaw.training.checkpoint import load_checkpoint, load_trained_model
from jackdaw.training.experiment import run_experiment

EXPECTED_PARAMS = 27_841_536
EXPECTED_TOKENIZER_SHA256 = "f993c3f42ca32e7171531580c105c6dc7785901f4664d3c531a6b9c839a4e24b"

DIAGNOSTIC_PROMPTS = [
    ("greeting", "Hello! How are you doing today?"),
    ("conversation", "I had a long day at work and just want to relax."),
    ("explanation", "Photosynthesis is the process by which plants"),
    ("story", "Once upon a time in a quiet valley,"),
    ("question", "The capital of France is"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight(cfg: dict) -> dict:
    tok_path = Path(cfg["tokenizer"]["path"])
    if not tok_path.is_absolute():
        tok_path = REPO_ROOT / tok_path
    train_path = Path(cfg["data"]["train_path"])
    val_path = Path(cfg["data"]["val_path"])
    for p in (tok_path, train_path, val_path):
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")
    tok_hash = sha256_file(tok_path)
    if tok_hash != EXPECTED_TOKENIZER_SHA256:
        raise ValueError(f"Tokenizer hash mismatch: {tok_hash} != {EXPECTED_TOKENIZER_SHA256}")

    model = build_model(cfg["model"], vocab_size=int(cfg["tokenizer"]["vocab_size"]))
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != EXPECTED_PARAMS:
        raise ValueError(f"Parameter count {n_params} != {EXPECTED_PARAMS}")

    return {
        "parameters": n_params,
        "tokenizer_sha256": tok_hash,
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finch_30m_base_v1.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    info = preflight(cfg)
    print("PREFLIGHT_30M_OK:", json.dumps(info, indent=2))
    if args.preflight_only:
        return 0

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    exp_dir = Path(cfg["paths"]["experiment_dir"])
    auto_resume = (ckpt_dir / "latest.pt").exists()
    rc = run_experiment(cfg_path, [], resume=auto_resume, root=REPO_ROOT)
    if rc != 0:
        return rc

    latest = load_checkpoint(ckpt_dir / "latest.pt")
    best_model, tok, best_payload = load_trained_model(ckpt_dir / "best.pt")
    n_params = sum(p.numel() for p in best_model.parameters())
    if n_params != EXPECTED_PARAMS:
        raise ValueError(f"Final best.pt parameter count {n_params} != {EXPECTED_PARAMS}")

    samples = {}
    for label, prompt in DIAGNOSTIC_PROMPTS:
        ids = tok.encode(prompt)
        out = generate(best_model, ids, max_new_tokens=60, temperature=0.7, top_k=40, repetition_penalty=1.15, seed=7)
        samples[label] = {"prompt": prompt, "output": tok.decode(out[len(ids):])}
    (exp_dir / "diagnostic_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    print("FINAL_30M_OK:", json.dumps({
        "latest_step": latest["trainer_state"]["step"],
        "best_step": best_payload["trainer_state"]["step"],
        "best_val_loss": best_payload["trainer_state"]["best_val_loss"],
        "parameters": n_params,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
