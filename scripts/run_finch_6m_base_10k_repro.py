#!/usr/bin/env python3
"""Controlled reproduction runner and checkpoint validator for Finch 6M Base 10K."""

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

from jackdaw.models import build_model
from jackdaw.training.checkpoint import load_checkpoint
from jackdaw.training.experiment import run_experiment

EXPECTED_PARAMS = 5_918_720
EXPECTED_TOKENIZER_SHA256 = "f993c3f42ca32e7171531580c105c6dc7785901f4664d3c531a6b9c839a4e24b"
EXPECTED_MODEL_CFG = {
    "type": "transformer",
    "d_model": 256,
    "n_heads": 8,
    "n_layers": 6,
    "context_length": 512,
    "d_ff": 1024,
    "tie_weights": True,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_checkpoint(
    ckpt_path: Path,
    *,
    expected_min_step: int | None = None,
    expected_exact_step: int | None = None,
) -> dict:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt.get("config", {})
    mcfg = cfg.get("model", {})
    for k, v in EXPECTED_MODEL_CFG.items():
        if mcfg.get(k) != v:
            raise ValueError(f"{ckpt_path}: model.{k}={mcfg.get(k)!r}, expected {v!r}")

    tok_cfg = cfg.get("tokenizer", {})
    tok_sha = tok_cfg.get("sha256")
    if tok_sha and tok_sha != EXPECTED_TOKENIZER_SHA256:
        raise ValueError(f"{ckpt_path}: tokenizer sha256 {tok_sha} != {EXPECTED_TOKENIZER_SHA256}")

    vocab_size = int(tok_cfg.get("vocab_size", 4096))
    model = build_model(mcfg, vocab_size=vocab_size)
    model.load_state_dict(ckpt["model_state"])
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != EXPECTED_PARAMS:
        raise ValueError(f"{ckpt_path}: parameter count {n_params} != {EXPECTED_PARAMS}")

    step = int(ckpt.get("trainer_state", {}).get("step", -1))
    if expected_exact_step is not None and step != expected_exact_step:
        raise ValueError(f"{ckpt_path}: global step {step} != {expected_exact_step}")
    if expected_min_step is not None and step < expected_min_step:
        raise ValueError(f"{ckpt_path}: global step {step} < {expected_min_step}")

    return {
        "path": str(ckpt_path),
        "step": step,
        "parameters": n_params,
        "tokenizer_sha256": tok_sha or "not_recorded",
        "best_val_loss": ckpt.get("trainer_state", {}).get("best_val_loss"),
    }


def preflight(cfg: dict) -> dict:
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    tok_path = Path(cfg["tokenizer"]["path"])
    train_path = Path(data_cfg["train_path"])
    val_path = Path(data_cfg["val_path"])
    resume_from = Path(paths["resume_from"])

    for p in (tok_path, train_path, val_path, resume_from):
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")

    tok_hash = sha256_file(tok_path)
    if tok_hash != EXPECTED_TOKENIZER_SHA256:
        raise ValueError(f"Tokenizer hash mismatch: {tok_hash} != {EXPECTED_TOKENIZER_SHA256}")

    for bin_path in (train_path, val_path):
        meta_path = bin_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Binary metadata missing: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("tokenizer_sha256") != EXPECTED_TOKENIZER_SHA256:
            raise ValueError(
                f"{bin_path}: metadata tokenizer_sha256={meta.get('tokenizer_sha256')!r} != {EXPECTED_TOKENIZER_SHA256!r}"
            )

    ckpt_info = validate_checkpoint(resume_from, expected_min_step=1)
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None

    return {
        "tokenizer_sha256": tok_hash,
        "starting_checkpoint": ckpt_info,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finch_6m_base_v1_10k_repro.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--no-auto-resume", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    info = preflight(cfg)
    print("PREFLIGHT_OK:", json.dumps(info, indent=2))
    if args.preflight_only:
        return 0

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    auto_resume = (not args.no_auto_resume) and (ckpt_dir / "latest.pt").exists()
    if auto_resume:
        print(f"Resuming interrupted run from {ckpt_dir / 'latest.pt'}")

    rc = run_experiment(cfg_path, [], resume=auto_resume, root=REPO_ROOT)
    if rc != 0:
        return rc

    latest_info = validate_checkpoint(ckpt_dir / "latest.pt", expected_exact_step=cfg["training"]["max_steps"])
    best_info = validate_checkpoint(ckpt_dir / "best.pt", expected_min_step=1)
    print("FINAL_VALIDATION_OK:", json.dumps({"latest": latest_info, "best": best_info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
