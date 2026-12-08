#!/usr/bin/env python3
"""20-step GPU throughput & memory benchmark for Finch 30M (27.84M params) on Kaggle T4."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jackdaw.models import build_model
from jackdaw.training.optimizer import build_optimizer
from jackdaw.training.trainer import clip_gradients


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Kaggle 30M benchmark")

    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)

    mcfg = {
        "type": "transformer",
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 8,
        "context_length": 1024,
        "d_ff": 2048,
        "dropout": 0.1,
        "tie_weights": True,
        "init_std": 0.02,
        "attention": "sdpa",
    }
    model = build_model(mcfg, vocab_size=4096).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = build_optimizer(model, {"type": "adamw", "lr": 4e-4, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1})
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    B, T, accum = 8, 1024, 4
    steps = 20
    warmup = 3
    times = []

    model.train()
    for step in range(steps):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            x = torch.randint(0, 4096, (B, T), device=device)
            y = torch.randint(0, 4096, (B, T), device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                _, loss = model(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
            scaler.scale(loss / accum).backward()
        scaler.unscale_(optimizer)
        clip_gradients(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if step >= warmup:
            times.append(dt)

    avg_step_s = sum(times) / len(times)
    toks_per_step = B * T * accum
    tok_per_s = toks_per_step / avg_step_s
    est_10k_hours = (avg_step_s * 10_000) / 3600.0

    report = {
        "gpu": torch.cuda.get_device_name(device),
        "parameters": n_params,
        "batch_size": B,
        "grad_accum_steps": accum,
        "context_length": T,
        "tokens_per_step": toks_per_step,
        "avg_step_seconds": round(avg_step_s, 4),
        "tokens_per_second": round(tok_per_s, 1),
        "allocated_mb": round(torch.cuda.memory_allocated(device) / 1e6, 1),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
        "fp16_stable": True,
        "estimated_10k_steps_hours": round(est_10k_hours, 2),
    }
    print("BENCHMARK_30M_OK:", json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
