"""
Finch-6M-Base Extended Kaggle T4 Benchmark (Non-Destructive)
- Verifies 5,918,720 parameters
- Tests batch sizes 4, 8, 16 with 5 warm-up + 50 measured iterations
- Verifies every parameter has a finite gradient after backward (NO optimizer.step())
- Reports median/avg iteration time, exact tokens/sec, peak VRAM, and 126M-token ETA
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jackdaw.models.transformer import TransformerLanguageModel

TOTAL_TOKENS_F6_V2 = 126_079_228


def benchmark_batch(
    model: TransformerLanguageModel,
    device: str,
    bf16_ok: bool,
    batch_size: int,
    seq_len: int = 512,
    warmup: int = 5,
    iters: int = 50,
) -> dict:
    x = torch.randint(0, 4096, (batch_size, seq_len), device=device)
    y = torch.randint(0, 4096, (batch_size, seq_len), device=device)

    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_ok):
            _, loss = model(x, y)
        loss.backward()

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times: list[float] = []
    for _ in range(iters):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_ok):
            _, loss = model(x, y)
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        loss.backward()  # NO optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    # Verify every parameter has a finite gradient
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"

    avg_s = statistics.mean(times)
    med_s = statistics.median(times)
    tok_per_iter = batch_size * seq_len
    tok_per_sec = tok_per_iter / avg_s
    est_hours_126m = (TOTAL_TOKENS_F6_V2 / tok_per_sec) / 3600.0

    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "iters": iters,
        "avg_iter_ms": round(avg_s * 1000, 2),
        "median_iter_ms": round(med_s * 1000, 2),
        "tokens_per_sec": round(tok_per_sec, 1),
        "est_hours_126m_theoretical": round(est_hours_126m, 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0,
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 2) if device == "cuda" else 0.0,
        "all_grads_finite": True,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_ok = bool(device == "cuda" and torch.cuda.is_bf16_supported())

    model = TransformerLanguageModel(
        vocab_size=4096, d_model=256, n_heads=8, n_layers=6, d_ff=1024, context_length=512
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count == 5_918_720, f"Expected 5,918,720 params, got {param_count}"

    results = []
    for bs in (4, 8, 16):
        results.append(benchmark_batch(model, device, bf16_ok, bs))

    print(json.dumps({
        "device": device,
        "torch": torch.__version__,
        "bf16_used": bf16_ok,
        "parameters": param_count,
        "optimizer_step_called": False,
        "batches": results,
    }, indent=2))


if __name__ == "__main__":
    main()
