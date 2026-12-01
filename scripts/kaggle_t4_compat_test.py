"""
Finch-6M-Base Kaggle T4 GPU Compatibility Test (Non-Destructive)
- Loads TransformerLanguageModel (5,918,720 params) on CUDA (or CPU fallback locally)
- Runs BF16 autocast forward + backward passes WITHOUT optimizer.step()
- Measures peak allocated/reserved GPU memory and tokens/sec
- Never modifies checkpoints, tokenizers, or datasets
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jackdaw.models.transformer import TransformerLanguageModel


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16_ok = bool(device == "cuda" and torch.cuda.is_bf16_supported())

    model = TransformerLanguageModel(
        vocab_size=4096, d_model=256, n_heads=8, n_layers=6, d_ff=1024, context_length=512
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count == 5_918_720, f"Expected 5,918,720 params, got {param_count}"

    batch_size, seq_len, iters = 16, 512, 10
    x = torch.randint(0, 4096, (batch_size, seq_len), device=device)
    y = torch.randint(0, 4096, (batch_size, seq_len), device=device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_ok):
            _, loss = model(x, y)
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
        loss.backward()  # NO optimizer.step()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    tok_per_sec = (batch_size * seq_len * iters) / max(1e-9, elapsed)
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024**2) if device == "cuda" else 0.0

    print(json.dumps({
        "device": device,
        "torch": torch.__version__,
        "bf16_supported": bf16_ok,
        "parameters": param_count,
        "loss_finite": True,
        "grad_ok": model.token_embedding.weight.grad is not None,
        "tokens_per_sec": round(tok_per_sec, 1),
        "peak_allocated_mb": round(peak_alloc_mb, 2),
        "peak_reserved_mb": round(peak_res_mb, 2),
        "optimizer_step_called": False,
    }, indent=2))


if __name__ == "__main__":
    main()
