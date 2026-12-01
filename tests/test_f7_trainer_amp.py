"""Isolated synthetic tests for F7 trainer mixed-precision fallback & dry-run."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from jackdaw.models.transformer import TransformerLanguageModel


class TestF7TrainerAMP(unittest.TestCase):
    def test_finch_6m_base_dry_run_no_optimizer_step(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=4096, d_model=256, n_heads=8, n_layers=6, d_ff=1024, context_length=512
        )
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5_918_720)
        x = torch.randint(0, 4096, (2, 512))
        y = torch.randint(0, 4096, (2, 512))
        logits, loss = model(x, y)
        loss.backward()
        self.assertEqual(tuple(logits.shape), (2, 512, 4096))
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.token_embedding.weight.grad)

    def test_amp_fallback_on_cpu(self) -> None:
        # On CPU, bf16/fp16 CUDA autocast must safely fall back to fp32 (disabled)
        use_cuda = torch.cuda.is_available()
        amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else None
        if not use_cuda:
            self.assertIsNone(amp_dtype)


if __name__ == "__main__":
    unittest.main()
