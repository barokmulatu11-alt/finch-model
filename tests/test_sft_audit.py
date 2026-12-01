"""Independent correctness audit tests for Finch 1.1 SFT infrastructure."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F

from jackdaw.data.sft_dataset import SFTExample, collate_sft_batch
from jackdaw.models.transformer import TransformerLanguageModel
from jackdaw.tokenizer.chat_format import IGNORE_INDEX, build_chat_tokenizer, serialize_conversation
from jackdaw.training.sft_trainer import SFTTrainer


class TestSFTAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = build_chat_tokenizer(merges=[])

    def test_gradients_zero_on_masked_positions(self) -> None:
        msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Ok"},
        ]
        ser = serialize_conversation(msgs, self.tokenizer)
        x = torch.tensor([ser.input_ids], dtype=torch.long)
        y = torch.tensor([ser.target_ids], dtype=torch.long)

        model = TransformerLanguageModel(
            vocab_size=self.tokenizer.vocab_size, d_model=32, n_heads=2, n_layers=1, context_length=32
        )
        logits, _ = model(x)
        logits.retain_grad()
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()

        assert logits.grad is not None
        for pos, tgt in enumerate(ser.target_ids):
            pos_grad_norm = float(logits.grad[0, pos].abs().sum().item())
            if tgt == IGNORE_INDEX:
                self.assertEqual(pos_grad_norm, 0.0, f"Masked position {pos} had non-zero gradient!")
            else:
                self.assertGreater(pos_grad_norm, 0.0, f"Unmasked position {pos} had zero gradient!")

    def test_all_masked_sequence_rejected_no_nan(self) -> None:
        # User-only conversation has no assistant targets -> must be rejected, not produce NaN
        ex = SFTExample("1", [{"role": "user", "content": "Hello"}])
        with self.assertRaises(ValueError):
            collate_sft_batch([ex], self.tokenizer, context_length=32)

    def test_deterministic_interruption_and_resumption_equivalence(self) -> None:
        examples = [
            SFTExample("1", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]),
            SFTExample("2", [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]),
        ]

        def make_model_and_opt():
            torch.manual_seed(999)
            m = TransformerLanguageModel(
                vocab_size=self.tokenizer.vocab_size, d_model=32, n_heads=2, n_layers=1, context_length=32
            )
            o = torch.optim.AdamW(m.parameters(), lr=1e-3)
            return m, o

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # 1. Uninterrupted 4-step run
            m1, o1 = make_model_and_opt()
            t1 = SFTTrainer(
                m1, o1, self.tokenizer, examples, examples, p / "c1", p / "m1.jsonl",
                batch_size=2, max_steps=4, eval_interval=2, seed=1337,
            )
            res1 = t1.train()

            # 2. Interrupted at step 2, then resumed to step 4
            m2, o2 = make_model_and_opt()
            t2 = SFTTrainer(
                m2, o2, self.tokenizer, examples, examples, p / "c2", p / "m2.jsonl",
                batch_size=2, max_steps=2, eval_interval=2, seed=1337,
            )
            t2.train()
            payload = torch.load(p / "c2" / "latest.pt", weights_only=False)

            m3, o3 = make_model_and_opt()
            t3 = SFTTrainer(
                m3, o3, self.tokenizer, examples, examples, p / "c2", p / "m2.jsonl",
                batch_size=2, max_steps=4, eval_interval=2, seed=1337,
            )
            t3.resume(payload)
            res3 = t3.train()

            self.assertAlmostEqual(res1["train_loss"], res3["train_loss"], places=6)
            for (n1, p1), (n3, p3) in zip(m1.named_parameters(), m3.named_parameters()):
                self.assertTrue(torch.allclose(p1, p3, atol=1e-6), f"Weight mismatch on {n1}")


if __name__ == "__main__":
    unittest.main()
