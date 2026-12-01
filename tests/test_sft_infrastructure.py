"""Automated tests for Finch 1.1 SFT infrastructure (stdlib unittest, zero extra deps)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from jackdaw.data.sft_dataset import (
    SFTExample,
    collate_sft_batch,
    split_sft_dataset,
    validate_sft_example,
)
from jackdaw.evaluation.chat_eval_suite import CHAT_EVAL_SUITE, check_repetition
from jackdaw.models.transformer import TransformerLanguageModel
from jackdaw.tokenizer.chat_format import (
    CHAT_SPECIAL_TOKENS,
    IGNORE_INDEX,
    TOKENIZER_VERSION,
    build_chat_tokenizer,
    expand_model_embeddings,
    serialize_conversation,
)
from jackdaw.training.sft_trainer import SFTTrainer


class TestSFTInfrastructure(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = build_chat_tokenizer(merges=[])

    def test_tokenizer_special_tokens_and_version(self) -> None:
        self.assertEqual(TOKENIZER_VERSION, "finch_chat_v1")
        for tok in CHAT_SPECIAL_TOKENS:
            self.assertIn(tok, self.tokenizer.special_ids)

    def test_chat_serialization_and_assistant_only_masking(self) -> None:
        msgs = [
            {"role": "system", "content": "You are Finch."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        ser = serialize_conversation(msgs, self.tokenizer)
        end_id = self.tokenizer.special_ids["<|end|>"]
        # Target must mask system/user tokens with IGNORE_INDEX (-100)
        self.assertIn(IGNORE_INDEX, ser.target_ids)
        # Last target token must be <|end|> (unmasked)
        self.assertEqual(ser.target_ids[-1], end_id)
        self.assertEqual(ser.loss_mask[-1], 1)

    def test_dataset_validation_and_leakage_free_split(self) -> None:
        valid = SFTExample("1", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
        dup = SFTExample("2", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
        empty = SFTExample("3", [{"role": "user", "content": ""}, {"role": "assistant", "content": "Hello"}])
        no_asst = SFTExample("4", [{"role": "user", "content": "Hi"}])
        other = SFTExample("5", [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Goodbye"}])

        self.assertTrue(validate_sft_example(valid))
        self.assertFalse(validate_sft_example(empty))
        self.assertFalse(validate_sft_example(no_asst))

        train_s, val_s = split_sft_dataset([valid, dup, empty, no_asst, other], val_fraction=0.5, seed=42)
        self.assertEqual(len(train_s) + len(val_s), 2)
        self.assertNotEqual(train_s[0].id, val_s[0].id)

    def test_padding_masked_in_collate(self) -> None:
        ex = SFTExample("1", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Ok"}])
        x, y = collate_sft_batch([ex], self.tokenizer, context_length=64)
        self.assertEqual(x.shape, (1, 64))
        self.assertEqual(y.shape, (1, 64))
        self.assertEqual(int(y[0, -1].item()), IGNORE_INDEX)

    def test_checkpoint_embedding_expansion(self) -> None:
        model = TransformerLanguageModel(vocab_size=257, d_model=32, n_heads=2, n_layers=1, context_length=32)
        old_weight = model.token_embedding.weight[:257].clone()
        expand_model_embeddings(model, new_vocab_size=262)
        self.assertEqual(model.vocab_size, 262)
        self.assertTrue(torch.allclose(model.token_embedding.weight[:257], old_weight))

    def test_sft_trainer_and_resumption(self) -> None:
        examples = [
            SFTExample("1", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]),
            SFTExample("2", [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]),
        ]
        model = TransformerLanguageModel(
            vocab_size=self.tokenizer.vocab_size, d_model=32, n_heads=2, n_layers=1, context_length=32
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trainer = SFTTrainer(
                model=model,
                optimizer=opt,
                tokenizer=self.tokenizer,
                train_examples=examples,
                val_examples=examples,
                checkpoint_dir=tmp_path / "ckpt",
                metrics_path=tmp_path / "metrics.jsonl",
                batch_size=2,
                max_steps=4,
                eval_interval=2,
                seed=1337,
            )
            res = trainer.train()
            self.assertEqual(res["step"], 4.0)
            self.assertTrue((tmp_path / "ckpt" / "latest.pt").exists())

            payload = torch.load(tmp_path / "ckpt" / "latest.pt", weights_only=False)
            trainer2 = SFTTrainer(
                model=model,
                optimizer=opt,
                tokenizer=self.tokenizer,
                train_examples=examples,
                val_examples=examples,
                checkpoint_dir=tmp_path / "ckpt",
                metrics_path=tmp_path / "metrics.jsonl",
                max_steps=6,
            )
            trainer2.resume(payload)
            self.assertEqual(trainer2.step, 4)

    def test_eval_suite_and_repetition_detector(self) -> None:
        self.assertGreaterEqual(len(CHAT_EVAL_SUITE), 7)
        self.assertTrue(check_repetition("the cat sat the cat sat the cat sat"))
        self.assertFalse(check_repetition("Hello! How can I help you today?"))


if __name__ == "__main__":
    unittest.main()
