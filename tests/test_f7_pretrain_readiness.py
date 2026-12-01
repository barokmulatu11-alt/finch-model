"""Comprehensive pretraining readiness tests for Finch-6M-Base (F7)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jackdaw.models.transformer import TransformerLanguageModel  # noqa: E402
from jackdaw.training.checkpoint import load_checkpoint  # noqa: E402
from jackdaw.training.experiment import run_experiment  # noqa: E402
from jackdaw.utils.config import load_config  # noqa: E402


class TestF7PretrainReadiness(unittest.TestCase):
    def test_1_cpu_compatibility_and_param_count(self) -> None:
        cfg = load_config(ROOT / "configs" / "finch_6m_base_v1.yaml")
        self.assertEqual(cfg["training"]["batch_size"], 16)
        self.assertEqual(cfg["training"]["context_length"], 512)
        self.assertEqual(cfg["training"]["precision"], "bf16")
        self.assertEqual(cfg["training"]["device"], "cuda")
        self.assertNotIn("init_from", cfg)

        model = TransformerLanguageModel(
            vocab_size=4096,
            d_model=cfg["model"]["d_model"],
            n_heads=cfg["model"]["n_heads"],
            n_layers=cfg["model"]["n_layers"],
            d_ff=cfg["model"]["d_ff"],
            context_length=cfg["model"]["context_length"],
            tie_weights=cfg["model"]["tie_weights"],
        )
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5_918_720)
        x = torch.randint(0, 4096, (2, 32))
        y = torch.randint(0, 4096, (2, 32))
        logits, loss = model(x, y)
        loss.backward()
        self.assertEqual(tuple(logits.shape), (2, 32, 4096))
        self.assertTrue(torch.isfinite(loss))

    def test_2_cuda_forward_backward_bf16(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available on this local machine (expected on CPU-only host)")
        device = torch.device("cuda")
        bf16_ok = torch.cuda.is_bf16_supported()
        model = TransformerLanguageModel(
            vocab_size=4096, d_model=256, n_heads=8, n_layers=6, d_ff=1024, context_length=512
        ).to(device)
        x = torch.randint(0, 4096, (16, 512), device=device)
        y = torch.randint(0, 4096, (16, 512), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_ok):
            _, loss = model(x, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")

    def test_3_finite_gradients_cpu(self) -> None:
        model = TransformerLanguageModel(
            vocab_size=4096, d_model=256, n_heads=8, n_layers=6, d_ff=1024, context_length=512
        )
        x = torch.randint(0, 4096, (4, 64))
        y = torch.randint(0, 4096, (4, 64))
        _, loss = model(x, y)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")

    def test_4_dataset_integrity_and_token_count(self) -> None:
        token_dir = ROOT / "data" / "finch" / "f6_v2_tokens" / "finch_chat_v1_4096_f6v2"
        if not (token_dir / "train.json").exists():
            self.skipTest("Tokenized f6_v2_tokens sidecars not present")
        train_meta = json.loads((token_dir / "train.json").read_text(encoding="utf-8"))
        val_meta = json.loads((token_dir / "val.json").read_text(encoding="utf-8"))
        test_meta = json.loads((token_dir / "test.json").read_text(encoding="utf-8"))

        expected_sha = "f993c3f42ca32e7171531580c105c6dc7785901f4664d3c531a6b9c839a4e24b"
        for m in (train_meta, val_meta, test_meta):
            self.assertEqual(m["tokenizer_sha256"], expected_sha)
        self.assertEqual(train_meta["n_documents"], 156_956)
        self.assertEqual(val_meta["n_documents"], 1_601)
        self.assertEqual(test_meta["n_documents"], 1_601)

        total_with_eos = train_meta["n_tokens"] + val_meta["n_tokens"] + test_meta["n_tokens"]
        total_docs = train_meta["n_documents"] + val_meta["n_documents"] + test_meta["n_documents"]
        total_no_eos = total_with_eos - total_docs
        self.assertIn(126_079_228, (total_with_eos, total_no_eos))

    def test_5_and_6_synthetic_optimizer_step_and_checkpoint_resume(self) -> None:
        tok_path = ROOT / "experiments" / "tokenizers" / "finch_chat_v1_4096_f6v2" / "tokenizer.json"
        tok_sha = "f993c3f42ca32e7171531580c105c6dc7785901f4664d3c531a6b9c839a4e24b"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_root = Path(tmp)
            # Copy tokenizer reference via path relative to tmp_root? No, we can write synthetic jsonl in tmp_root
            # and point tokenizer to a copy inside tmp_root with identical bytes.
            (tmp_root / "tok").mkdir()
            (tmp_root / "tok" / "tokenizer.json").write_bytes(tok_path.read_bytes())
            (tmp_root / "data").mkdir()
            sample_text = "Once upon a time there was a curious finch learning to fly across the mountains. " * 20
            for split in ("train", "val"):
                with open(tmp_root / "data" / f"{split}.jsonl", "w", encoding="utf-8") as f:
                    for i in range(6):
                        f.write(json.dumps({"id": f"{split}_{i}", "text": sample_text}) + "\n")

            cfg_path = tmp_root / "cfg.yaml"
            cfg_path.write_text(f"""
experiment_name: synth_test
seed: 1337
data:
  format: jsonl
  train_path: data/train.jsonl
  val_path: data/val.jsonl
  text_field: text
  add_eos: true
  cache_dir: data/cache
tokenizer:
  type: bpe
  path: tok/tokenizer.json
  sha256: {tok_sha}
model:
  type: transformer
  d_model: 64
  n_heads: 4
  n_layers: 2
  context_length: 32
  d_ff: 256
  dropout: 0.0
  tie_weights: true
  init_std: 0.02
  attention: sdpa
training:
  device: cpu
  precision: fp32
  num_threads: 2
  batch_size: 2
  grad_accum_steps: 1
  context_length: 32
  max_steps: 3
  log_interval: 1
  eval_interval: 2
  eval_iters: 2
  checkpoint_interval: 2
  grad_clip: 1.0
  early_stopping:
    enabled: false
optimizer:
  type: adamw
  lr: 6.0e-4
  betas: [0.9, 0.95]
  eps: 1.0e-8
  weight_decay: 0.01
lr_schedule:
  type: cosine
  warmup_steps: 1
  min_lr: 6.0e-5
generation:
  prompt: "Once upon"
  max_new_tokens: 10
  temperature: 0.8
  top_k: 20
  seed: 7
paths:
  checkpoint_dir: ckpt
  experiment_dir: exp
""", encoding="utf-8")

            rc1 = run_experiment(cfg_path, [], resume=False, root=tmp_root)
            self.assertEqual(rc1, 0)
            ckpt1 = load_checkpoint(tmp_root / "ckpt" / "latest.pt")
            self.assertEqual(ckpt1["trainer_state"]["step"], 3)

            rc2 = run_experiment(cfg_path, ["training.max_steps=5"], resume=True, root=tmp_root)
            self.assertEqual(rc2, 0)
            ckpt2 = load_checkpoint(tmp_root / "ckpt" / "latest.pt")
            self.assertEqual(ckpt2["trainer_state"]["step"], 5)
            summary = json.loads((tmp_root / "exp" / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["verification"]["initial_weights_reproduced_from_seed"])


if __name__ == "__main__":
    unittest.main()
