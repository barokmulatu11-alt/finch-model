"""Supervised Fine-Tuning (SFT) trainer with assistant-only loss masking and checkpointing."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from jackdaw.data.sft_dataset import SFTExample, collate_sft_batch
from jackdaw.tokenizer.bpe import BPETokenizer
from jackdaw.tokenizer.chat_format import IGNORE_INDEX, TOKENIZER_VERSION
from jackdaw.training.checkpoint import capture_rng_state, restore_rng_state, save_checkpoint
from jackdaw.training.trainer import clip_gradients


class SFTTrainer:
    """
    Lightweight SFT trainer for conversational Finch models.
    Preserves pretraining `Trainer` untouched while adding assistant-only loss masking,
    gradient clipping, validation loss, checkpointing, resumption, and reproducible seeds.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        tokenizer: BPETokenizer,
        train_examples: Sequence[SFTExample],
        val_examples: Sequence[SFTExample],
        checkpoint_dir: Path,
        metrics_path: Path,
        batch_size: int = 8,
        max_steps: int = 100,
        eval_interval: int = 25,
        grad_clip: float | None = 1.0,
        seed: int = 1337,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.tokenizer = tokenizer
        self.train_examples = list(train_examples)
        self.val_examples = list(val_examples)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.metrics_path = Path(metrics_path)
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.eval_interval = eval_interval
        self.grad_clip = grad_clip
        self.seed = seed
        self.step = 0
        self.best_val_loss = float("inf")
        self.rng = random.Random(seed)
        self.torch_rng = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)

    def _compute_masked_loss(self, examples: Sequence[SFTExample]) -> float:
        x, y = collate_sft_batch(examples, self.tokenizer, self.model.context_length)
        device = next(self.model.parameters()).device
        x, y = x.to(device), y.to(device)
        logits, _ = self.model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, self.model.vocab_size),
            y.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )
        return float(loss.item())

    @torch.no_grad()
    def estimate_val_loss(self) -> float:
        if not self.val_examples:
            return float("nan")
        self.model.eval()
        batch = self.val_examples[: self.batch_size]
        val_loss = self._compute_masked_loss(batch)
        self.model.train()
        return val_loss

    def save(self, name: str) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return save_checkpoint(
            self.checkpoint_dir / name,
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "step": self.step,
                "best_val_loss": self.best_val_loss,
                "tokenizer_version": TOKENIZER_VERSION,
                "rng_state": capture_rng_state(self.torch_rng),
                "py_rng_state": self.rng.getstate(),
            },
        )

    def resume(self, payload: dict) -> None:
        self.model.load_state_dict(payload["model_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.step = int(payload["step"])
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        if "rng_state" in payload:
            restore_rng_state(payload["rng_state"], self.torch_rng)
        if "py_rng_state" in payload:
            self.rng.setstate(payload["py_rng_state"])

    def train(self) -> dict[str, float]:
        self.model.train()
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        last_train_loss = 0.0
        last_val_loss = float("nan")

        while self.step < self.max_steps:
            batch = [self.rng.choice(self.train_examples) for _ in range(min(self.batch_size, len(self.train_examples)))]
            x, y = collate_sft_batch(batch, self.tokenizer, self.model.context_length)
            device = next(self.model.parameters()).device
            x, y = x.to(device), y.to(device)

            self.optimizer.zero_grad(set_to_none=True)
            logits, _ = self.model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, self.model.vocab_size),
                y.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            loss.backward()
            grad_norm = clip_gradients(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            self.step += 1
            last_train_loss = float(loss.item())

            if self.step % self.eval_interval == 0 or self.step == self.max_steps:
                last_val_loss = self.estimate_val_loss()
                if last_val_loss < self.best_val_loss:
                    self.best_val_loss = last_val_loss
                    self.save("best.pt")
                self.save("latest.pt")
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": self.step,
                                "train_loss": last_train_loss,
                                "val_loss": last_val_loss,
                                "grad_norm": grad_norm,
                            }
                        )
                        + "\n"
                    )

        return {"step": float(self.step), "train_loss": last_train_loss, "val_loss": last_val_loss}
