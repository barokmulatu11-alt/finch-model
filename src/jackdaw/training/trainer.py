"""The training loop. Model-agnostic: any module with ``forward(idx, targets) -> (logits, loss)``.

One optimisation step
    1. sample a batch           x, y = get_batch(train)            (B, T) each
    2. forward pass             logits, loss = model(x, y)         loss = mean cross-entropy
    3. clear old gradients      optimizer.zero_grad()
    4. backward pass            loss.backward()                    fills p.grad = dL/dp for every p
    5. clip gradients           rescale if their global L2 norm > grad_clip
    6. update                   optimizer.step()                   p <- p - lr * (...)

Backpropagation (step 4) is the chain rule applied from the loss back to every
parameter. For a bigram model the whole chain is short. With p = softmax(W[i])
and target j, the gradient of L = -log p_j with respect to the logits is

        dL/dW[i, k] = p_k - 1[k == j]

i.e. "predicted probability minus the truth". Example with V = 3, p = [0.2, 0.5, 0.3],
target j = 2:  gradient = [0.2, 0.5, -0.7]. Gradient descent raises the
correct logit and lowers the others in proportion to how much probability they
wrongly received. Only the rows of W that were actually looked up get a
gradient. PyTorch's autograd computes this for us; a test checks it against
the formula above.

Evaluation
    Every ``eval_interval`` steps the model is scored on ``eval_iters`` batches
    from train and from validation *with gradients off and dropout off*. The
    evaluation batches are drawn from a freshly seeded generator each time, so
    every evaluation sees the same batches and curves are comparable step to
    step. Validation loss rising while training loss falls = overfitting.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import torch

from jackdaw.data.batching import get_batch
from jackdaw.training.checkpoint import capture_rng_state, restore_rng_state, save_checkpoint
from jackdaw.training.optimizer import learning_rate_at
from jackdaw.utils.logging import MetricsLogger
from jackdaw.utils.seed import make_generator


def clip_gradients(parameters, max_norm: float | None) -> float:
    """Global L2 norm of all gradients; if above ``max_norm``, scale them all down to it.

    Scaling every gradient by the same factor keeps the update *direction* and
    only limits its size, which protects against a rare huge gradient wrecking
    the weights.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)).item()
    if max_norm is not None and total > max_norm:
        scale = max_norm / (total + 1e-6)
        for g in grads:
            g.mul_(scale)
    return total


def draw_batch(source, batch_size: int, context_length: int, generator: torch.Generator):
    """A batch from a 1-D token tensor, or from any source with a get_batch method
    (TokenStream, PackedChatRows). Both return (x, y) of shape (B, T), int64."""
    if hasattr(source, "get_batch"):
        return source.get_batch(batch_size, context_length, generator)
    return get_batch(source, batch_size, context_length, generator)


class Trainer:
    """train_data / val_data: 1-D token tensors, or sources with get_batch (see draw_batch).

    Gradient accumulation (training.grad_accum_steps = k, default 1): each optimizer step
    averages the gradients of k micro-batches of batch_size sequences. The update equals
    one batch of k * batch_size sequences (exactly so when dropout is off; tested), at the
    activation memory of one micro-batch.
    """

    def __init__(self, model, optimizer, train_data, val_data,
                 cfg: dict, tokenizer_state: dict, provenance: dict, logger, metrics: MetricsLogger,
                 checkpoint_dir: str | Path):
        self.model, self.optimizer = model, optimizer
        self.train_data, self.val_data = train_data, val_data
        self.cfg, self.tcfg = cfg, cfg["training"]
        self.tokenizer_state, self.provenance = tokenizer_state, provenance
        self.logger, self.metrics = logger, metrics
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = next(self.model.parameters()).device
        self.batch_generator = make_generator(cfg["seed"] + 1)
        self.state: dict[str, Any] = {
            "step": 0, "tokens_seen": 0, "train_seconds": 0.0,
            "best_val_loss": math.inf, "evals_without_improvement": 0, "history": [],
        }

    # ---- checkpoints ---------------------------------------------------
    def save(self, name: str) -> Path:
        return save_checkpoint(self.checkpoint_dir / name, {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "trainer_state": self.state,
            "rng_state": capture_rng_state(self.batch_generator),
            "config": self.cfg,
            "tokenizer": self.tokenizer_state,
            "provenance": self.provenance,
        })

    def _sync_optimizer_hyperparams(self) -> None:
        opt_cfg = self.cfg.get("optimizer", {})
        target_wd = opt_cfg.get("weight_decay", 0.0)
        for group in self.optimizer.param_groups:
            has_2d = any(p.dim() >= 2 for p in group["params"])
            group["weight_decay"] = target_wd if has_2d else 0.0
            if "betas" in group and "betas" in opt_cfg:
                group["betas"] = tuple(opt_cfg["betas"])
            if "eps" in group and "eps" in opt_cfg:
                group["eps"] = opt_cfg["eps"]

    def resume(self, payload: dict) -> None:
        if payload["tokenizer"] != self.tokenizer_state:
            raise ValueError("Checkpoint tokenizer differs from the current one; refusing to resume")
        if payload.get("config", {}).get("model") and self.cfg.get("model"):
            shape_keys = ("type", "d_model", "n_heads", "n_layers", "context_length", "d_ff", "tie_weights")
            mismatch = {
                k: (payload["config"]["model"].get(k), self.cfg["model"].get(k))
                for k in shape_keys
                if payload["config"]["model"].get(k) != self.cfg["model"].get(k)
            }
            if mismatch:
                raise ValueError(f"Checkpoint architecture differs from current config: {mismatch}")
        self.model.load_state_dict(payload["model_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self._sync_optimizer_hyperparams()
        self.state = copy.deepcopy(payload["trainer_state"])
        restore_rng_state(payload["rng_state"], self.batch_generator)
        self.provenance = copy.deepcopy(payload["provenance"])

    # ---- evaluation ----------------------------------------------------
    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()
        eval_generator = make_generator(self.cfg["seed"] + 2)  # same eval batches every time
        out = {}
        amp_dtype = self._resolve_amp_dtype()
        for split, data in (("train", self.train_data), ("val", self.val_data)):
            losses = []
            for _ in range(self.tcfg["eval_iters"]):
                x, y = draw_batch(data, self.tcfg["batch_size"], self.tcfg["context_length"], eval_generator)
                x, y = x.to(self.device), y.to(self.device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    _, loss = self.model(x, y)
                losses.append(loss.item())
            out[split] = sum(losses) / len(losses)
        self.model.train(was_training)
        return out

    def _resolve_amp_dtype(self) -> torch.dtype | None:
        req_precision = str(self.tcfg.get("precision", "fp32")).lower()
        use_cuda = self.device.type == "cuda"
        if req_precision == "bf16" and use_cuda and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if req_precision == "fp16" and use_cuda:
            return torch.float16
        return None

    # ---- training loop -------------------------------------------------
    def train(self) -> str:
        """Run until max_steps, early stopping, or Ctrl+C. Returns the stop reason."""
        t = self.tcfg
        max_steps = t["max_steps"]
        stop_after_step = t.get("stop_after_step")
        early = t.get("early_stopping", {}) or {}
        B, T = t["batch_size"], t["context_length"]
        accum = int(t.get("grad_accum_steps", 1))
        if accum < 1:
            raise ValueError("training.grad_accum_steps must be >= 1")
        amp_dtype = self._resolve_amp_dtype()
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        self.model.train()
        if self.state["step"] == 0:
            self._evaluate_and_record(grad_norm=None, step_loss=None)  # loss of the untrained model

        running_loss, running_n = 0.0, 0
        segment_start = time.perf_counter()
        seconds_before = self.state["train_seconds"]
        try:
            while self.state["step"] < max_steps:
                step = self.state["step"]
                lr = learning_rate_at(step, self.cfg["optimizer"]["lr"], self.cfg.get("lr_schedule", {}), max_steps)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr

                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(accum):
                    x, y = draw_batch(self.train_data, B, T, self.batch_generator)
                    x, y = x.to(self.device), y.to(self.device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                        _, loss = self.model(x, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"loss became {loss.item()} at step {step}; try a lower learning rate")
                    scaler.scale(loss / accum).backward()  # gradients add up across micro-batches
                    step_loss += loss.item() / accum
                if scaler.is_enabled():
                    scaler.unscale_(self.optimizer)
                grad_norm = clip_gradients(self.model.parameters(), t.get("grad_clip"))
                scaler.step(self.optimizer)
                scaler.update()

                self.state["step"] += 1
                self.state["tokens_seen"] += B * T * accum
                self.state["train_seconds"] = seconds_before + time.perf_counter() - segment_start
                running_loss += step_loss
                running_n += 1
                step = self.state["step"]

                if step % t["log_interval"] == 0:
                    self.logger.info(f"step {step:>6}/{max_steps} | loss {running_loss / running_n:.4f} | "
                                     f"lr {lr:.2e} | grad norm {grad_norm:.3f} | "
                                     f"{self.state['tokens_seen'] / max(1e-9, self.state['train_seconds']):,.0f} tok/s")
                if step % t["eval_interval"] == 0 or step == max_steps:
                    improved = self._evaluate_and_record(grad_norm, running_loss / max(1, running_n))
                    running_loss, running_n = 0.0, 0
                    if improved:
                        self.save("best.pt")
                    if early.get("enabled") and self.state["evals_without_improvement"] >= early["patience"]:
                        self.save("latest.pt")
                        self.logger.info(f"early stopping: no validation improvement in {early['patience']} evaluations")
                        return "early_stopping"
                if step % t["checkpoint_interval"] == 0:
                    path = self.save("latest.pt")
                    self.logger.info(f"checkpoint saved: {path}")
                if stop_after_step is not None and step >= int(stop_after_step):
                    self.save("latest.pt")
                    self.logger.info(f"stop_after_step reached ({stop_after_step}); stopping cleanly")
                    return "stop_after_step"
        except KeyboardInterrupt:
            path = self.save("latest.pt")
            self.logger.info(f"interrupted at step {self.state['step']}; state saved to {path}. Resume with --resume")
            return "interrupted"
        self.save("latest.pt")
        return "completed"

    def _evaluate_and_record(self, grad_norm: float | None, step_loss: float | None) -> bool:
        losses = self.estimate_loss()
        s = self.state
        # best.pt tracks ANY improvement; the patience counter only resets on a
        # meaningful one (> min_delta), so tiny gains cannot postpone early stopping forever.
        min_delta = (self.tcfg.get("early_stopping", {}) or {}).get("min_delta", 0.0)
        if losses["val"] < s["best_val_loss"] - min_delta:
            s["evals_without_improvement"] = 0
        else:
            s["evals_without_improvement"] += 1
        improved = losses["val"] < s["best_val_loss"]
        if improved:
            s["best_val_loss"] = losses["val"]
        record = {
            "step": s["step"], "train_loss": losses["train"], "val_loss": losses["val"],
            "step_loss_avg": step_loss, "lr": self.optimizer.param_groups[0]["lr"],
            "grad_norm": grad_norm, "tokens_seen": s["tokens_seen"],
            "elapsed_s": round(s["train_seconds"], 2),
        }
        s["history"].append(record)
        self.metrics.log(record)
        self.logger.info(f"eval  step {s['step']:>6} | train {losses['train']:.4f} | val {losses['val']:.4f}"
                         f"{'  (best)' if improved else ''}")
        return improved
