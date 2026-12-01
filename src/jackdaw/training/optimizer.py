"""Optimizers and learning-rate schedules, written out step by step.

Gradient descent
    Backpropagation gives, for every parameter w, the gradient g = dL/dw:
    how much the loss rises per unit increase of w. Stepping against it lowers
    the loss (for a small enough step size, the learning rate lr):
        w  <-  w - lr * g
    1-D example: L(w) = (w - 3)^2,  g = 2(w - 3).  Start w = 0, lr = 0.1:
        g = -6  ->  w = 0.6;   g = -4.8  ->  w = 1.08;   ... -> converges to 3.

AdamW (Loshchilov & Hutter, 2019), per parameter, at step t = 1, 2, ...
    m  <- b1*m + (1-b1)*g            running mean of gradients     ("momentum")
    v  <- b2*v + (1-b2)*g^2          running mean of squared grads ("scale")
    m_hat = m / (1 - b1^t)           bias correction: m and v start at 0,
    v_hat = v / (1 - b2^t)           so early averages are too small
    w  <- w - lr*wd*w                decoupled weight decay (shrink toward 0)
    w  <- w - lr * m_hat / (sqrt(v_hat) + eps)
    Dividing by sqrt(v_hat) gives every parameter a step of roughly lr in size,
    whatever the raw scale of its gradient. On step 1, m_hat = g and v_hat = g^2,
    so the update is lr * g/|g| = lr * sign(g): exactly lr per parameter.

    "Decoupled" means the decay is applied to the weights directly, not added
    to g (where Adam's per-parameter scaling would distort it).

Weight decay groups
    Matrices (dim >= 2) are decayed; vectors such as biases and LayerNorm gains
    (dim < 2) are not, since shrinking them toward 0 has no regularising value.

What can go wrong
    - lr too high: loss oscillates or diverges (NaN). lr too low: slow progress.
    - Forgetting optimizer.zero_grad(): PyTorch *adds* new gradients to old ones.
"""

from __future__ import annotations

import math

import torch


class SGD(torch.optim.Optimizer):
    """Plain gradient descent: w <- w - lr * (g + wd * w)."""

    def __init__(self, params, lr: float, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p -= group["lr"] * (p.grad + group["weight_decay"] * p)
        return None


class AdamW(torch.optim.Optimizer):
    """Jackdaw's own AdamW. Matches ``torch.optim.AdamW`` (verified in tests)."""

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t, m, v = state["step"], state["m"], state["v"]

                p.mul_(1 - lr * wd)                          # decoupled weight decay
                m.mul_(b1).add_(g, alpha=1 - b1)             # m = b1*m + (1-b1)*g
                v.mul_(b2).addcmul_(g, g, value=1 - b2)      # v = b2*v + (1-b2)*g^2
                m_hat = m / (1 - b1**t)
                v_hat = v / (1 - b2**t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))
        return None


def parameter_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_optimizer(model: torch.nn.Module, opt_cfg: dict) -> torch.optim.Optimizer:
    kind = opt_cfg["type"]
    groups = parameter_groups(model, opt_cfg.get("weight_decay", 0.0))
    if kind == "adamw":
        return AdamW(groups, lr=opt_cfg["lr"], betas=opt_cfg.get("betas", (0.9, 0.999)), eps=opt_cfg.get("eps", 1e-8))
    if kind == "sgd":
        return SGD(groups, lr=opt_cfg["lr"])
    if kind == "torch_adamw":  # reference implementation, for comparison experiments
        return torch.optim.AdamW(groups, lr=opt_cfg["lr"], betas=opt_cfg.get("betas", (0.9, 0.999)), eps=opt_cfg.get("eps", 1e-8))
    raise ValueError(f"Unknown optimizer type {kind!r}")


def learning_rate_at(step: int, base_lr: float, schedule_cfg: dict, max_steps: int) -> float:
    """Learning rate for optimisation step ``step`` (0-based).

    warmup:   rises linearly from ~0 to base_lr over ``warmup_steps`` (avoids huge
              early updates while Adam's statistics are still noisy)
    constant: base_lr afterwards
    cosine:   decays from base_lr to min_lr along half a cosine wave by max_steps
    """
    warmup = schedule_cfg.get("warmup_steps", 0)
    if warmup and step < warmup:
        return base_lr * (step + 1) / warmup
    kind = schedule_cfg.get("type", "constant")
    if kind == "constant":
        return base_lr
    if kind == "cosine":
        min_lr = schedule_cfg.get("min_lr", 0.0)
        progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown lr schedule {kind!r}")
