import math

import pytest
import torch

from jackdaw.models.bigram import BigramLanguageModel
from jackdaw.training.optimizer import SGD, AdamW, build_optimizer, learning_rate_at
from jackdaw.utils.seed import make_generator


def _loss(w):
    return ((w - 3.0) ** 2).sum()


def test_sgd_step_is_w_minus_lr_times_grad():
    w = torch.nn.Parameter(torch.tensor([0.0]))
    opt = SGD([w], lr=0.1)
    _loss(w).backward()  # gradient = 2 (w - 3) = -6
    opt.step()
    assert torch.allclose(w.detach(), torch.tensor([0.6]))  # matches the worked example in the docstring


def test_sgd_converges_on_a_parabola():
    w = torch.nn.Parameter(torch.tensor([0.0]))
    opt = SGD([w], lr=0.1)
    for _ in range(100):
        opt.zero_grad()
        _loss(w).backward()
        opt.step()
    assert abs(w.item() - 3.0) < 1e-4


def test_adamw_first_step_moves_each_weight_by_lr():
    w = torch.nn.Parameter(torch.tensor([0.0, 10.0]))
    opt = AdamW([w], lr=0.01, weight_decay=0.0)
    _loss(w).backward()
    opt.step()
    assert torch.allclose(w.detach(), torch.tensor([0.01, 9.99]), atol=1e-6)


@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_adamw_matches_pytorch_reference(weight_decay):
    torch.manual_seed(0)
    init = torch.randn(5, 4)
    targets = torch.randn(5, 4)
    w_ours = torch.nn.Parameter(init.clone())
    w_ref = torch.nn.Parameter(init.clone())
    ours = AdamW([w_ours], lr=0.05, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay)
    ref = torch.optim.AdamW([w_ref], lr=0.05, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay)
    for _ in range(25):
        for w, opt in ((w_ours, ours), (w_ref, ref)):
            opt.zero_grad()
            ((w - targets) ** 3).abs().sum().backward()
            opt.step()
    assert torch.allclose(w_ours, w_ref, atol=1e-5)


def test_optimizer_step_changes_model_weights():
    model = BigramLanguageModel(10, generator=make_generator(0))
    before = model.logit_table.detach().clone()
    opt = build_optimizer(model, {"type": "adamw", "lr": 0.01, "weight_decay": 0.0})
    idx = torch.randint(0, 10, (4, 8))
    _, loss = model(idx, idx)
    loss.backward()
    opt.step()
    assert not torch.equal(before, model.logit_table.detach())


def test_lr_schedules():
    const = {"type": "constant", "warmup_steps": 0}
    assert learning_rate_at(500, 1e-3, const, 1000) == 1e-3
    warm = {"type": "constant", "warmup_steps": 10}
    assert learning_rate_at(0, 1e-3, warm, 1000) == pytest.approx(1e-4)
    assert learning_rate_at(9, 1e-3, warm, 1000) == pytest.approx(1e-3)
    cos = {"type": "cosine", "warmup_steps": 0, "min_lr": 1e-4}
    assert learning_rate_at(0, 1e-3, cos, 1000) == pytest.approx(1e-3)
    assert learning_rate_at(500, 1e-3, cos, 1000) == pytest.approx(0.5 * (1e-3 + 1e-4))
    assert learning_rate_at(1000, 1e-3, cos, 1000) == pytest.approx(1e-4)
    assert not math.isnan(learning_rate_at(5, 1e-3, cos, 1))
