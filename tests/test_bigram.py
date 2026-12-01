import math

import torch
import torch.nn.functional as F

from jackdaw.evaluation.metrics import count_bigram_cross_entropy, cross_entropy, softmax
from jackdaw.evaluation.provenance import parameter_fingerprint
from jackdaw.models import build_model
from jackdaw.models.bigram import BigramLanguageModel
from jackdaw.utils.seed import make_generator


def test_initialisation_is_random_small_and_seeded():
    a = BigramLanguageModel(50, init_std=0.02, generator=make_generator(1))
    b = BigramLanguageModel(50, init_std=0.02, generator=make_generator(1))
    c = BigramLanguageModel(50, init_std=0.02, generator=make_generator(2))
    w = a.logit_table.detach()
    assert abs(w.mean().item()) < 0.002
    assert abs(w.std().item() - 0.02) < 0.002
    assert w.unique().numel() > 2000                                   # not constant / not zeros
    assert parameter_fingerprint(a) == parameter_fingerprint(b)        # same seed, same weights
    assert parameter_fingerprint(a) != parameter_fingerprint(c)        # different seed, different weights


def test_parameter_count():
    model = build_model({"type": "bigram"}, vocab_size=94)
    assert sum(p.numel() for p in model.parameters()) == 94 * 94


def test_forward_shapes():
    model = BigramLanguageModel(30)
    idx = torch.randint(0, 30, (4, 7))
    logits, loss = model(idx)
    assert logits.shape == (4, 7, 30) and loss is None
    logits, loss = model(idx, idx)
    assert loss.shape == () and torch.isfinite(loss)


def test_logits_are_rows_of_the_table():
    model = BigramLanguageModel(10)
    logits, _ = model(torch.tensor([[3, 7]]))
    assert torch.equal(logits[0, 0], model.logit_table[3])
    assert torch.equal(logits[0, 1], model.logit_table[7])


def test_initial_loss_is_close_to_log_vocab_size():
    V = 94
    model = BigramLanguageModel(V, generator=make_generator(0))
    idx = torch.randint(0, V, (16, 32), generator=make_generator(1))
    _, loss = model(idx, torch.roll(idx, -1, dims=1))
    assert abs(loss.item() - math.log(V)) < 0.05


def test_softmax_and_cross_entropy_match_pytorch_and_hand_example():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    p = softmax(logits)
    assert torch.allclose(p, torch.tensor([[0.6652, 0.2447, 0.0900]]), atol=1e-4)
    assert abs(cross_entropy(logits, torch.tensor([0])).item() - 0.4076) < 1e-4
    big = torch.randn(64, 20) * 30  # large logits: stability check
    t = torch.randint(0, 20, (64,))
    assert torch.allclose(cross_entropy(big, t), F.cross_entropy(big, t), atol=1e-5)
    assert torch.allclose(softmax(big), F.softmax(big, dim=-1), atol=1e-6)


def test_gradient_equals_probabilities_minus_one_hot():
    model = BigramLanguageModel(3)
    with torch.no_grad():
        model.logit_table.copy_(torch.tensor([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]))
    _, loss = model(torch.tensor([[1]]), torch.tensor([[2]]))
    loss.backward()
    grad = model.logit_table.grad
    expected_row = softmax(torch.tensor([2.0, 1.0, 0.0])) - torch.tensor([0.0, 0.0, 1.0])
    assert torch.allclose(grad[1], expected_row, atol=1e-6)
    assert torch.count_nonzero(grad[0]) == 0 and torch.count_nonzero(grad[2]) == 0  # unused rows: no gradient


def test_count_reference_is_near_zero_for_deterministic_text():
    cyclic = torch.arange(5).repeat(200)  # 0 1 2 3 4 0 1 ... : next token is fully determined
    assert count_bigram_cross_entropy(cyclic, cyclic, 5, alpha=1e-6) < 1e-3
