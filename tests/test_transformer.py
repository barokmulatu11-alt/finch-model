import math

import pytest
import torch
import torch.nn.functional as F

from jackdaw.evaluation.provenance import parameter_fingerprint
from jackdaw.generation.generate import generate
from jackdaw.models import build_model
from jackdaw.models.attention import CausalSelfAttention
from jackdaw.models.layers import LayerNorm, gelu
from jackdaw.models.transformer import TransformerLanguageModel
from jackdaw.training.optimizer import build_optimizer
from jackdaw.utils.seed import make_generator

V, D, H, L, T = 50, 32, 4, 2, 16


def small_model(seed=0, **kw):
    args = dict(d_model=D, n_heads=H, n_layers=L, context_length=T, dropout=0.0)
    args.update(kw)
    return TransformerLanguageModel(V, generator=make_generator(seed), **args)


# ---- individual components ---------------------------------------------------
def test_layernorm_matches_pytorch_and_hand_example():
    ln = LayerNorm(4)
    y = ln(torch.tensor([[1.0, 2.0, 3.0, 6.0]]))
    assert torch.allclose(y, torch.tensor([[-1.0690, -0.5345, 0.0, 1.6036]]), atol=1e-3)
    x = torch.randn(3, 5, 8) * 4 + 2
    ours, ref = LayerNorm(8), torch.nn.LayerNorm(8)
    with torch.no_grad():
        ours.weight.copy_(torch.randn(8)); ours.bias.copy_(torch.randn(8))
        ref.weight.copy_(ours.weight); ref.bias.copy_(ours.bias)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_gelu_matches_pytorch_and_known_values():
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(gelu(x), F.gelu(x), atol=1e-6)
    assert torch.allclose(gelu(torch.tensor([1.0, 0.0, -1.0])), torch.tensor([0.8413, 0.0, -0.1587]), atol=1e-4)


def test_attention_worked_example_from_docstring():
    q = k = v = torch.tensor([1.0, 2.0, 3.0]).view(3, 1)
    scores = (q @ k.T).masked_fill(~torch.tril(torch.ones(3, 3, dtype=torch.bool)), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ v
    assert torch.allclose(out.squeeze(), torch.tensor([1.0, 1.881, 2.948]), atol=1e-3)


def test_attention_matches_pytorch_reference():
    torch.manual_seed(0)
    attn = CausalSelfAttention(D, H, T, dropout=0.0)
    x = torch.randn(2, T, D)
    q, k, v = attn.qkv(x).split(D, dim=-1)
    shape = lambda t: t.view(2, T, H, D // H).transpose(1, 2)  # noqa: E731
    ref = F.scaled_dot_product_attention(shape(q), shape(k), shape(v), is_causal=True)
    ref = attn.proj(ref.transpose(1, 2).reshape(2, T, D))
    assert torch.allclose(attn(x), ref, atol=1e-5)


def test_multi_head_equals_concatenated_single_heads():
    torch.manual_seed(1)
    attn = CausalSelfAttention(D, H, T, dropout=0.0)
    x = torch.randn(1, 6, D)
    q, k, v = attn.qkv(x)[0].split(D, dim=-1)
    dh = D // H
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    heads = []
    for i in range(H):  # one head at a time, plain 2-D matrices
        s = slice(i * dh, (i + 1) * dh)
        scores = (q[:, s] @ k[:, s].T / math.sqrt(dh)).masked_fill(~mask, float("-inf"))
        heads.append(torch.softmax(scores, dim=-1) @ v[:, s])
    expected = attn.proj(torch.cat(heads, dim=-1))
    assert torch.allclose(attn(x)[0], expected, atol=1e-5)


def test_attention_weights_are_lower_triangular_and_normalised():
    attn = CausalSelfAttention(D, H, T, dropout=0.0)
    attn.record_attention = True
    attn(torch.randn(2, 10, D))
    w = attn.last_attention                                        # (B, h, T, T)
    upper = torch.triu(torch.ones(10, 10, dtype=torch.bool), diagonal=1)
    assert torch.all(w[..., upper] == 0)
    assert torch.allclose(w.sum(-1), torch.ones(2, H, 10), atol=1e-6)


# ---- causal masking: no information from the future ---------------------------
def test_future_tokens_do_not_change_past_logits():
    model = small_model().eval()
    a = torch.randint(0, V, (1, T), generator=make_generator(3))
    b = a.clone()
    b[0, 9:] = (b[0, 9:] + 7) % V                                  # change only positions 9..T-1
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :9], lb[0, :9], atol=1e-6)         # earlier predictions identical
    assert not torch.allclose(la[0, 9:], lb[0, 9:])                # later ones do change


def test_gradient_from_position_t_never_reaches_later_inputs():
    model = small_model().eval()
    idx = torch.randint(0, V, (1, T), generator=make_generator(4))
    x = model.token_embedding(idx).detach().requires_grad_(True)
    h = x + model.position_embedding(T)
    for block in model.blocks:
        h = block(h)
    logits = model.ln_final(h) @ model.token_embedding.weight.T
    t = 5
    logits[0, t].sum().backward()
    grad_per_position = x.grad[0].abs().sum(dim=-1)
    assert torch.all(grad_per_position[t + 1:] == 0)               # strictly zero: no leakage
    assert torch.all(grad_per_position[: t + 1] > 0)               # past and present do influence it


# ---- whole model ----------------------------------------------------------------
def test_forward_shapes_and_context_limit():
    model = small_model()
    logits, loss = model(torch.randint(0, V, (3, T)), torch.randint(0, V, (3, T)))
    assert logits.shape == (3, T, V) and loss.shape == ()
    logits, _ = model(torch.randint(0, V, (2, 5)))
    assert logits.shape == (2, 5, V)
    with pytest.raises(ValueError):
        model(torch.randint(0, V, (1, T + 1)))


def test_parameter_count_formula():
    model = small_model()
    d, ff = D, 4 * D
    per_block = 2 * (2 * d) + (d * 3 * d + 3 * d) + (d * d + d) + (d * ff + ff) + (ff * d + d)
    expected = V * d + T * d + L * per_block + 2 * d
    assert sum(p.numel() for p in model.parameters()) == expected
    untied = small_model(tie_weights=False)
    assert sum(p.numel() for p in untied.parameters()) == expected + V * d


def test_default_config_is_about_one_million_parameters():
    model = build_model({"type": "transformer", "d_model": 128, "n_heads": 4, "n_layers": 4,
                         "context_length": 128}, vocab_size=1024)
    n = sum(p.numel() for p in model.parameters())
    assert 900_000 < n < 1_000_000


def test_initialisation_random_seeded_and_scaled():
    a, b, c = small_model(0), small_model(0), small_model(1)
    assert parameter_fingerprint(a) == parameter_fingerprint(b)
    assert parameter_fingerprint(a) != parameter_fingerprint(c)
    assert abs(a.token_embedding.weight.std().item() - 0.02) < 0.003
    resid = a.blocks[0].attn.proj.weight.std().item()
    assert abs(resid - 0.02 / math.sqrt(2 * L)) < 0.002
    assert torch.all(a.blocks[0].ln1.weight == 1) and torch.all(a.blocks[0].attn.qkv.bias == 0)


def test_weight_tying_shares_the_embedding():
    model = small_model()
    names = [n for n, _ in model.named_parameters()]
    assert "output_weight" not in names
    idx = torch.randint(0, V, (1, 4))
    _, loss = model(idx, idx)
    loss.backward()
    assert model.token_embedding.weight.grad is not None


def test_initial_loss_is_close_to_log_vocab_size():
    model = TransformerLanguageModel(1024, d_model=64, n_heads=4, n_layers=2, context_length=32,
                                     dropout=0.0, generator=make_generator(0))
    idx = torch.randint(0, 1024, (8, 32), generator=make_generator(1))
    _, loss = model(idx, torch.roll(idx, -1, 1))
    assert abs(loss.item() - math.log(1024)) < 0.1


def test_every_parameter_receives_gradient():
    model = small_model()
    idx = torch.randint(0, V, (4, T))
    _, loss = model(idx, torch.roll(idx, -1, 1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_dropout_active_in_train_and_off_in_eval():
    model = small_model(dropout=0.5)
    idx = torch.randint(0, V, (2, T))
    model.train()
    assert not torch.equal(model(idx)[0], model(idx)[0])
    model.eval()
    assert torch.equal(model(idx)[0], model(idx)[0])


def test_can_memorise_a_short_sequence():
    """A learnable task: repeat a fixed 16-token pattern. Loss must fall far below log V."""
    model = small_model()
    opt = build_optimizer(model, {"type": "adamw", "lr": 3e-3, "weight_decay": 0.0})
    pattern = torch.randint(0, V, (T + 1,), generator=make_generator(5))
    x, y = pattern[:-1].unsqueeze(0), pattern[1:].unsqueeze(0)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_generation_beyond_context_window_crops_input():
    model = small_model().eval()
    out = generate(model, [1, 2, 3], max_new_tokens=3 * T, seed=0)
    assert len(out) == 3 + 3 * T
    assert generate(model, [1, 2, 3], 3 * T, seed=0) == out
