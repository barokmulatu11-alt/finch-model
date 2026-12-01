import pytest
import torch

from jackdaw.generation.generate import generate
from jackdaw.models.bigram import BigramLanguageModel
from jackdaw.utils.config import apply_overrides
from jackdaw.utils.seed import make_generator


@pytest.fixture
def model():
    return BigramLanguageModel(12, init_std=1.0, generator=make_generator(0))


def test_generation_length_and_prompt_preserved(model):
    out = generate(model, [1, 2, 3], max_new_tokens=20, seed=0)
    assert len(out) == 23 and out[:3] == [1, 2, 3]
    assert all(0 <= t < 12 for t in out)


def test_seeded_sampling_is_deterministic(model):
    assert generate(model, [1], 50, seed=7) == generate(model, [1], 50, seed=7)
    assert generate(model, [1], 50, seed=7) != generate(model, [1], 50, seed=8)


def test_greedy_follows_argmax(model):
    out = generate(model, [4], 5, greedy=True)
    for a, b in zip(out, out[1:]):
        assert b == model.logit_table[a].argmax().item()


def test_top_k_restricts_choices(model):
    allowed = set(torch.topk(model.logit_table[5], 2).indices.tolist())
    for seed in range(30):
        assert generate(model, [5], 1, top_k=2, seed=seed)[1] in allowed


def test_low_temperature_approaches_greedy(model):
    assert generate(model, [3], 30, temperature=1e-4, seed=1) == generate(model, [3], 30, greedy=True)


def test_invalid_arguments(model):
    with pytest.raises(ValueError):
        generate(model, [], 5)
    with pytest.raises(ValueError):
        generate(model, [1], 5, temperature=0.0)
    with pytest.raises(ValueError):
        generate(model, [1], 5, top_p=0.0)
    with pytest.raises(ValueError):
        generate(model, [1], 5, top_p=1.2)
    with pytest.raises(ValueError):
        generate(model, [1], 5, repetition_penalty=0.9)


def test_top_p_restricts_choices():
    class FixedModel(torch.nn.Module):
        context_length = 4

        def forward(self, idx, targets=None):
            # Logits give probs ~ [0.70, 0.20, 0.08, 0.02] at temperature=1.0
            logits = torch.tensor([[[2.0, 0.75, -0.17, -1.55]]]).expand(idx.shape[0], idx.shape[1], 4)
            return logits, None

    m = FixedModel()
    # With top_p=0.85, only tokens {0, 1} (cumprob ~ 0.90 >= 0.85) should ever be sampled.
    seen = {generate(m, [0], 1, top_p=0.85, seed=s)[1] for s in range(40)}
    assert seen.issubset({0, 1})
    assert 0 in seen and 1 in seen


def test_repetition_penalty_discourages_seen_tokens():
    class LoopingModel(torch.nn.Module):
        context_length = 4

        def forward(self, idx, targets=None):
            # Token 1 has positive logit 2.0, token 2 has 1.2, token 0 has -1.0
            logits = torch.tensor([[[ -1.0, 2.0, 1.2, 0.0 ]]]).expand(idx.shape[0], idx.shape[1], 4)
            return logits, None

    m = LoopingModel()
    # Without penalty, greedy from [1] picks 1 forever
    assert generate(m, [1], 3, greedy=True) == [1, 1, 1, 1]
    # With repetition_penalty=2.0, token 1's logit becomes 2.0 / 2.0 = 1.0 < 1.2, so token 2 wins!
    assert generate(m, [1], 1, greedy=True, repetition_penalty=2.0) == [1, 2]


def test_eos_id_stops_generation_early():
    class EosModel(torch.nn.Module):
        context_length = 8

        def forward(self, idx, targets=None):
            logits = torch.full((idx.shape[0], idx.shape[1], 5), -10.0)
            # Always predict token 2, except after token 2 predict EOS (4)
            for t in range(idx.shape[1]):
                next_tok = 4 if idx[0, t].item() == 2 else 2
                logits[0, t, next_tok] = 10.0
            return logits, None

    m = EosModel()
    out = generate(m, [1], max_new_tokens=20, greedy=True, eos_id=4)
    assert out == [1, 2, 4]


def test_config_defaults_and_cli_defaults():
    from pathlib import Path
    from jackdaw.utils.config import load_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "transformer.yaml")
    assert cfg["generation"]["temperature"] == 0.7
    assert cfg["generation"]["top_k"] == 20
    assert cfg["generation"]["top_p"] == 1.0
    assert cfg["generation"]["repetition_penalty"] == 1.0


def test_config_overrides_parse_types_and_reject_typos():
    cfg = {"training": {"max_steps": 10, "grad_clip": 1.0}, "optimizer": {"lr": 0.1}}
    out = apply_overrides(cfg, ["training.max_steps=500", "optimizer.lr=3e-4", "training.grad_clip=null"])
    assert out["training"]["max_steps"] == 500 and out["optimizer"]["lr"] == 3e-4
    assert out["training"]["grad_clip"] is None
    assert cfg["training"]["max_steps"] == 10  # original untouched
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["training.max_stpes=5"])


def test_resource_reporting():
    from jackdaw.utils.resources import estimate_training_memory, process_memory_mb

    mb = process_memory_mb()
    assert mb is not None and 10 < mb < 16_000
    est = estimate_training_memory(BigramLanguageModel(10), 2, 3, 10, "adamw")
    assert est["optimizer_state_mb"] == 2 * est["parameters_mb"]


def test_yaml_file_scientific_notation_becomes_float(tmp_path):
    from jackdaw.utils.config import load_config

    path = tmp_path / "c.yaml"
    path.write_text("optimizer:\n  lr: 3e-4\n  name: adamw\n  steps: 10\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["optimizer"] == {"lr": 3e-4, "name": "adamw", "steps": 10}
