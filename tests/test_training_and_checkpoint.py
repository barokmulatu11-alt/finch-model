import copy
import logging

import torch

from jackdaw.models import build_model
from jackdaw.training.checkpoint import load_checkpoint, load_trained_model, save_checkpoint
from jackdaw.training.optimizer import build_optimizer
from jackdaw.training.trainer import Trainer, clip_gradients
from jackdaw.utils.logging import MetricsLogger
from jackdaw.utils.seed import make_generator, set_seed


def make_trainer(cfg, tokenizer, data, tmp_path, name="run"):
    set_seed(cfg["seed"])
    model = build_model(cfg["model"], tokenizer.vocab_size, generator=make_generator(cfg["seed"]))
    opt = build_optimizer(model, cfg["optimizer"])
    logger = logging.getLogger(f"test-{name}")
    metrics = MetricsLogger(tmp_path / f"{name}.jsonl")
    return Trainer(model, opt, data, data, cfg, tokenizer.to_dict(), {"init_seed": cfg["seed"]},
                   logger, metrics, tmp_path / name)


def test_training_reduces_loss_and_changes_weights(tiny_config, tokenizer, token_data, tmp_path):
    cfg = copy.deepcopy(tiny_config)
    cfg["training"]["max_steps"] = 150
    trainer = make_trainer(cfg, tokenizer, token_data, tmp_path)
    before = trainer.model.logit_table.detach().clone()
    assert trainer.train() == "completed"
    hist = trainer.state["history"]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"] - 1.0
    assert not torch.equal(before, trainer.model.logit_table.detach())
    assert trainer.state["tokens_seen"] == 150 * 8 * 16
    assert (tmp_path / "run" / "latest.pt").exists() and (tmp_path / "run" / "best.pt").exists()


def test_checkpoint_roundtrip(tmp_path):
    payload = {"model_state": {"w": torch.randn(3, 3)}, "trainer_state": {"step": 7}, "config": {"a": [1, None]}}
    save_checkpoint(tmp_path / "c.pt", payload)
    loaded = load_checkpoint(tmp_path / "c.pt")
    assert torch.equal(loaded["model_state"]["w"], payload["model_state"]["w"])
    assert loaded["trainer_state"]["step"] == 7
    assert not (tmp_path / "c.pt.tmp").exists()


def test_resume_reproduces_uninterrupted_training(tiny_config, tokenizer, token_data, tmp_path):
    """Train 40 steps straight vs. 20 steps + save + fresh process-like resume + 20 steps."""
    straight = make_trainer(tiny_config, tokenizer, token_data, tmp_path, "straight")
    straight.train()

    half_cfg = copy.deepcopy(tiny_config)
    half_cfg["training"]["max_steps"] = 20
    first = make_trainer(half_cfg, tokenizer, token_data, tmp_path, "split")
    first.train()

    torch.manual_seed(999)  # scramble global RNG: resume must restore it
    second = make_trainer(tiny_config, tokenizer, token_data, tmp_path, "split")
    second.resume(load_checkpoint(tmp_path / "split" / "latest.pt"))
    assert second.state["step"] == 20
    second.train()

    assert second.state["step"] == straight.state["step"] == 40
    assert torch.allclose(second.model.logit_table, straight.model.logit_table, atol=1e-7)


def test_load_trained_model_rebuilds_from_checkpoint(tiny_config, tokenizer, token_data, tmp_path):
    trainer = make_trainer(tiny_config, tokenizer, token_data, tmp_path)
    trainer.train()
    model, tok, payload = load_trained_model(tmp_path / "run" / "latest.pt")
    assert tok == tokenizer
    assert torch.equal(model.logit_table, trainer.model.logit_table)


def test_checkpoint_with_bpe_tokenizer(tiny_config, sample_text, tmp_path):
    from jackdaw.tokenizer import BPETokenizer

    bpe = BPETokenizer.train(sample_text * 3, vocab_size=280)
    data = torch.tensor(bpe.encode(sample_text * 4), dtype=torch.long)
    trainer = make_trainer(tiny_config, bpe, data, tmp_path)
    trainer.train()
    model, tok, _ = load_trained_model(tmp_path / "run" / "latest.pt")
    assert isinstance(tok, BPETokenizer) and tok == bpe
    assert model.vocab_size == bpe.vocab_size
    assert torch.equal(model.logit_table, trainer.model.logit_table)


def test_early_stopping_triggers(tiny_config, tokenizer, token_data, tmp_path):
    cfg = copy.deepcopy(tiny_config)
    cfg["optimizer"]["lr"] = 0.0  # no learning -> validation never improves
    cfg["training"].update(max_steps=1000, eval_interval=5,
                           early_stopping={"enabled": True, "patience": 2, "min_delta": 0.0})
    trainer = make_trainer(cfg, tokenizer, token_data, tmp_path)
    assert trainer.train() == "early_stopping"
    assert trainer.state["step"] == 10


def test_ctrl_c_saves_a_resumable_checkpoint(tiny_config, tokenizer, token_data, tmp_path):
    trainer = make_trainer(tiny_config, tokenizer, token_data, tmp_path)
    real_forward = trainer.model.forward
    calls = {"n": 0}

    def interrupting_forward(idx, targets=None):
        if targets is not None and trainer.model.training:
            calls["n"] += 1
            if calls["n"] == 13:
                raise KeyboardInterrupt
        return real_forward(idx, targets)

    trainer.model.forward = interrupting_forward
    assert trainer.train() == "interrupted"
    payload = load_checkpoint(tmp_path / "run" / "latest.pt")
    assert payload["trainer_state"]["step"] == 12
    assert torch.equal(payload["model_state"]["logit_table"], trainer.model.logit_table)


def test_gradient_clipping_limits_norm():
    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm 5
    norm = clip_gradients([p], max_norm=1.0)
    assert norm == 5.0
    assert abs(p.grad.norm().item() - 1.0) < 1e-5
    assert torch.allclose(p.grad / p.grad.norm(), torch.tensor([0.6, 0.8, 0.0, 0.0]))  # direction kept
