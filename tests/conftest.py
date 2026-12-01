import pytest
import torch

from jackdaw.tokenizer import CharTokenizer

SAMPLE_TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of a good "
    "fortune, must be in want of a wife.\n\nHowever little known the feelings or views of "
    "such a man may be on his first entering a neighbourhood, this truth is so well fixed."
)


@pytest.fixture
def sample_text() -> str:
    return SAMPLE_TEXT


@pytest.fixture
def tokenizer() -> CharTokenizer:
    return CharTokenizer.train(SAMPLE_TEXT)


@pytest.fixture
def token_data(tokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(SAMPLE_TEXT * 4), dtype=torch.long)


@pytest.fixture
def tiny_config(tmp_path) -> dict:
    return {
        "experiment_name": "test",
        "seed": 123,
        "model": {"type": "bigram", "init_std": 0.02},
        "training": {
            "batch_size": 8, "context_length": 16, "max_steps": 40, "log_interval": 1000,
            "eval_interval": 20, "eval_iters": 2, "checkpoint_interval": 20, "grad_clip": 1.0,
            "early_stopping": {"enabled": False, "patience": 3, "min_delta": 0.0},
        },
        "optimizer": {"type": "adamw", "lr": 0.05, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
        "lr_schedule": {"type": "constant", "warmup_steps": 0},
        "paths": {"checkpoint_dir": str(tmp_path / "ckpt")},
    }
