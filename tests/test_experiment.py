"""End-to-end: config file -> tokenizer -> Transformer -> training -> checkpoint -> report."""

import json

import yaml

from jackdaw.training.checkpoint import load_trained_model
from jackdaw.training.experiment import run_experiment


def test_run_experiment_end_to_end_transformer(tmp_path, sample_text):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.txt").write_text(sample_text * 20, encoding="utf-8")
    (tmp_path / "data" / "val.txt").write_text(sample_text[::-1] * 5, encoding="utf-8")
    cfg = {
        "experiment_name": "e2e", "seed": 1,
        "data": {"train_path": "data/train.txt", "val_path": "data/val.txt"},
        "tokenizer": {"type": "bpe", "vocab_size": 300, "special_tokens": ["<eos>"], "path": "tok/bpe.json"},
        "model": {"type": "transformer", "d_model": 32, "n_heads": 2, "n_layers": 2, "context_length": 16,
                  "dropout": 0.1, "tie_weights": True, "init_std": 0.02},
        "training": {"device": "cpu", "num_threads": 2, "batch_size": 4, "context_length": 16, "max_steps": 30,
                     "log_interval": 10, "eval_interval": 10, "eval_iters": 2, "checkpoint_interval": 10,
                     "grad_clip": 1.0, "early_stopping": {"enabled": False, "patience": 3, "min_delta": 0.0}},
        "optimizer": {"type": "adamw", "lr": 3e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
        "lr_schedule": {"type": "cosine", "warmup_steps": 5, "min_lr": 1e-4},
        "generation": {"prompt": "It", "max_new_tokens": 10, "temperature": 1.0, "top_k": None, "seed": 3},
        "paths": {"checkpoint_dir": "ckpt", "experiment_dir": "exp"},
    }
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert run_experiment(config_path, [], False, tmp_path) == 0
    summary = json.loads((tmp_path / "exp" / "summary.json").read_text(encoding="utf-8"))
    assert summary["verification"]["initial_weights_reproduced_from_seed"] is True
    assert summary["verification"]["fraction_of_parameters_changed"] > 0.99
    assert summary["best_checkpoint_loss"]["train"] < summary["initial_loss"]["train"]
    for name in ["loss_curve.png", "samples.txt", "metrics.jsonl", "train.log", "config.yaml", "tokenizer.json"]:
        assert (tmp_path / "exp" / name).exists(), name
    model, tok, _ = load_trained_model(tmp_path / "ckpt" / "best.pt")
    assert model.context_length == 16 and tok.vocab_size == 300

    # resume continues from the saved step
    assert run_experiment(config_path, ["training.max_steps=40"], True, tmp_path) == 0
    summary = json.loads((tmp_path / "exp" / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps"] == 40
