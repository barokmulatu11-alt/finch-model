"""One complete, reproducible experiment: config -> data -> tokenizer -> model -> training -> report.

Shared by scripts/train_bigram.py and scripts/train_transformer.py, so every model
goes through exactly the same data handling, training loop, evaluation,
provenance checks and reporting.

Outputs
    <checkpoint_dir>/latest.pt, best.pt     full training state
    <experiment_dir>/config.yaml            exact config used
    <experiment_dir>/tokenizer.json         the tokenizer used
    <experiment_dir>/train.log              human-readable log
    <experiment_dir>/metrics.jsonl          one JSON record per evaluation
    <experiment_dir>/loss_curve.png         train / validation loss and LR
    <experiment_dir>/samples.txt            generated text
    <experiment_dir>/summary.json           final numbers + verification results
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from jackdaw.chat.format import ChatFormat
from jackdaw.evaluation.metrics import bits_per_token, count_bigram_cross_entropy, perplexity
from jackdaw.evaluation.plots import plot_loss_curves
from jackdaw.evaluation.provenance import (
    file_sha256,
    parameter_change,
    parameter_fingerprint,
    parameter_stats,
    rebuild_initial_model,
    verify_chain,
)
from jackdaw.generation.generate import generate
from jackdaw.models import build_model
from jackdaw.tokenizer import build_tokenizer
from jackdaw.training.checkpoint import load_checkpoint
from jackdaw.training.data_sources import build_data
from jackdaw.training.optimizer import build_optimizer
from jackdaw.training.trainer import Trainer
from jackdaw.utils.config import load_config, save_config
from jackdaw.utils.logging import MetricsLogger, get_logger
from jackdaw.utils.resources import count_parameters, estimate_training_memory, process_memory_mb
from jackdaw.utils.seed import make_generator, set_seed


def run_experiment(config_path: str | Path, overrides: list[str], resume: bool, root: Path) -> int:
    cfg = load_config(config_path, overrides)
    tcfg = cfg["training"]
    exp_dir = root / cfg["paths"]["experiment_dir"]
    ckpt_dir = root / cfg["paths"]["checkpoint_dir"]
    if not resume and (exp_dir / "metrics.jsonl").exists():
        (exp_dir / "metrics.jsonl").unlink()  # fresh run: start a fresh metrics file
    logger = get_logger("jackdaw", exp_dir / "train.log")
    metrics = MetricsLogger(exp_dir / "metrics.jsonl")
    save_config(cfg, exp_dir / "config.yaml")

    set_seed(cfg["seed"])
    torch.set_num_threads(tcfg.get("num_threads", 4))
    req_device = str(tcfg.get("device", "cpu")).lower()
    if req_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif req_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("training.device='cuda' requested, but CUDA is not available")
        device = torch.device("cuda")
    elif req_device == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported training.device {req_device!r}; expected 'cpu', 'cuda', or 'auto'")
    model_ctx = cfg["model"].get("context_length")
    if model_ctx is not None and tcfg["context_length"] > model_ctx:
        raise ValueError(f"training.context_length {tcfg['context_length']} exceeds model.context_length {model_ctx}")

    # ---- data + tokenizer (tokenizer is fitted on the TRAINING split only) ----
    data_format = cfg["data"].get("format", "text")
    data_info: dict = {"kind": data_format}
    if data_format == "text":
        train_text = (root / cfg["data"]["train_path"]).read_text(encoding="utf-8")
        val_text = (root / cfg["data"]["val_path"]).read_text(encoding="utf-8")
        tok_path = cfg["tokenizer"].get("path")
        tokenizer = build_tokenizer(cfg["tokenizer"], train_text, root / tok_path if tok_path else None, log=logger.info)
        train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
        val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
        val_stats = tokenizer.stats(val_text)
        # Loss is per TOKEN. To compare tokenizers fairly, convert to bits per CHARACTER:
        # total bits = loss / ln 2 * n_tokens, spread over n_chars.
        tokens_per_char = len(val_data) / len(val_text)
        train_token_count = len(train_data)
        logger.info(f"tokenizer {cfg['tokenizer']['type']} | vocab size {tokenizer.vocab_size} | "
                    f"train tokens {len(train_data):,} | val tokens {len(val_data):,} | "
                    f"val chars/token {val_stats['chars_per_token']:.3f} | val <unk> rate {val_stats['unk_rate']:.5f}")
    else:  # tokens / chat: pre-fitted, checksum-pinned tokenizer (training/data_sources.py)
        bundle = build_data(cfg, root, log=logger.info)
        tokenizer, train_data, val_data, data_info = bundle.tokenizer, bundle.train, bundle.val, bundle.info
        if data_format in ("tokens", "jsonl"):
            tokens_per_char = data_info["val_tokens"] / data_info["val_chars"]
            train_token_count = data_info["train_tokens"]
        else:  # chat: the masked loss covers assistant tokens only; bits/char is reported by evaluate_chat.py
            tokens_per_char = None
            train_token_count = len(train_data) * tcfg["context_length"]
    tokenizer.save(exp_dir / "tokenizer.json")

    # ---- model: random initialisation from a seeded generator ----
    if cfg.get("init_from") and cfg.get("paths", {}).get("resume_from"):
        raise ValueError("Cannot specify both init_from and paths.resume_from in the same config")
    model = build_model(cfg["model"], tokenizer.vocab_size, generator=make_generator(cfg["seed"]))
    random_init_fp = parameter_fingerprint(model)
    provenance = {
        "init_method": f"{cfg['model']['type']}: normal(mean=0, std={cfg['model'].get('init_std', 0.02)}) "
                       f"for weight matrices; see model docstring",
        "init_seed": cfg["seed"],
        "init_fingerprint": random_init_fp,
        "init_stats": parameter_stats(model),
        "pretrained_weights_loaded": False,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if cfg.get("init_from"):  # continue from an earlier JACKDAW checkpoint (e.g. chat stage <- pretraining)
        parent_rel = cfg["init_from"]["checkpoint"]
        parent = load_checkpoint(root / parent_rel)
        if parent["tokenizer"] != tokenizer.to_dict():
            raise ValueError(f"init_from {parent_rel}: tokenizer differs from this run's tokenizer")
        shape_keys = ("type", "d_model", "n_heads", "n_layers", "context_length", "d_ff", "tie_weights")
        mismatch = {k: (parent["config"]["model"].get(k), cfg["model"].get(k)) for k in shape_keys
                    if parent["config"]["model"].get(k) != cfg["model"].get(k)}
        if mismatch:
            raise ValueError(f"init_from {parent_rel}: architecture differs {mismatch}")
        model.load_state_dict(parent["model_state"])
        provenance = {
            "init_method": "init_from: weights of an earlier Jackdaw checkpoint (see parent_provenance)",
            "parent_checkpoint": parent_rel,
            "parent_sha256": file_sha256(root / parent_rel),
            "parent_step": parent["trainer_state"]["step"],
            "parent_provenance": parent["provenance"],
            "init_fingerprint": parameter_fingerprint(model),
            "pretrained_weights_loaded": False,  # no external weights: the parent chain ends in Jackdaw's random init
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        logger.info(f"initialised from {parent_rel} (step {parent['trainer_state']['step']})")
    model = model.to(device)
    optimizer = build_optimizer(model, cfg["optimizer"])
    n_params = count_parameters(model)
    extra = model.activation_numbers(tcfg["batch_size"], tcfg["context_length"]) \
        if hasattr(model, "activation_numbers") else 0
    mem = estimate_training_memory(model, tcfg["batch_size"], tcfg["context_length"],
                                   tokenizer.vocab_size, cfg["optimizer"]["type"], extra)
    logger.info(f"model {cfg['model']['type']} | parameters {n_params:,} | "
                f"estimated training memory {mem['estimated_total_mb']:.1f} MB | "
                f"expected initial loss ln(V) = {math.log(tokenizer.vocab_size):.4f}")
    if hasattr(model, "parameter_breakdown"):
        logger.info("parameters by component: " + ", ".join(f"{k} {v:,}" for k, v in model.parameter_breakdown().items()))

    trainer = Trainer(model, optimizer, train_data, val_data, cfg, tokenizer.to_dict(), provenance,
                      logger, metrics, ckpt_dir)
    resumed_from_checkpoint: str | None = None
    resumed_from_step = 0
    if resume:
        latest_payload = load_checkpoint(ckpt_dir / "latest.pt")
        trainer.resume(latest_payload)
        resumed_from_checkpoint = trainer.provenance.get("parent_checkpoint") or str(ckpt_dir / "latest.pt")
        resumed_from_step = int(trainer.state["step"])
        if resumed_from_step > 0 and parameter_fingerprint(model) == random_init_fp:
            raise RuntimeError("Resumed checkpoint fingerprint unexpectedly matches fresh random initialization")
        logger.info(f"resumed from step {trainer.state['step']}")
    elif cfg.get("paths", {}).get("resume_from"):
        resume_from_rel = str(cfg["paths"]["resume_from"])
        resume_from_path = Path(resume_from_rel)
        if not resume_from_path.is_absolute():
            resume_from_path = root / resume_from_path
        if not resume_from_path.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {resume_from_path}")
        parent = load_checkpoint(resume_from_path)
        required_keys = ("model_state", "optimizer_state", "trainer_state", "rng_state", "tokenizer", "config", "provenance")
        missing_keys = [k for k in required_keys if k not in parent]
        if missing_keys:
            raise ValueError(f"resume_from {resume_from_rel}: missing required full-state keys: {missing_keys}")
        if parent["tokenizer"] != tokenizer.to_dict():
            raise ValueError(f"resume_from {resume_from_rel}: tokenizer differs from this run's tokenizer")
        shape_keys = ("type", "d_model", "n_heads", "n_layers", "context_length", "d_ff", "tie_weights")
        mismatch = {k: (parent["config"]["model"].get(k), cfg["model"].get(k)) for k in shape_keys
                    if parent["config"]["model"].get(k) != cfg["model"].get(k)}
        if mismatch:
            raise ValueError(f"resume_from {resume_from_rel}: architecture differs {mismatch}")
        parent_step = int(parent["trainer_state"].get("step", -1))
        if parent_step <= 0:
            raise ValueError(f"resume_from {resume_from_rel}: expected checkpoint step > 0, got {parent_step}")
        if parent_step >= tcfg["max_steps"]:
            raise ValueError(
                f"resume_from {resume_from_rel}: checkpoint step {parent_step} >= max_steps {tcfg['max_steps']}"
            )
        ref_model = build_model(cfg["model"], tokenizer.vocab_size)
        ref_model.load_state_dict(parent["model_state"])
        if count_parameters(ref_model) != n_params:
            raise ValueError(
                f"resume_from {resume_from_rel}: parameter count {count_parameters(ref_model)} != {n_params}"
            )
        expected_fp = parameter_fingerprint(ref_model)
        del ref_model

        trainer.resume(parent)
        actual_fp = parameter_fingerprint(model)
        if actual_fp != expected_fp:
            raise RuntimeError(
                f"resume_from {resume_from_rel}: loaded model fingerprint {actual_fp} != checkpoint {expected_fp}"
            )
        if actual_fp == random_init_fp:
            raise RuntimeError(
                f"resume_from {resume_from_rel}: model fingerprint still matches random init ({random_init_fp})"
            )
        if trainer.state["step"] != parent_step:
            raise RuntimeError(f"resume_from {resume_from_rel}: trainer step {trainer.state['step']} != {parent_step}")
        if len(optimizer.state) == 0:
            raise RuntimeError(f"resume_from {resume_from_rel}: optimizer state was not restored")

        trainer.provenance = {
            "init_method": "resume_from: full state continuation from an earlier Jackdaw checkpoint (see parent_provenance)",
            "parent_checkpoint": resume_from_rel,
            "parent_sha256": file_sha256(resume_from_path),
            "parent_step": parent_step,
            "parent_provenance": parent["provenance"],
            "init_fingerprint": actual_fp,
            "pretrained_weights_loaded": False,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for rec in trainer.state.get("history", []):
            metrics.log(rec)
        if not (ckpt_dir / "best.pt").exists():
            trainer.save("best.pt")
        resumed_from_checkpoint = resume_from_rel
        resumed_from_step = parent_step
        logger.info(f"resumed full state from {resume_from_rel} at step {parent_step} (fingerprint {actual_fp[:12]}...)")

    reason = trainer.train()
    logger.info(f"training {reason} at step {trainer.state['step']} after {trainer.state['train_seconds']:.1f}s")
    if reason == "interrupted":
        return 130

    # ---- results (from the best checkpoint) ----
    history = trainer.state["history"]
    best = load_checkpoint(ckpt_dir / "best.pt")
    model.load_state_dict(best["model_state"])
    model.eval()
    final = trainer.estimate_loss()
    reference = (count_bigram_cross_entropy(train_data, val_data, tokenizer.vocab_size)
                 if data_format == "text" else None)  # the counting reference only makes sense for plain token streams
    plot_loss_curves(history, exp_dir / "loss_curve.png", f"Jackdaw {cfg['model']['type']}: {cfg['experiment_name']}",
                     reference_loss=reference,
                     reference_label=f"count-based bigram, add-0.1 smoothing (val) {reference:.3f}" if reference else "")

    # Provenance: rebuild the starting weights (seeded init, or the parent checkpoint) and compare.
    chain = verify_chain(best, root)
    init_reproduced = all(r["ok"] for r in chain)
    rebuilt = rebuild_initial_model(best, root)
    change = parameter_change(rebuilt, model)
    numels = dict((n, p.numel()) for n, p in model.named_parameters())
    fraction_changed = sum(c["fraction_changed"] * numels[n] for n, c in change.items()) / n_params

    gcfg = cfg.get("generation")
    if not isinstance(gcfg, dict):
        raise ValueError(
            "Missing required 'generation' configuration section in experiment config "
            "(expected keys: max_new_tokens, temperature, top_k, seed, and prompt for text format)."
        )
    required_gen_keys = ["max_new_tokens", "temperature", "top_k", "seed"]
    if data_format != "chat":
        required_gen_keys.append("prompt")
    missing_gen_keys = [k for k in required_gen_keys if k not in gcfg]
    if missing_gen_keys:
        raise ValueError(
            f"Missing required keys in 'generation' configuration: {', '.join(missing_gen_keys)}"
        )
    samples = {}
    if data_format == "chat":
        fmt = ChatFormat(tokenizer)
        system = data_info.get("system_prompt")
        for prompt in gcfg.get("chat_prompts", ["Hi!"]):
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            p = fmt.build_prompt(messages, tcfg["context_length"] - gcfg["max_new_tokens"])
            for label, m in (("trained", model), ("starting weights", rebuilt.eval())):
                out = generate(m, p.ids, gcfg["max_new_tokens"], gcfg["temperature"], gcfg["top_k"],
                               seed=gcfg["seed"], eos_id=fmt.end_id)
                samples[f"{label} | user: {prompt!r}"] = fmt.decode_reply(out[len(p.ids):])
    else:
        prompt_ids = tokenizer.encode(gcfg["prompt"])
        for label, kwargs in (
            (f"sampled (temperature={gcfg['temperature']}, top_k={gcfg['top_k']}, seed={gcfg['seed']})",
             dict(temperature=gcfg["temperature"], top_k=gcfg["top_k"], seed=gcfg["seed"])),
            (f"sampled (temperature=0.8, top_k=40, seed={gcfg['seed']})", dict(temperature=0.8, top_k=40, seed=gcfg["seed"])),
            ("greedy (argmax)", dict(greedy=True)),
        ):
            samples[label] = tokenizer.decode(generate(model, prompt_ids, gcfg["max_new_tokens"], **kwargs))
        samples["starting weights, same seed (for comparison)"] = tokenizer.decode(
            generate(rebuilt.eval(), prompt_ids, min(100, gcfg["max_new_tokens"]), gcfg["temperature"], seed=gcfg["seed"]))
    with open(exp_dir / "samples.txt", "w", encoding="utf-8") as f:
        for label, text in samples.items():
            f.write(f"=== {label} ===\n{text}\n\n")

    summary = {
        "experiment": cfg["experiment_name"],
        "model_type": cfg["model"]["type"],
        "stop_reason": reason,
        "steps": trainer.state["step"],
        "best_step": min(history, key=lambda h: h["val_loss"])["step"],
        "tokens_seen": trainer.state["tokens_seen"],
        "epochs_over_train_tokens": trainer.state["tokens_seen"] / train_token_count,
        "data": data_info,
        "train_seconds": round(trainer.state["train_seconds"], 2),
        "parameters": n_params,
        "parameter_breakdown": model.parameter_breakdown() if hasattr(model, "parameter_breakdown") else None,
        "vocab_size": tokenizer.vocab_size,
        "initial_loss": {"train": history[0]["train_loss"], "val": history[0]["val_loss"],
                         "expected_ln_V": math.log(tokenizer.vocab_size)},
        "best_checkpoint_loss": final,
        "best_val_perplexity": perplexity(final["val"]),
        "best_val_bits_per_token": bits_per_token(final["val"]),
        "best_val_bits_per_char": bits_per_token(final["val"]) * tokens_per_char if tokens_per_char else None,
        "val_chars_per_token": 1 / tokens_per_char if tokens_per_char else None,
        "count_bigram_reference_val_loss": reference,
        "count_bigram_reference_bits_per_char": bits_per_token(reference) * tokens_per_char if reference else None,
        "verification": {
            "initial_weights_reproduced_from_seed": init_reproduced,
            "provenance_chain": chain,
            "pretrained_weights_loaded": False,
            "resumed_from_checkpoint": resumed_from_checkpoint,
            "resumed_from_step": resumed_from_step,
            "fraction_of_parameters_changed": fraction_changed,
            "parameter_change": change,
            "loss_decreased": final["val"] < history[0]["val_loss"],
        },
        "estimated_memory_mb": mem,
        "process_memory_mb": process_memory_mb(),
        "peak_process_memory_mb": process_memory_mb(peak=True),
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    bpc = summary["best_val_bits_per_char"]
    logger.info(f"best val loss {final['val']:.4f} at step {summary['best_step']} "
                + (f"(count-based bigram reference {reference:.4f}) " if reference else "")
                + f"| perplexity {perplexity(final['val']):.2f} | "
                + (f"{bpc:.3f} bits/char | " if bpc else "")
                + f"provenance verified: {init_reproduced} | "
                f"parameters changed: {fraction_changed:.1%} | process memory {summary['process_memory_mb'] or float('nan'):.0f} MB")
    return 0
