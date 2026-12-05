"""Automated tests for full-state continuation via paths.resume_from."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jackdaw.evaluation.provenance import parameter_fingerprint, verify_chain
from jackdaw.models import build_model
from jackdaw.training.checkpoint import load_checkpoint, save_checkpoint
from jackdaw.training.experiment import run_experiment
from jackdaw.training.optimizer import learning_rate_at
from jackdaw.utils.seed import make_generator


SAMPLE_CORPUS = (
    "Once upon a time in a quiet valley there lived a curious small bird that counted stars every night. "
    "Each morning it flew across the river to gather seeds and listen to stories by the old oak tree.\n"
) * 30


def _base_cfg() -> dict:
    return {
        "experiment_name": "resume_test",
        "seed": 42,
        "data": {"train_path": "data/train.txt", "val_path": "data/val.txt"},
        "tokenizer": {"type": "bpe", "vocab_size": 280, "special_tokens": ["<eos>"], "path": "tok/bpe.json"},
        "model": {
            "type": "transformer",
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 2,
            "context_length": 16,
            "d_ff": 64,
            "dropout": 0.0,
            "tie_weights": True,
            "init_std": 0.02,
        },
        "training": {
            "device": "cpu",
            "precision": "fp32",
            "num_threads": 2,
            "batch_size": 4,
            "context_length": 16,
            "max_steps": 30,
            "log_interval": 10,
            "eval_interval": 10,
            "eval_iters": 2,
            "checkpoint_interval": 10,
            "grad_clip": 1.0,
            "early_stopping": {"enabled": False, "patience": 3, "min_delta": 0.0},
        },
        "optimizer": {"type": "adamw", "lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.01},
        "lr_schedule": {"type": "cosine", "warmup_steps": 5, "min_lr": 1e-4},
        "generation": {"prompt": "Once", "max_new_tokens": 8, "temperature": 0.8, "top_k": 20, "seed": 7},
        "paths": {"checkpoint_dir": "ckpt_straight", "experiment_dir": "exp_straight"},
    }


class TestFullStateResume(unittest.TestCase):
    def _prepare_workspace(self, tmp_dir: Path) -> None:
        (tmp_dir / "data").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "data" / "train.txt").write_text(SAMPLE_CORPUS, encoding="utf-8")
        (tmp_dir / "data" / "val.txt").write_text(SAMPLE_CORPUS[:2000], encoding="utf-8")

    def test_paths_resume_from_matches_uninterrupted_run_and_records_provenance(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self._prepare_workspace(root)

            # 1. Uninterrupted 30-step reference run
            straight_cfg = _base_cfg()
            straight_path = root / "straight.yaml"
            straight_path.write_text(yaml.safe_dump(straight_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(straight_path, [], False, root), 0)

            # 2. Stop after step 10 under the same 30-step LR schedule
            part1_cfg = _base_cfg()
            part1_cfg["experiment_name"] = "part1"
            part1_cfg["training"]["stop_after_step"] = 10
            part1_cfg["paths"] = {"checkpoint_dir": "ckpt_part1", "experiment_dir": "exp_part1"}
            part1_path = root / "part1.yaml"
            part1_path.write_text(yaml.safe_dump(part1_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(part1_path, [], False, root), 0)

            p1_ckpt = load_checkpoint(root / "ckpt_part1" / "latest.pt")
            self.assertEqual(p1_ckpt["trainer_state"]["step"], 10)

            # Scramble global RNG before launching part 2 via paths.resume_from
            torch.manual_seed(99999)

            # 3. Fresh output directory resuming full state via paths.resume_from (steps 10 -> 30)
            part2_cfg = _base_cfg()
            part2_cfg["experiment_name"] = "part2"
            part2_cfg["paths"] = {
                "resume_from": "ckpt_part1/latest.pt",
                "checkpoint_dir": "ckpt_part2",
                "experiment_dir": "exp_part2",
            }
            part2_path = root / "part2.yaml"
            part2_path.write_text(yaml.safe_dump(part2_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(part2_path, [], False, root), 0)

            straight_latest = load_checkpoint(root / "ckpt_straight" / "latest.pt")
            resumed_latest = load_checkpoint(root / "ckpt_part2" / "latest.pt")

            # Exact final global step (10 + 20 additional = 30, NOT 40)
            self.assertEqual(resumed_latest["trainer_state"]["step"], 30)
            self.assertEqual(
                resumed_latest["trainer_state"]["tokens_seen"],
                straight_latest["trainer_state"]["tokens_seen"],
            )

            # Exact model weights and optimizer moments (proves model, optimizer, schedule, and RNG restored)
            for k in straight_latest["model_state"]:
                self.assertTrue(
                    torch.allclose(
                        resumed_latest["model_state"][k],
                        straight_latest["model_state"][k],
                        atol=1e-6,
                    ),
                    f"Parameter mismatch on {k}",
                )
            for p_idx in straight_latest["optimizer_state"]["state"]:
                s_opt = straight_latest["optimizer_state"]["state"][p_idx]
                r_opt = resumed_latest["optimizer_state"]["state"][p_idx]
                self.assertEqual(r_opt["step"], 30)
                self.assertTrue(torch.allclose(r_opt["m"], s_opt["m"], atol=1e-6))
                self.assertTrue(torch.allclose(r_opt["v"], s_opt["v"], atol=1e-6))

            # Provenance chain & summary verification
            summary = json.loads((root / "exp_part2" / "summary.json").read_text(encoding="utf-8"))
            ver = summary["verification"]
            self.assertTrue(ver["initial_weights_reproduced_from_seed"])
            self.assertEqual(ver["resumed_from_checkpoint"], "ckpt_part1/latest.pt")
            self.assertEqual(ver["resumed_from_step"], 10)
            self.assertEqual(len(ver["provenance_chain"]), 2)
            self.assertTrue(all(link["ok"] for link in ver["provenance_chain"]))
            self.assertIn("weights of parent ckpt_part1/latest.pt", ver["provenance_chain"][0]["detail"])

    def test_weight_decay_override_and_interrupted_auto_resume_preserve_chain(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self._prepare_workspace(root)

            # Stage 1: 10 steps with weight_decay=0.01
            p1_cfg = _base_cfg()
            p1_cfg["training"]["max_steps"] = 10
            p1_cfg["paths"] = {"checkpoint_dir": "ckpt_1k", "experiment_dir": "exp_1k"}
            p1_path = root / "p1.yaml"
            p1_path.write_text(yaml.safe_dump(p1_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(p1_path, [], False, root), 0)

            # Stage 2a: resume_from with weight_decay=0.1, stop midway at step 20
            p2_cfg = _base_cfg()
            p2_cfg["optimizer"]["weight_decay"] = 0.1
            p2_cfg["training"]["max_steps"] = 30
            p2_cfg["training"]["stop_after_step"] = 20
            p2_cfg["paths"] = {
                "resume_from": "ckpt_1k/best.pt",
                "checkpoint_dir": "ckpt_10k",
                "experiment_dir": "exp_10k",
            }
            p2_path = root / "p2.yaml"
            p2_path.write_text(yaml.safe_dump(p2_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(p2_path, [], False, root), 0)

            mid_ckpt = load_checkpoint(root / "ckpt_10k" / "latest.pt")
            self.assertEqual(mid_ckpt["trainer_state"]["step"], 20)
            # Group 0 (2D weights) gets updated weight_decay=0.1; group 1 (1D biases/LN) stays 0.0
            self.assertAlmostEqual(mid_ckpt["optimizer_state"]["param_groups"][0]["weight_decay"], 0.1)
            self.assertAlmostEqual(mid_ckpt["optimizer_state"]["param_groups"][1]["weight_decay"], 0.0)
            # LR at step 19 (last step before 20) followed cosine schedule without restarting warmup
            expected_lr_19 = learning_rate_at(19, 1e-3, p2_cfg["lr_schedule"], 30)
            self.assertAlmostEqual(mid_ckpt["optimizer_state"]["param_groups"][0]["lr"], expected_lr_19)

            # Stage 2b: resume=True from ckpt_10k/latest.pt finishes at step 30 and keeps 2-link provenance
            del p2_cfg["training"]["stop_after_step"]
            p2_path.write_text(yaml.safe_dump(p2_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(p2_path, [], True, root), 0)

            final_best = load_checkpoint(root / "ckpt_10k" / "best.pt")
            final_latest = load_checkpoint(root / "ckpt_10k" / "latest.pt")
            self.assertEqual(final_latest["trainer_state"]["step"], 30)
            chain = verify_chain(final_best, root)
            self.assertEqual(len(chain), 2)
            self.assertTrue(all(r["ok"] for r in chain))

    def test_guards_reject_missing_checkpoint_or_random_init_substitution(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self._prepare_workspace(root)

            # Missing checkpoint must raise FileNotFoundError, never fall back to random init
            missing_cfg = _base_cfg()
            missing_cfg["paths"] = {
                "resume_from": "does_not_exist/best.pt",
                "checkpoint_dir": "ckpt_missing",
                "experiment_dir": "exp_missing",
            }
            missing_path = root / "missing.yaml"
            missing_path.write_text(yaml.safe_dump(missing_cfg), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                run_experiment(missing_path, [], False, root)

            # Build a real checkpoint first so tokenizer exists, then forge untrained random-init weights at step 10
            p1_cfg = _base_cfg()
            p1_cfg["training"]["max_steps"] = 10
            p1_cfg["paths"] = {"checkpoint_dir": "ckpt_p1", "experiment_dir": "exp_p1"}
            p1_path = root / "p1.yaml"
            p1_path.write_text(yaml.safe_dump(p1_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(p1_path, [], False, root), 0)

            forged = load_checkpoint(root / "ckpt_p1" / "latest.pt")
            untrained = build_model(p1_cfg["model"], 280, generator=make_generator(p1_cfg["seed"]))
            forged["model_state"] = untrained.state_dict()
            forged_path = root / "ckpt_p1" / "forged_random.pt"
            save_checkpoint(forged_path, {k: v for k, v in forged.items() if k != "format"})

            bad_cfg = copy.deepcopy(p1_cfg)
            bad_cfg["training"]["max_steps"] = 20
            bad_cfg["paths"] = {
                "resume_from": "ckpt_p1/forged_random.pt",
                "checkpoint_dir": "ckpt_bad",
                "experiment_dir": "exp_bad",
            }
            bad_path = root / "bad.yaml"
            bad_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_experiment(bad_path, [], False, root)

            # Architecture mismatch must raise ValueError
            arch_cfg = copy.deepcopy(p1_cfg)
            arch_cfg["model"]["n_layers"] = 4
            arch_cfg["training"]["max_steps"] = 20
            arch_cfg["paths"] = {
                "resume_from": "ckpt_p1/latest.pt",
                "checkpoint_dir": "ckpt_arch",
                "experiment_dir": "exp_arch",
            }
            arch_path = root / "arch.yaml"
            arch_path.write_text(yaml.safe_dump(arch_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_experiment(arch_path, [], False, root)

    def test_auto_resume_guard_rejects_stale_or_unrelated_checkpoint(self):
        import sys
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from run_finch_6m_base_10k_repro import validate_checkpoint

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            self._prepare_workspace(root)

            # Create a scratch-run checkpoint (no parent_checkpoint) at step 10
            scratch_cfg = _base_cfg()
            scratch_cfg["training"]["max_steps"] = 10
            scratch_cfg["paths"] = {"checkpoint_dir": "ckpt_scratch", "experiment_dir": "exp_scratch"}
            scratch_path = root / "scratch.yaml"
            scratch_path.write_text(yaml.safe_dump(scratch_cfg), encoding="utf-8")
            self.assertEqual(run_experiment(scratch_path, [], False, root), 0)

            with self.assertRaises(ValueError):
                validate_checkpoint(
                    root / "ckpt_scratch" / "latest.pt",
                    expected_min_step=10,
                    require_full_state=True,
                    expected_parent_checkpoint="ckpt_1k/best.pt",
                    expected_parent_step=10,
                )


if __name__ == "__main__":
    unittest.main()
