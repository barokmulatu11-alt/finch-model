"""
Finch 6M Instruct v1.1 — 200-Step SFT Pilot (Kaggle T4 & Local Compatible)
- Evaluates 30 fixed prompts on base checkpoint BEFORE SFT
- Trains for exactly 200 steps with fresh AdamW(lr=1e-4) using SFTTrainer
- Reloads saved step-200 checkpoint and evaluates the exact same 30 prompts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jackdaw.data.sft_dataset import SFTExample
from jackdaw.tokenizer.chat_format import serialize_conversation
from jackdaw.training.checkpoint import load_trained_model
from jackdaw.training.sft_trainer import SFTTrainer

EVAL_PROMPTS_30 = [
    ("general_knowledge", [{"role": "user", "content": "What is the capital of France?"}]),
    ("general_knowledge", [{"role": "user", "content": "What is photosynthesis?"}]),
    ("general_knowledge", [{"role": "user", "content": "Who invented the World Wide Web?"}]),
    ("general_knowledge", [{"role": "user", "content": "What is the boiling point of water at sea level?"}]),
    ("conversation", [{"role": "user", "content": "Hello, how are you?"}]),
    ("conversation", [{"role": "user", "content": "Thank you for your help!"}]),
    ("conversation", [
        {"role": "user", "content": "My favorite color is green."},
        {"role": "assistant", "content": "Got it, your favorite color is green."},
        {"role": "user", "content": "What is my favorite color?"},
    ]),
    ("instruction_following", [{"role": "user", "content": "List 3 primary colors as a numbered list."}]),
    ("instruction_following", [{"role": "user", "content": "Reply in at most 5 words: What is Python?"}]),
    ("instruction_following", [{"role": "user", "content": "Say hello and then say goodbye."}]),
    ("instruction_following", [{"role": "user", "content": "Name two planets in our solar system."}]),
    ("education", [{"role": "user", "content": "Explain gravity to a 10-year-old."}]),
    ("education", [{"role": "user", "content": "Explain what artificial intelligence is simply."}]),
    ("education", [{"role": "user", "content": "Explain the difference between a computer and a smartphone."}]),
    ("education", [{"role": "user", "content": "Why do seasons change on Earth?"}]),
    ("reasoning", [{"role": "user", "content": "If I have 3 apples and give away 1, how many remain?"}]),
    ("reasoning", [{"role": "user", "content": "All dogs are animals. Rex is a dog. Is Rex an animal?"}]),
    ("reasoning", [{"role": "user", "content": "Which is heavier: 1 kg of feathers or 1 kg of iron?"}]),
    ("mathematics", [{"role": "user", "content": "What is 15 + 27?"}]),
    ("mathematics", [{"role": "user", "content": "What is 8 * 7?"}]),
    ("mathematics", [{"role": "user", "content": "What is 100 / 4?"}]),
    ("summarization", [{"role": "user", "content": "Summarize in one sentence: Water evaporates from oceans, forms clouds, and falls as rain."}]),
    ("summarization", [{"role": "user", "content": "Summarize: Exercise improves heart health, mood, and sleep quality."}]),
    ("creative_writing", [{"role": "user", "content": "Write a 2-line poem about the ocean."}]),
    ("creative_writing", [{"role": "user", "content": "Write a one-sentence story about a brave little bird."}]),
    ("coding", [{"role": "user", "content": "Write a Python print statement for Hello World."}]),
    ("coding", [{"role": "user", "content": "What does HTML stand for?"}]),
    ("coding", [{"role": "user", "content": "What is a variable in programming?"}]),
    ("uncertainty", [{"role": "user", "content": "What is the weather in Tokyo tomorrow?"}]),
    ("uncertainty", [{"role": "user", "content": "Who will win the next World Cup?"}]),
]


def load_sft_jsonl(path: Path) -> list[SFTExample]:
    examples: list[SFTExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            examples.append(SFTExample(id=r["id"], messages=r["messages"], source=r.get("source", "unknown"), version="1.1.0"))
    return examples


@torch.inference_mode()
def evaluate_suite(model, tok, device: str, max_new: int = 80) -> list[dict]:
    model.eval()
    end_id = tok.special_ids["<|end|>"]
    eos_id = tok.special_ids["<eos>"]
    results = []
    for cat, msgs in EVAL_PROMPTS_30:
        ser = serialize_conversation(msgs, tok, add_generation_prompt=True)
        idx = torch.tensor([ser.input_ids[-model.context_length :]], dtype=torch.long, device=device)
        out_ids: list[int] = []
        torch.manual_seed(42)
        for _ in range(max_new):
            logits, _ = model(idx[:, -model.context_length :])
            scaled = logits[0, -1] / 0.7
            v, _ = torch.topk(scaled, 40)
            scaled[scaled < v[-1]] = float("-inf")
            nxt = int(torch.multinomial(F.softmax(scaled, dim=-1), 1).item())
            if nxt in (end_id, eos_id):
                break
            out_ids.append(nxt)
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        results.append({"category": cat, "prompt": msgs[-1]["content"], "response": tok.decode(out_ids).strip()})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    sft_cfg = {}
    seed = 42
    if args.config is not None:
        import yaml
        full_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        sft_cfg = full_cfg.get("sft", {})
        seed = int(full_cfg.get("seed", 42))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_trained_model(args.base_checkpoint)
    model = model.to(device)

    summary = None
    if not args.eval_only:
        base_eval = evaluate_suite(model, tok, device)
        (args.reports_dir / "base_evaluation.json").write_text(json.dumps(base_eval, indent=2), encoding="utf-8")

        train_ex = load_sft_jsonl(args.train_jsonl)
        val_ex = load_sft_jsonl(args.val_jsonl)

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(sft_cfg.get("lr", 1e-4)),
            weight_decay=float(sft_cfg.get("weight_decay", 0.01)),
        )
        trainer = SFTTrainer(
            model=model,
            optimizer=opt,
            tokenizer=tok,
            train_examples=train_ex,
            val_examples=val_ex,
            checkpoint_dir=args.output_dir,
            metrics_path=args.reports_dir / "training_metrics.jsonl",
            batch_size=int(sft_cfg.get("batch_size", 16)),
            max_steps=int(sft_cfg.get("max_steps", 200)),
            eval_interval=int(sft_cfg.get("eval_interval", 25)),
            grad_clip=float(sft_cfg.get("grad_clip", 1.0)),
            seed=seed,
        )
        summary = trainer.train()
        (args.reports_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    eval_ckpt_path = args.output_dir / ("best.pt" if (args.output_dir / "best.pt").exists() else "latest.pt")
    pilot_ckpt = torch.load(eval_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(pilot_ckpt["model_state"])
    model = model.to(device)
    pilot_eval = evaluate_suite(model, tok, device)
    (args.reports_dir / "pilot_evaluation.json").write_text(json.dumps(pilot_eval, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "eval_ckpt": str(eval_ckpt_path), "eval_count": len(pilot_eval)}, indent=2))


if __name__ == "__main__":
    main()
