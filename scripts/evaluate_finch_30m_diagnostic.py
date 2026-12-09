#!/usr/bin/env python3
"""100-prompt diagnostic evaluation comparing Finch 30M Base v1 vs. Finch 30M Instruct v2."""

from __future__ import annotations

import ast
import collections
import json
import re
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jackdaw.generation.generate import generate
from jackdaw.tokenizer.chat_format import serialize_conversation
from jackdaw.training.checkpoint import load_trained_model

CATEGORIES = [
    "natural_conversation",
    "multi_turn",
    "general_knowledge",
    "educational",
    "reasoning",
    "mathematics",
    "coding",
    "summarization",
    "creative_writing",
    "instruction_following",
]


def build_100_prompts() -> list[dict]:
    prompts: list[dict] = []
    base_sets = {
        "natural_conversation": [
            "Hi! How are you doing today?",
            "Thank you so much for your help!",
            "I had a really long day at work.",
            "Can you tell me a quick joke?",
            "What do you like to talk about?",
            "Good morning! Ready to get started?",
            "I'm feeling a bit stressed about exams.",
            "That makes sense, thanks!",
            "Goodbye, talk to you later!",
            "What is your name?",
        ],
        "multi_turn": [
            [{"role": "user", "content": "My name is Alex and I live in Seattle."}, {"role": "assistant", "content": "Nice to meet you, Alex! Seattle is a great city."}, {"role": "user", "content": "What city did I say I live in?"}],
            [{"role": "user", "content": "I am learning Python for data science."}, {"role": "assistant", "content": "Python is a popular choice for data science."}, {"role": "user", "content": "Which programming language am I learning?"}],
            [{"role": "user", "content": "My favorite color is blue."}, {"role": "assistant", "content": "Blue is a calm and classic color."}, {"role": "user", "content": "What is my favorite color?"}],
            [{"role": "user", "content": "I have two cats named Luna and Milo."}, {"role": "assistant", "content": "Luna and Milo are lovely names for cats!"}, {"role": "user", "content": "How many cats do I have?"}],
            [{"role": "user", "content": "I am planning a trip to Japan next spring."}, {"role": "assistant", "content": "Spring is cherry blossom season in Japan."}, {"role": "user", "content": "Where am I planning to travel?"}],
            [{"role": "user", "content": "I work as a nurse at a local clinic."}, {"role": "assistant", "content": "Thank you for the important work you do."}, {"role": "user", "content": "What is my job?"}],
            [{"role": "user", "content": "I prefer tea over coffee in the morning."}, {"role": "assistant", "content": "Tea is a great way to start the day."}, {"role": "user", "content": "Do I prefer tea or coffee?"}],
            [{"role": "user", "content": "My sister's name is Maya."}, {"role": "assistant", "content": "Maya is a wonderful name."}, {"role": "user", "content": "What is my sister's name?"}],
            [{"role": "user", "content": "I am reading a book about astronomy."}, {"role": "assistant", "content": "Astronomy is fascinating!"}, {"role": "user", "content": "What topic is my book about?"}],
            [{"role": "user", "content": "I bought a red bicycle yesterday."}, {"role": "assistant", "content": "Enjoy riding your new bicycle!"}, {"role": "user", "content": "What color is my bicycle?"}],
        ],
        "general_knowledge": [
            "What is the capital of France?",
            "Who wrote Romeo and Juliet?",
            "What is the largest planet in our solar system?",
            "What is the boiling point of water at sea level in Celsius?",
            "Who invented the World Wide Web?",
            "What is the chemical symbol for gold?",
            "Which continent is Egypt located in?",
            "How many days are in a leap year?",
            "What gas do plants absorb from the atmosphere?",
            "Who painted the Mona Lisa?",
        ],
        "educational": [
            "Explain photosynthesis in simple terms.",
            "What is gravity?",
            "How does the water cycle work?",
            "Explain the difference between weather and climate.",
            "What is a democracy?",
            "How do vaccines work?",
            "Explain what an algorithm is.",
            "Why do we have seasons on Earth?",
            "What is the difference between a star and a planet?",
            "Explain what inflation means in economics.",
        ],
        "reasoning": [
            "If I have 3 apples and give away 1, how many remain?",
            "All dogs are animals. Rex is a dog. Is Rex an animal?",
            "Which is heavier: 1 kg of feathers or 1 kg of iron?",
            "If a train leaves at 2:00 PM and arrives at 4:30 PM, how long was the trip?",
            "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest?",
            "If all roses are flowers and some flowers fade quickly, do all roses fade quickly?",
            "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?",
            "If it rains, the ground gets wet. The ground is wet. Did it definitely rain?",
            "What comes next in the sequence: 2, 4, 6, 8, ...?",
            "If you overtake the person in second place in a race, what place are you in?",
        ],
        "mathematics": [
            ("What is 15 + 27?", "42"),
            ("What is 8 * 7?", "56"),
            ("What is 100 / 4?", "25"),
            ("What is 45 - 19?", "26"),
            ("What is 12 * 12?", "144"),
            ("What is 9 + 16?", "25"),
            ("What is 81 / 9?", "9"),
            ("What is 50 - 23?", "27"),
            ("What is 6 * 9?", "54"),
            ("What is 18 + 34?", "52"),
        ],
        "coding": [
            "Write a Python print statement for Hello World.",
            "Write a Python function to add two numbers.",
            "Write a Python function to reverse a string.",
            "Write a Python for loop that prints numbers 1 to 5.",
            "Write a Python function to check if a number is even.",
            "What does HTML stand for?",
            "What is a variable in programming?",
            "Write a Python list containing three fruits.",
            "Write a Python function to find the maximum of two numbers.",
            "What is a dictionary in Python?",
        ],
        "summarization": [
            "Summarize in one sentence: Water evaporates from oceans, forms clouds, and falls as rain.",
            "Summarize: Exercise improves heart health, mood, and sleep quality.",
            "Summarize: Solar panels convert sunlight into electricity without burning fossil fuels.",
            "Summarize: Reading daily expands vocabulary, improves focus, and reduces stress.",
            "Summarize: Bees pollinate crops, which is essential for global food production.",
            "Summarize: Recycling reduces landfill waste and conserves natural resources.",
            "Summarize: Vaccines train the immune system to recognize and fight specific pathogens.",
            "Summarize: Sleep helps the brain consolidate memories and repair tissues.",
            "Summarize: The internet connects billions of devices worldwide for instant communication.",
            "Summarize: Saving money regularly builds an emergency fund for unexpected expenses.",
        ],
        "creative_writing": [
            "Write a 2-line poem about the ocean.",
            "Write a one-sentence story about a brave little bird.",
            "Describe a quiet forest at dawn in two sentences.",
            "Write a short haiku about rain.",
            "Invent a name and one-sentence description for a friendly robot.",
            "Write a two-sentence story about a lost key.",
            "Describe a starry night sky.",
            "Write a one-sentence encouraging note for a student.",
            "Write a short rhyme about a cat.",
            "Describe the smell of fresh bread in one sentence.",
        ],
        "instruction_following": [
            "List three primary colors.",
            "Name two mammals.",
            "Reply with only the word: yes.",
            "Give two benefits of drinking water.",
            "List three days of the week.",
            "Name two planets in our solar system.",
            "Give one tip for better sleep.",
            "List three fruits.",
            "Name two oceans.",
            "Say hello in Spanish.",
        ],
    }
    for cat in CATEGORIES:
        for item in base_sets[cat]:
            if cat == "multi_turn":
                prompts.append({"category": cat, "messages": item, "expected": None})
            elif cat == "mathematics":
                prompts.append({"category": cat, "messages": [{"role": "user", "content": item[0]}], "expected": item[1]})
            else:
                prompts.append({"category": cat, "messages": [{"role": "user", "content": item}], "expected": None})
    return prompts


def repetition_rate_4gram(text: str) -> float:
    words = text.lower().split()
    if len(words) < 8:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return round(1.0 - len(set(grams)) / len(grams), 4) if grams else 0.0


def eval_model(model, tok, prompts: list[dict], *, temperature: float, top_k: int, repetition_penalty: float, greedy: bool) -> dict:
    end_id = tok.special_ids.get("<|end|>")
    eos_id = tok.special_ids.get("<eos>")
    cat_stats = collections.defaultdict(lambda: {"count": 0, "non_empty": 0, "rep_sum": 0.0, "math_ok": 0, "code_ok": 0})
    records = []
    for p in prompts:
        ser = serialize_conversation(p["messages"], tok, add_generation_prompt=True)
        ids = ser.input_ids[-model.context_length :]
        out = generate(
            model,
            ids,
            max_new_tokens=64,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            greedy=greedy,
            seed=42,
            eos_id=end_id,
        )
        gen_ids = out[len(ids) :]
        if eos_id is not None and eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        txt = tok.decode(gen_ids).strip()
        rep = repetition_rate_4gram(txt)
        cs = cat_stats[p["category"]]
        cs["count"] += 1
        if txt:
            cs["non_empty"] += 1
        cs["rep_sum"] += rep
        if p["expected"] and p["expected"] in re.findall(r"\d+", txt):
            cs["math_ok"] += 1
        if p["category"] == "coding" and "Write a Python" in p["messages"][0]["content"]:
            try:
                ast.parse(txt.replace("```python", "").replace("```", "").strip())
                cs["code_ok"] += 1
            except SyntaxError:
                pass
        records.append({"category": p["category"], "prompt": p["messages"][-1]["content"], "response": txt, "rep_4gram": rep})

    summary = {}
    for cat, cs in cat_stats.items():
        summary[cat] = {
            "count": cs["count"],
            "non_empty_pct": round(100.0 * cs["non_empty"] / cs["count"], 1),
            "avg_rep_4gram": round(cs["rep_sum"] / cs["count"], 4),
            "math_exact": cs["math_ok"] if cat == "mathematics" else None,
            "code_ast_valid": cs["code_ok"] if cat == "coding" else None,
        }
    return {"summary": summary, "records": records}


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--sft-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_m, tok, base_p = load_trained_model(args.base_ckpt)
    sft_m, _, sft_p = load_trained_model(args.sft_ckpt)
    base_m, sft_m = base_m.to(device).eval(), sft_m.to(device).eval()

    prompts = build_100_prompts()
    configs = [
        ("greedy", dict(temperature=1.0, top_k=0, repetition_penalty=1.0, greedy=True)),
        ("t0.5_k20_rp1.15", dict(temperature=0.5, top_k=20, repetition_penalty=1.15, greedy=False)),
        ("t0.7_k40_rp1.15", dict(temperature=0.7, top_k=40, repetition_penalty=1.15, greedy=False)),
        ("t0.8_k50_rp1.15", dict(temperature=0.8, top_k=50, repetition_penalty=1.15, greedy=False)),
    ]

    results = {"base_step": base_p.get("trainer_state", {}).get("step"), "sft_step": sft_p.get("step"), "configs": {}}
    rep_samples = {}
    for cname, kw in configs:
        t0 = time.perf_counter()
        b_res = eval_model(base_m, tok, prompts, **kw)
        s_res = eval_model(sft_m, tok, prompts, **kw)
        results["configs"][cname] = {"elapsed_s": round(time.perf_counter() - t0, 1), "base": b_res["summary"], "sft": s_res["summary"]}
        if cname == "t0.7_k40_rp1.15":
            rep_samples = {"base": b_res["records"][:25], "sft": s_res["records"][:25]}

    (args.out_dir / "diagnostic_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.out_dir / "representative_responses.json").write_text(json.dumps(rep_samples, indent=2), encoding="utf-8")
    print("DIAGNOSTIC_100_OK:", json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
