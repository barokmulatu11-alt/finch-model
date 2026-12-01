"""Programmatic chat examples: templates filled in by code, with every fact computed by code.

Sets: greetings, identity, uncertainty, arithmetic, memory (context retention).
Wording comes from data/chat_v1/templates/finch_templates_v1.yaml (see its authorship note);
numbers, sums and remembered values come from a seeded random generator, so a generated
answer can never be wrong. Each example carries a group key: all variants of the same
underlying item (e.g. the same sum asked in different words) share it, so the
train/validation/test split never puts a problem in one split and its rephrasing in another.

Held-out items (evaluation prompts and their arithmetic problems) are never generated.
"""

from __future__ import annotations

import random

Conversation = dict  # {"messages": [...], "source": str, "group": str, "authorship": str}


def _conv(turns: list[tuple[str, str]], source: str, group: str, authorship: str) -> Conversation:
    msgs = []
    for user, assistant in turns:
        msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return {"messages": msgs, "source": f"template:{source}", "group": f"{source}:{group}", "authorship": authorship}


def generate(templates: dict, seed: int, held_out_prompts: set[str], held_out_sums: set[tuple[str, int, int]],
             counts: dict[str, int]) -> list[Conversation]:
    rng = random.Random(seed)
    auth = templates["authorship"]
    out: list[Conversation] = []
    banned = {p.strip().lower() for p in held_out_prompts}

    def ok(text: str) -> bool:
        return text.strip().lower() not in banned

    g = templates["greetings"]
    for i in range(counts.get("greetings", 0)):
        u = rng.choice(g["user"])
        if not ok(u):
            continue
        pool = g["assistant_how_are_you"] if "how" in u.lower() or "what's up" in u.lower() else g["assistant_hello"]
        out.append(_conv([(u, rng.choice(pool))], "greetings", u.lower(), auth))

    for i in range(counts.get("identity", 0)):
        item = rng.randrange(len(templates["identity"]))
        block = templates["identity"][item]
        u = rng.choice(block["user"])
        if ok(u):
            out.append(_conv([(u, rng.choice(block["assistant"]))], "identity", f"{item}:{u.lower()}", auth))

    unc = templates["uncertainty"]
    for i in range(counts.get("uncertainty", 0)):
        u = rng.choice(unc["user"])
        if ok(u):
            out.append(_conv([(u, rng.choice(unc["assistant"]))], "uncertainty", u.lower(), auth))

    ar = templates["arithmetic"]
    made = 0
    while made < counts.get("arithmetic", 0):
        op = rng.choice(["add", "add", "sub", "mul"])
        if op == "mul":
            a, b = rng.randint(0, 12), rng.randint(0, 12)
        else:
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            if op == "sub" and b > a:
                a, b = b, a
        if (op, a, b) in held_out_sums:
            continue
        c = {"add": a + b, "sub": a - b, "mul": a * b}[op]
        u = rng.choice(ar[op]).format(a=a, b=b)
        if not ok(u):
            continue
        out.append(_conv([(u, ar["answer"][op].format(a=a, b=b, c=c))], "arithmetic", f"{op}:{a}:{b}", auth))
        made += 1

    values = templates["values"]
    for i in range(counts.get("memory", 0)):
        k = rng.randrange(len(templates["memory"]))
        block = templates["memory"][k]
        fill = {
            "name": rng.choice(values["name"]), "city": rng.choice(values["city"]),
            "colour": rng.choice(values["colour"]), "pet": rng.choice(values["pet"]),
            "number": rng.choice([n for n in range(1, 100) if n != 42]),  # 42 is held out for evaluation
        }
        fact = rng.choice(block["fact"]).format(**fill)
        turns = [(fact, rng.choice(block["ack"]).format(**fill))]
        for _ in range(rng.randint(0, 2)):  # 0-2 unrelated turns between the fact and the question
            turns.append(tuple(rng.choice(values["filler"])))
        turns.append((rng.choice(block["question"]).format(**fill), rng.choice(block["answer"]).format(**fill)))
        out.append(_conv(turns, "memory", f"{k}:{fact.lower()}", auth))
    return out
