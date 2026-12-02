"""
Finch-6M Continuation Pilot (Steps 1001-2000) for Kaggle T4 GPU
- Resumes from checkpoints/finch_6m_base_v1/best.pt (step 1000) without modifying it
- Writes exclusively to checkpoints/finch_6m_base_v1_continuation_1000_2000/
- Compares step 1000 vs step 2000 on 5 fixed prompts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jackdaw.training.checkpoint import load_trained_model

PROMPTS = [
    "Once upon a time",
    "The sky is blue because",
    "2 + 2 =",
    "Hello, how are you?",
    "Explain the purpose of education.",
]


@torch.inference_mode()
def sample_prompts(model, tok, device: str, max_new: int = 32) -> dict[str, str]:
    model.eval()
    out: dict[str, str] = {}
    eos_id = tok.special_ids.get("<eos>", 256)
    for p in PROMPTS:
        idx = torch.tensor([tok.encode(p)], dtype=torch.long, device=device)
        gen_ids: list[int] = []
        torch.manual_seed(42)
        for _ in range(max_new):
            logits, _ = model(idx[:, -model.context_length :])
            scaled = logits[0, -1] / 0.7
            v, _ = torch.topk(scaled, 40)
            scaled[scaled < v[-1]] = float("-inf")
            nxt = int(torch.multinomial(F.softmax(scaled, dim=-1), 1).item())
            if nxt == eos_id:
                break
            gen_ids.append(nxt)
            idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        out[p] = tok.decode(gen_ids)
    return out


def main() -> None:
    ckpt_path = Path("checkpoints/finch_6m_base_v1/best.pt")
    assert ckpt_path.exists(), f"Missing starting checkpoint: {ckpt_path}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, payload = load_trained_model(ckpt_path, device=device)
    step = payload["trainer_state"]["step"]
    assert step == 1000, f"Expected step 1000, got {step}"
    assert "optimizer_state" in payload, "Missing optimizer_state in starting checkpoint"
    before = sample_prompts(model, tok, device)
    print(json.dumps({"starting_step": step, "device": device, "step_1000_samples": before}, indent=2))


if __name__ == "__main__":
    main()
