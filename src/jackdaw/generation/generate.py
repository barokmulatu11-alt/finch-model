"""Autoregressive text generation.

"Autoregressive" means the model's own output becomes its next input:

    tokens = prompt
    repeat up to max_new_tokens times:
        logits = model(last context_length tokens)[last position]   # scores for the next token
        apply repetition_penalty, temperature, top_k, top_p
        choose the next token (greedy argmax or multinomial sample)
        if the token is <eos> (when eos_id is set), stop early
        tokens = tokens + [next token]

Controls
    temperature         divides the logits before softmax.
                        T < 1 sharpens the distribution (safer, more repetitive),
                        T > 1 flattens it (more varied, more errors).
                        Example: logits [2, 1, 0] -> T=1: p=[0.67, 0.24, 0.09]
                                                      T=0.5: p=[0.87, 0.12, 0.02]
                        Recommended default: 0.7

    top_k               keep only the k highest-scoring tokens, renormalise, sample.
                        Cuts off the long tail of unlikely tokens.
                        Recommended default: 20

    top_p               nucleus sampling: keep the smallest set of tokens whose
                        cumulative probability >= top_p, renormalise, sample.
                        Applied after top_k if both are set. Set to 1.0 to disable.
                        Recommended default: 1.0 (disabled)

    repetition_penalty  > 1.0 divides the logit of any token already in the
                        context by this factor (< 0 logits are multiplied instead
                        of divided, so they become more negative).
                        1.0 = no penalty. Recommended range: 1.1-1.3.
                        Reference: Keskar et al. (2019) "CTRL".

    greedy              always take the single most likely token. Fully
                        deterministic, but loops badly without repetition_penalty.

    seed                makes sampling reproducible: same seed -> same text.

    eos_id              if given, generation stops as soon as this token is
                        produced (the EOS token is included in the output).
                        Note: Finch 1.0 was trained on a flat token stream with
                        add_eos=False, so <eos> never appears in its training data
                        and eos_id should be left None for Finch 1.0.

Context window
    A model only accepts up to ``context_length`` tokens; older tokens are
    dropped from the input (they remain in the output text). The bigram model
    has context_length 1: it only ever sees the latest character.
"""

from __future__ import annotations

import torch

from jackdaw.evaluation.metrics import softmax


def sample_next_token(
    logits: torch.Tensor,
    seen_ids: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    greedy: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select the next token id from a ``(1, V)`` logit tensor."""
    if not greedy and temperature <= 0:
        raise ValueError("temperature must be > 0 (use greedy=True for deterministic argmax decoding)")
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError(f"top_p must be in (0, 1]; got {top_p}")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0; got {repetition_penalty}")

    if repetition_penalty != 1.0 and seen_ids is not None and seen_ids.numel() > 0:
        logits = logits.clone()
        seen = seen_ids.unique()
        score = logits[0, seen]
        logits[0, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)

    if greedy:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.shape[-1]:
        kth_best = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    if top_p < 1.0:
        probs_sorted, sorted_indices = torch.sort(softmax(logits, dim=-1), dim=-1, descending=True)
        cumulative = probs_sorted.cumsum(dim=-1)
        # Keep at least the highest-probability token even if its prob >= top_p.
        remove = (cumulative - probs_sorted) >= top_p
        probs_sorted[remove] = 0.0
        probs = torch.zeros_like(probs_sorted).scatter_(1, sorted_indices, probs_sorted)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    else:
        probs = softmax(logits, dim=-1)

    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    greedy: bool = False,
    seed: int | None = None,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    eos_id: int | None = None,
) -> list[int]:
    """Generate up to ``max_new_tokens`` tokens autoregressively from ``prompt_ids``."""
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token")
    if not greedy and temperature <= 0:
        raise ValueError("temperature must be > 0 (use greedy=True for deterministic argmax decoding)")
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError(f"top_p must be in (0, 1]; got {top_p}")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0; got {repetition_penalty}")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    was_training = model.training
    model.eval()  # disables dropout
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)  # (1, T)
    context_length = getattr(model, "context_length", None)

    for _ in range(max_new_tokens):
        context = ids[:, -context_length:] if context_length else ids
        logits, _ = model(context)
        next_id = sample_next_token(
            logits[:, -1, :],
            seen_ids=ids[0],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            greedy=greedy,
            generator=generator,
        )
        ids = torch.cat([ids, next_id], dim=1)
        if eos_id is not None and next_id.item() == eos_id:
            break

    model.train(was_training)
    return ids[0].tolist()
