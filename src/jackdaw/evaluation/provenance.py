"""Evidence that a model's weights were randomly initialised here and then trained.

Two checks, used by ``scripts/verify_checkpoint.py``:

1. Reproducible origin. At initialisation we record a SHA-256 fingerprint of
   every parameter's exact bytes, together with the seed. Later, anyone can
   rebuild the model from the config with that seed and recompute the
   fingerprint. A match proves the starting weights were produced by Jackdaw's
   own seeded random initialisation, not loaded from somewhere else.

2. Learning happened. Comparing the trained weights to that rebuilt
   initialisation shows how far each parameter tensor moved (L2 distance) and
   what fraction of individual numbers changed.

Multi-stage training (init_from)
   A stage that starts from an earlier Jackdaw checkpoint (e.g. chat training from the
   pretraining checkpoint) records that parent's path, file SHA-256 and provenance.
   verify_chain walks the chain back: each parent file must still hash to the recorded
   value and contain the recorded starting weights, and the oldest ancestor must
   rebuild exactly from its random seed. Every weight therefore traces back to Jackdaw's
   own random initialisation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch


def parameter_fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("utf-8"))
        h.update(p.detach().to(torch.float32).contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def parameter_stats(model: torch.nn.Module) -> dict[str, dict[str, float]]:
    out = {}
    for name, p in model.named_parameters():
        d = p.detach().float()
        out[name] = {
            "numel": d.numel(),
            "mean": d.mean().item(),
            "std": d.std().item() if d.numel() > 1 else 0.0,
            "min": d.min().item(),
            "max": d.max().item(),
        }
    return out


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def rebuild_initial_model(payload: dict, root: str | Path) -> torch.nn.Module:
    """The exact weights a checkpoint's training started from: its parent's weights
    (init_from) or a fresh model from its recorded random seed."""
    from jackdaw.models import build_model
    from jackdaw.tokenizer import tokenizer_from_dict
    from jackdaw.training.checkpoint import load_checkpoint
    from jackdaw.utils.seed import make_generator

    prov = payload["provenance"]
    vocab = tokenizer_from_dict(payload["tokenizer"]).vocab_size
    if prov.get("parent_checkpoint"):
        model = build_model(payload["config"]["model"], vocab)
        model.load_state_dict(load_checkpoint(Path(root) / prov["parent_checkpoint"])["model_state"])
        return model
    return build_model(payload["config"]["model"], vocab, generator=make_generator(prov["init_seed"]))


def verify_chain(payload: dict, root: str | Path, label: str = "checkpoint") -> list[dict]:
    """One record per stage, newest first: {"stage", "ok", "detail"}. All ok -> provenance verified."""
    from jackdaw.training.checkpoint import load_checkpoint

    prov = payload["provenance"]
    records = []
    if prov.get("parent_checkpoint"):
        parent_path = Path(root) / prov["parent_checkpoint"]
        if not parent_path.exists():
            return [{"stage": label, "ok": False, "detail": f"parent checkpoint {prov['parent_checkpoint']} is missing"}]
        actual = file_sha256(parent_path)
        if actual != prov["parent_sha256"]:
            return [{"stage": label, "ok": False,
                     "detail": f"parent file changed: sha256 {actual[:12]}... != recorded {prov['parent_sha256'][:12]}..."}]
    rebuilt = parameter_fingerprint(rebuild_initial_model(payload, root))
    ok = rebuilt == prov["init_fingerprint"]
    origin = (f"weights of parent {prov['parent_checkpoint']}" if prov.get("parent_checkpoint")
              else f"random init, seed {prov.get('init_seed')}")
    records.append({"stage": label, "ok": ok, "detail": f"starting weights = {origin}: "
                    + ("fingerprint matches" if ok else "FINGERPRINT MISMATCH")})
    if prov.get("parent_checkpoint"):
        records += verify_chain(load_checkpoint(Path(root) / prov["parent_checkpoint"]), root,
                                label=f"parent {prov['parent_checkpoint']}")
    return records


def parameter_change(initial: torch.nn.Module, trained: torch.nn.Module) -> dict[str, dict[str, float]]:
    init_params = dict(initial.named_parameters())
    out = {}
    for name, p in trained.named_parameters():
        a, b = init_params[name].detach().float().cpu(), p.detach().float().cpu()
        diff = b - a
        init_norm = a.norm().item()
        out[name] = {
            "l2_distance": diff.norm().item(),
            # undefined for tensors initialised to exactly zero (biases, LayerNorm shifts)
            "relative_change": diff.norm().item() / init_norm if init_norm > 0 else None,
            "fraction_changed": (diff != 0).float().mean().item(),
        }
    return out
