"""Rough resource estimates, so a config can be sanity-checked before a long run.

All tensors are float32 (4 bytes per number). The estimate counts:
  - parameters                       P numbers
  - gradients                        P numbers (one per parameter)
  - optimizer state                  2P for AdamW (first and second moments), 0 for SGD
  - output logits for one batch      B*T*V numbers, about x3 for softmax + its gradient
Hidden activations of deeper models are added by the caller via ``extra_activation_numbers``.
"""

from __future__ import annotations

import ctypes
import sys

import torch

BYTES_PER_FLOAT = 4


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_training_memory(
    model: torch.nn.Module,
    batch_size: int,
    context_length: int,
    vocab_size: int,
    optimizer_type: str,
    extra_activation_numbers: int = 0,
) -> dict[str, float]:
    p = count_parameters(model)
    opt_state = 2 * p if optimizer_type == "adamw" else 0
    logits = 3 * batch_size * context_length * vocab_size
    total = p + p + opt_state + logits + extra_activation_numbers
    mb = lambda n: n * BYTES_PER_FLOAT / 1024**2  # noqa: E731
    return {
        "parameters_mb": mb(p),
        "gradients_mb": mb(p),
        "optimizer_state_mb": mb(opt_state),
        "logit_activations_mb": mb(logits),
        "other_activations_mb": mb(extra_activation_numbers),
        "estimated_total_mb": mb(total),
    }


def process_memory_mb(peak: bool = False) -> float | None:
    """Resident memory of this Python process in MB (None if unavailable).

    peak=True returns the highest value reached so far (Windows: PeakWorkingSetSize).
    """
    try:
        if sys.platform == "win32":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            # Declare C signatures: without them ctypes passes the 64-bit process
            # handle as a 32-bit int and the call fails.
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            ok = kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            value = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
            return value / 1024**2 if ok else None
        import resource  # Unix

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024 if sys.platform != "darwin" else kb / 1024**2
    except Exception:
        return None
