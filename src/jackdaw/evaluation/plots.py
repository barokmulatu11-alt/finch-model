"""Loss curves with Matplotlib (no display needed: the Agg backend writes PNG files)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_loss_curves(history: list[dict], out_path: str | Path, title: str,
                     reference_loss: float | None = None, reference_label: str = "") -> Path:
    steps = [h["step"] for h in history]
    fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
    ax_loss.plot(steps, [h["train_loss"] for h in history], marker="o", ms=3, label="train loss")
    ax_loss.plot(steps, [h["val_loss"] for h in history], marker="o", ms=3, label="validation loss")
    if reference_loss is not None:
        ax_loss.axhline(reference_loss, color="gray", ls="--", lw=1, label=reference_label)
    ax_loss.set_ylabel("cross-entropy (nats / token)")
    ax_loss.set_title(title)
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()
    ax_lr.plot(steps, [h["lr"] for h in history], color="tab:green")
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("optimisation step")
    ax_lr.grid(alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
