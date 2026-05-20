from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_loss_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Path,
    title: str = "Training and Validation Loss",
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train", marker="o")
    plt.plot(epochs, val_losses, label="Validation", marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss curve saved to {save_path}")


def plot_attention_heatmap(
    attention: torch.Tensor | np.ndarray,
    src_tokens: Sequence[str],
    tgt_tokens: Sequence[str],
    save_path: Path,
    title: str = "Attention Weights",
) -> None:
    if isinstance(attention, torch.Tensor):
        attention = attention.detach().cpu().numpy()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(
        figsize=(max(6, len(src_tokens) * 0.5), max(4, len(tgt_tokens) * 0.4))
    )
    im = ax.imshow(attention, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right")
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens)
    ax.set_xlabel("Source tokens")
    ax.set_ylabel("Output tokens")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Attention heatmap saved to {save_path}")


def plot_multiple_attention_examples(
    examples: List[dict],
    output_dir: Path,
    prefix: str = "attention",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, ex in enumerate(examples):
        plot_attention_heatmap(
            ex["attention"],
            ex["src_tokens"],
            ex["tgt_tokens"],
            output_dir / f"{prefix}_{i + 1}.png",
            title=ex.get("title", f"Example {i + 1}"),
        )
