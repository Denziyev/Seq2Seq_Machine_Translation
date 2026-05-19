import torch
import torch.nn as nn


def create_loss_fn(pad_idx: int) -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss(ignore_index=pad_idx)


def compute_loss(
    criterion: nn.CrossEntropyLoss,
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    b, t, v = logits.size()
    return criterion(logits.reshape(b * t, v), targets.reshape(b * t))
