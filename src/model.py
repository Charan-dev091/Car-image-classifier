"""Model creation with timm. Three training modes:

  * linear_probe : pretrained backbone frozen, only the new classifier head trains
  * finetune     : pretrained backbone and head both train (smaller LR for the backbone)
  * scratch      : same architecture, random weights (shows the value of transfer learning)
"""
from __future__ import annotations

import timm
import torch

MODES = ("linear_probe", "finetune", "scratch")


def create_model(arch: str, n_classes: int, mode: str) -> torch.nn.Module:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    model = timm.create_model(arch, pretrained=(mode != "scratch"), num_classes=n_classes)
    if mode == "linear_probe":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def param_groups(model: torch.nn.Module, lr: float, mode: str) -> list[dict]:
    """Head gets the full LR. When fine-tuning, the pretrained backbone gets 10x less,
    so we adapt its features without wiping out what it learned on ImageNet."""
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    backbone_lr = lr * 0.1 if mode == "finetune" else lr
    groups = [{"params": head, "lr": lr}]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    return groups


def count_trainable(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
