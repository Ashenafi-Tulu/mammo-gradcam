"""ImageNet-pretrained CNNs with a new single-sigmoid head; two-stage fine-tuning (proposal §3.4)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

BACKBONES = ("efficientnet_b0", "resnet50", "densenet121")


def build_model(name: str, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    w = "DEFAULT" if pretrained else None
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[-1].in_features, 1))
    elif name == "resnet50":
        m = models.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    elif name == "densenet121":
        m = models.densenet121(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier.in_features, 1))
    else:
        raise ValueError(f"unknown backbone {name}")
    m.backbone_name = name
    return m


def head(m: nn.Module) -> nn.Module:
    return m.fc if m.backbone_name == "resnet50" else m.classifier


def upper_blocks(m: nn.Module):
    """The last feature blocks unfrozen in stage 2."""
    n = m.backbone_name
    if n == "efficientnet_b0":
        return [m.features[-3], m.features[-2], m.features[-1]]
    if n == "resnet50":
        return [m.layer4]
    return [m.features.denseblock4, m.features.norm5]


def gradcam_layer(m: nn.Module) -> nn.Module:
    """Last convolutional block, used by Grad-CAM."""
    n = m.backbone_name
    if n == "efficientnet_b0":
        return m.features[-1]
    if n == "resnet50":
        return m.layer4[-1]
    return m.features.denseblock4


def set_stage(m: nn.Module, stage: int):
    """Stage 1: only the new head trains. Stage 2: head + upper blocks train."""
    for p in m.parameters():
        p.requires_grad = False
    for p in head(m).parameters():
        p.requires_grad = True
    if stage == 2:
        for blk in upper_blocks(m):
            for p in blk.parameters():
                p.requires_grad = True
