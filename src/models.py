"""Model definitions: baseline CNN, DenseNet121, ResNet50.

All models return a single logit per image (no sigmoid). Use
BCEWithLogitsLoss during training and torch.sigmoid at inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """Small CNN trained from scratch. Reference point for transfer learning."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            self._block(in_channels, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, 1)

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x).squeeze(1)


def _replace_head(backbone: nn.Module, head_attr: str, in_features: int) -> None:
    setattr(backbone, head_attr, nn.Linear(in_features, 1))


def build_densenet121(pretrained: bool = True) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    _replace_head(model, "classifier", model.classifier.in_features)
    return _SingleLogitWrapper(model)


def build_resnet50(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    _replace_head(model, "fc", model.fc.in_features)
    return _SingleLogitWrapper(model)


class _SingleLogitWrapper(nn.Module):
    """Squeezes the trailing dim so output is (batch,) not (batch, 1)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).squeeze(1)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name == "baseline_cnn":
        return BaselineCNN()
    if name == "densenet121":
        return build_densenet121(pretrained=pretrained)
    if name == "resnet50":
        return build_resnet50(pretrained=pretrained)
    raise ValueError(f"Unknown model name: {name}")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze everything except the final classification layer.

    Used for the two-stage fine-tuning protocol: head-only for N epochs,
    then full network.
    """
    # Identify the head module by name. Wrappers above store the torchvision
    # model under `.model`, with the head at `.model.classifier` (DenseNet)
    # or `.model.fc` (ResNet). BaselineCNN has `.classifier` directly.
    if isinstance(model, _SingleLogitWrapper):
        inner = model.model
        head = inner.classifier if hasattr(inner, "classifier") else inner.fc
    else:
        head = model.classifier  # BaselineCNN

    for p in model.parameters():
        p.requires_grad = trainable
    for p in head.parameters():
        p.requires_grad = True
