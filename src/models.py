from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    densenet121,
    efficientnet_b0,
    resnet50,
)


class ConvStride2Block(nn.Module):
    """3x3 Conv2d with stride=2 -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """
    From-scratch Baseline CNN matching src/baseline_cnn.ipynb:
    stacked 3x3 (stride=2) + BatchNorm + ReLU blocks, Global Average Pooling,
    and a 3-way feedforward classification head.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if not (2 <= num_blocks <= 7):
            raise ValueError("num_blocks should be between 2 and 7 for 224x224 inputs.")

        layers: List[nn.Module] = []
        curr_in = in_channels
        curr_out = base_channels

        for _ in range(num_blocks):
            layers.append(ConvStride2Block(curr_in, curr_out))
            curr_in = curr_out
            curr_out = min(curr_out * 2, 512)

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(curr_in, curr_in // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2.0),
            nn.Linear(curr_in // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)


class SqueezeExciteBlock(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention block (MPS-compatible)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x)).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class KaggleDoubleConvSEBlock(nn.Module):
    """Double 3x3 Conv-BN-ReLU block with residual projection + SE attention + MaxPool."""

    def __init__(self, in_channels: int, out_channels: int, use_pool: bool = True) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.se = SqueezeExciteBlock(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if use_pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.conv(x)) + self.shortcut(x)
        out = self.act(out)
        return self.pool(out)


class KaggleCustomCNN(nn.Module):
    """
    Tailored from-scratch medical CNN inspired by Kaggle COVID-19 CT notebooks:
    4 double-conv residual + Squeeze-and-Excitation stages with MaxPool2d downsampling,
    followed by Global Average + Max Pooling concatenation and a regularized classifier head.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        channels: Tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        stages: List[nn.Module] = []
        curr_in = in_channels
        for idx, ch in enumerate(channels):
            # Keep 14x14 spatial resolution on the last stage for sharp Grad-CAM maps
            use_pool = idx < len(channels) - 1
            stages.append(KaggleDoubleConvSEBlock(curr_in, ch, use_pool=use_pool))
            curr_in = ch

        self.features = nn.Sequential(*stages)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(curr_in * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2.0),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = torch.cat(
            [self.avgpool(feat).flatten(1), self.maxpool(feat).flatten(1)],
            dim=1,
        )
        return self.classifier(pooled)


def build_resnet50_model(
    num_classes: int = 3,
    dropout: float = 0.2,
    freeze_early_blocks: bool = False,
    pretrained: bool = True,
) -> nn.Module:
    """Load ResNet-50 (matching src/resnet50_model.ipynb head structure)."""
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)

    if freeze_early_blocks:
        for name, param in model.named_parameters():
            if not name.startswith(("layer3.", "layer4.", "fc.")):
                param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_densenet121_model(
    num_classes: int = 3,
    dropout: float = 0.25,
    pretrained: bool = True,
) -> nn.Module:
    """Load DenseNet-121 (widely used Kaggle/CheXNet transfer-learning benchmark for chest CT)."""
    weights = DenseNet121_Weights.DEFAULT if pretrained else None
    model = densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_efficientnet_b0_model(
    num_classes: int = 3,
    dropout: float = 0.25,
    pretrained: bool = True,
) -> nn.Module:
    """Load EfficientNet-B0 (lightweight Kaggle transfer-learning benchmark, fast on Metal)."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "baseline_cnn": "Baseline CNN (Scratch)",
    "kaggle_custom_cnn": "Kaggle Custom SE-CNN (Scratch)",
    "resnet50": "ResNet-50 (Pretrained)",
    "densenet121": "DenseNet-121 (Pretrained)",
    "efficientnet_b0": "EfficientNet-B0 (Pretrained)",
}


def build_model(
    model_name: str,
    num_classes: int = 3,
    pretrained: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Unified factory for all compared models."""
    key = model_name.lower()
    if key == "baseline_cnn":
        valid = {k: kwargs[k] for k in ("in_channels", "base_channels", "num_blocks", "dropout") if k in kwargs}
        return BaselineCNN(num_classes=num_classes, **valid)
    if key == "kaggle_custom_cnn":
        valid = {k: kwargs[k] for k in ("in_channels", "channels", "dropout") if k in kwargs}
        return KaggleCustomCNN(num_classes=num_classes, **valid)
    if key == "resnet50":
        valid = {k: kwargs[k] for k in ("dropout", "freeze_early_blocks") if k in kwargs}
        return build_resnet50_model(num_classes=num_classes, pretrained=pretrained, **valid)
    if key == "densenet121":
        valid = {k: kwargs[k] for k in ("dropout",) if k in kwargs}
        return build_densenet121_model(num_classes=num_classes, pretrained=pretrained, **valid)
    if key == "efficientnet_b0":
        valid = {k: kwargs[k] for k in ("dropout",) if k in kwargs}
        return build_efficientnet_b0_model(num_classes=num_classes, pretrained=pretrained, **valid)
    raise ValueError(
        f"Unknown model_name {model_name!r}. Choose from {list(MODEL_DISPLAY_NAMES.keys())}."
    )


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final spatial convolutional layer/block for Grad-CAM (safe for MPS & inplace ops)."""
    key = model_name.lower()
    if key == "baseline_cnn":
        return model.features[-1]
    if key == "kaggle_custom_cnn":
        return model.features[-1]
    if key == "resnet50":
        return model.layer4[-1]
    if key == "densenet121":
        # Hook denseblock4 instead of norm5 because DenseNet.forward runs F.relu(features, inplace=True) after norm5
        return model.features.denseblock4
    if key == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported model_name for Grad-CAM: {model_name!r}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def load_model_checkpoint(
    ckpt_path: Path,
    model_name: str,
    device: torch.device,
    num_classes: int = 3,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a saved checkpoint from `src/checkpoints/` onto `device`."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = payload.get("config") or {}
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False, **config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
