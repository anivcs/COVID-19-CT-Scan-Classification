from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    from preprocessing import (
        CLASSES,
        CTScanDataset,
        DEFAULT_ORIGINAL_DIR,
        IMAGENET_MEAN,
        IMAGENET_STD,
        build_rgb_224_transform,
        collect_image_records,
        create_stratified_splits,
        load_512_grayscale_matrix,
    )
except ImportError:
    from src.preprocessing import (
        CLASSES,
        CTScanDataset,
        DEFAULT_ORIGINAL_DIR,
        IMAGENET_MEAN,
        IMAGENET_STD,
        build_rgb_224_transform,
        collect_image_records,
        create_stratified_splits,
        load_512_grayscale_matrix,
    )


class AddGaussianNoise(torch.nn.Module):
    """Add zero-mean Gaussian noise to a tensor in [0.0, 1.0] and clamp back to [0.0, 1.0]."""

    def __init__(self, std: float = 0.02, p: float = 0.5) -> None:
        super().__init__()
        self.std = std
        self.p = p

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or self.std <= 0.0:
            return tensor
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(tensor) * self.std
            return torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor


class IntensityJitter(torch.nn.Module):
    """Apply subtle multiplicative brightness and contrast jitter on [0.0, 1.0] tensors."""

    def __init__(
        self,
        brightness_delta: float = 0.08,
        contrast_delta: float = 0.08,
        p: float = 0.5,
    ) -> None:
        super().__init__()
        self.brightness_delta = brightness_delta
        self.contrast_delta = contrast_delta
        self.p = p

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0:
            return tensor
        if torch.rand(1).item() < self.p:
            out = tensor
            if self.brightness_delta > 0.0:
                b_factor = 1.0 + float(torch.empty(1).uniform_(-self.brightness_delta, self.brightness_delta).item())
                out = out * b_factor
            if self.contrast_delta > 0.0:
                c_factor = 1.0 + float(torch.empty(1).uniform_(-self.contrast_delta, self.contrast_delta).item())
                mean = out.mean(dim=(-2, -1), keepdim=True)
                out = (out - mean) * c_factor + mean
            return torch.clamp(out, 0.0, 1.0)
        return tensor


def build_training_augmentation_transform(
    degrees: float = 10.0,
    scale_range: Tuple[float, float] = (0.92, 1.08),
    translate_frac: Tuple[float, float] = (0.04, 0.04),
    intensity_p: float = 0.5,
    brightness_delta: float = 0.08,
    contrast_delta: float = 0.08,
    noise_std: float = 0.02,
    noise_p: float = 0.5,
    erasing_p: float = 0.25,
    erasing_scale: Tuple[float, float] = (0.02, 0.12),
    erasing_ratio: Tuple[float, float] = (0.3, 3.3),
    enable_hflip: bool = False,
    hflip_p: float = 0.5,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """
    Build a stronger training-only augmentation pipeline for a from-scratch model.

    Order of operations:
      1. Geometric transforms (small rotation, scale, translation; optional horizontal flip)
      2. Intensity jitter and Gaussian noise while values are in [0.0, 1.0]
      3. Resize to (224, 224) and apply ImageNet normalization
      4. RandomErasing on the normalized tensor
    """
    ops: List[torch.nn.Module] = [
        transforms.RandomAffine(
            degrees=degrees,
            translate=translate_frac,
            scale=scale_range,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0,
        )
    ] #  type: ignore

    if enable_hflip:
        ops.append(transforms.RandomHorizontalFlip(p=hflip_p))

    ops.extend(
        [
            IntensityJitter(
                brightness_delta=brightness_delta,
                contrast_delta=contrast_delta,
                p=intensity_p,
            ),
            AddGaussianNoise(std=noise_std, p=noise_p),
            transforms.Resize(
                (224, 224),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    if erasing_p > 0.0:
        ops.append(
            transforms.RandomErasing(
                p=erasing_p,
                scale=erasing_scale,
                ratio=erasing_ratio,
                value='random', 
            )
        ) 

    return transforms.Compose(ops)


class AugmentedCTScanDataset(CTScanDataset):
    """Dataset that applies `transform` to the 3-channel 512x512 tensor before resizing/normalizing."""

    def __getitem__(self, idx: int):
        img_path = self.file_paths[idx]
        label = self.labels[idx]

        matrix_512 = load_512_grayscale_matrix(img_path)
        tensor_3ch = matrix_512.unsqueeze(0).repeat(3, 1, 1)
        tensor_224 = self.transform(tensor_3ch)

        if self.return_512_matrix:
            return tensor_224, label, matrix_512
        return tensor_224, label


def _subsample_split(
    paths: List[Path],
    labels: List[int],
    fraction: float,
    seed: int,
) -> Tuple[List[Path], List[int]]:
    """Stratified subsampling helper for rapid Metal smoke/quick-testing."""
    if fraction >= 1.0:
        return paths, labels
    sub_paths, _, sub_labels, _ = train_test_split(
        np.array(paths, dtype=object),
        np.array(labels, dtype=np.int64),
        train_size=fraction,
        stratify=labels,
        random_state=seed,
    )
    return sub_paths.tolist(), sub_labels.tolist()


def get_augmented_dataloaders(
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    original_dir: Path = DEFAULT_ORIGINAL_DIR,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
    enable_hflip: bool = False,
    aug_kwargs: Dict | None = None,
    subset_fraction: float | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """
    Return DataLoaders where ONLY the training split uses strong augmentation,
    while validation and test splits use clean resize + ImageNet normalization.
    Supports Metal (MPS)-safe `pin_memory`, `persistent_workers`, and optional
    stratified `subset_fraction` for quick testing.
    """
    file_paths, labels, label_to_idx = collect_image_records(
        original_dir=original_dir,
        classes=CLASSES,
    )
    splits = create_stratified_splits(
        file_paths=file_paths,
        labels=labels,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )

    if subset_fraction is not None and 0.0 < subset_fraction < 1.0:
        splits = {
            name: _subsample_split(p, y, fraction=subset_fraction, seed=seed)
            for name, (p, y) in splits.items()
        }

    train_transform = build_training_augmentation_transform(
        enable_hflip=enable_hflip,
        **(aug_kwargs or {}),
    )
    eval_transform = build_rgb_224_transform()

    train_dataset = AugmentedCTScanDataset(*splits["train"], transform=train_transform)
    val_dataset = AugmentedCTScanDataset(*splits["val"], transform=eval_transform)
    test_dataset = AugmentedCTScanDataset(*splits["test"], transform=eval_transform)

    generator = torch.Generator().manual_seed(seed)
    effective_pin_memory = bool(pin_memory and torch.cuda.is_available())
    use_persistent = (num_workers > 0) if persistent_workers is None else (persistent_workers and num_workers > 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=use_persistent,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=use_persistent,
    )

    return train_loader, val_loader, test_loader, label_to_idx