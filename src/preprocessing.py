from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

# Default repository paths (works whether run from repo root or src/)
_SRC_DIR = Path(__file__).resolve().parent
DEFAULT_ORIGINAL_DIR = (
    Path("data/Original CT Scans")
    if Path("data/Original CT Scans").exists()
    else _SRC_DIR / "data/Original CT Scans"
)
DEFAULT_PREPROCESSED_DIR = (
    Path("data/Preprocessed CT scans")
    if Path("data/Preprocessed CT scans").exists()
    else _SRC_DIR / "data/Preprocessed CT scans"
)
CLASSES: Tuple[str, ...] = ("nCT", "NiCT", "pCT")

# Standard ImageNet normalization statistics for 3-channel (RGB) backbones
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_device(prefer: str | None = None) -> torch.device:
    """
    Select compute device with Apple Metal (MPS) support:
    if `prefer` is provided ('mps', 'cuda', 'cpu'), validate and use it;
    otherwise prefer CUDA -> Apple Metal (MPS) -> CPU.
    """
    if prefer is not None:
        key = prefer.lower()
        if key == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
            return torch.device("cuda")
        if key == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise RuntimeError("Apple Metal (MPS) requested but torch.backends.mps.is_available() is False.")
            return torch.device("mps")
        if key == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported device preference: {prefer!r}")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (CPU, CUDA, and Apple Metal MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def collect_image_records(
    original_dir: Path = DEFAULT_ORIGINAL_DIR,
    classes: Tuple[str, ...] = CLASSES,
) -> Tuple[List[Path], List[int], Dict[str, int]]:
    """Collect image file paths and integer class labels from class subdirectories."""
    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    file_paths: List[Path] = []
    labels: List[int] = []

    for cls_name in classes:
        cls_dir = original_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Expected class directory not found: {cls_dir}")

        # Sort filenames so dataset order is deterministic across machines
        cls_files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
        )
        for img_path in cls_files:
            file_paths.append(img_path)
            labels.append(label_to_idx[cls_name])

    if not file_paths:
        raise RuntimeError(f"No JPEG images found under {original_dir}")

    return file_paths, labels, label_to_idx


def create_stratified_splits(
    file_paths: List[Path],
    labels: List[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Tuple[List[Path], List[int]]]:
    """Create a stratified 70/15/15 train/validation/test split."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.0.")

    paths_arr = np.array(file_paths, dtype=object)
    labels_arr = np.array(labels, dtype=np.int64)

    # First split: train vs. (val + test)
    temp_ratio = val_ratio + test_ratio
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths_arr,
        labels_arr,
        test_size=temp_ratio,
        stratify=labels_arr,
        random_state=seed,
    )

    # Second split: divide (val + test) proportionally into val and test
    relative_test_ratio = test_ratio / temp_ratio
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=relative_test_ratio,
        stratify=temp_labels,
        random_state=seed,
    )

    return {
        "train": (train_paths.tolist(), train_labels.tolist()),
        "val": (val_paths.tolist(), val_labels.tolist()),
        "test": (test_paths.tolist(), test_labels.tolist()),
    }


def load_512_grayscale_matrix(image_path: Path) -> torch.Tensor:
    """
    Load a CT scan as a 512x512 float32 tensor in [0.0, 1.0],
    where 0.0 represents darker intensities and 1.0 represents lighter intensities.
    """
    with Image.open(image_path) as img:
        gray_img = img.convert("L")
        if gray_img.size != (512, 512):
            gray_img = gray_img.resize((512, 512), Image.Resampling.BILINEAR)
        # TF.to_tensor converts a PIL 'L' image to shape [1, H, W] scaled to [0.0, 1.0]
        matrix_512 = TF.to_tensor(gray_img).squeeze(0)  # shape: [512, 512]
    return matrix_512


def build_rgb_224_transform(
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """
    Transform a [1, 512, 512] or [3, 512, 512] tensor in [0.0, 1.0]
    into a normalized [3, 224, 224] tensor for RGB models and CNN comparison.
    """
    return transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class CTScanDataset(Dataset):
    """PyTorch Dataset yielding (tensor_3x224x224, label) for CT scan classification."""

    def __init__(
        self,
        file_paths: List[Path],
        labels: List[int],
        transform: transforms.Compose | None = None,
        return_512_matrix: bool = False,
    ) -> None:
        if len(file_paths) != len(labels):
            raise ValueError("file_paths and labels must have the same length.")
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform if transform is not None else build_rgb_224_transform()
        self.return_512_matrix = return_512_matrix

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        img_path = self.file_paths[idx]
        label = self.labels[idx]

        # Step 1: 512x512 grayscale matrix in [0.0, 1.0] (0 = dark, 1 = light)
        matrix_512 = load_512_grayscale_matrix(img_path)

        # Step 2: Replicate grayscale channel across 3 channels -> [3, 512, 512], then resize & normalize -> [3, 224, 224]
        tensor_3ch = matrix_512.unsqueeze(0).repeat(3, 1, 1)
        tensor_224 = self.transform(tensor_3ch)

        if self.return_512_matrix:
            return tensor_224, label, matrix_512
        return tensor_224, label


def export_preprocessed_tensors(
    splits: Dict[str, Tuple[List[Path], List[int]]],
    classes: Tuple[str, ...] = CLASSES,
    output_dir: Path = DEFAULT_PREPROCESSED_DIR,
) -> None:
    """
    Optionally persist preprocessed [3, 224, 224] tensors under
    `data/Preprocessed CT scans/<class>/<split>_<stem>.pt`.
    """
    transform = build_rgb_224_transform()

    for split_name, (paths, labels) in splits.items():
        for img_path, label_idx in zip(paths, labels):
            cls_name = classes[label_idx]
            target_folder = output_dir / cls_name
            target_folder.mkdir(parents=True, exist_ok=True)

            matrix_512 = load_512_grayscale_matrix(img_path)
            tensor_224 = transform(matrix_512.unsqueeze(0).repeat(3, 1, 1))

            out_file = target_folder / f"{split_name}_{img_path.stem}.pt"
            torch.save(
                {
                    "tensor": tensor_224,
                    "label": label_idx,
                    "class_name": cls_name,
                    "split": split_name,
                    "source_file": img_path.name,
                },
                out_file,
            )


def get_dataloaders(
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    original_dir: Path = DEFAULT_ORIGINAL_DIR,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Build stratified train, validation, and test DataLoaders (Metal/MPS-safe)."""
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
    rgb_transform = build_rgb_224_transform()

    train_dataset = CTScanDataset(*splits["train"], transform=rgb_transform)
    val_dataset = CTScanDataset(*splits["val"], transform=rgb_transform)
    test_dataset = CTScanDataset(*splits["test"], transform=rgb_transform)

    generator = torch.Generator().manual_seed(seed)
    # pin_memory is only supported on CUDA; disabling it on MPS/CPU avoids warnings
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


if __name__ == "__main__":
    train_loader, val_loader, test_loader, label_map = get_dataloaders(batch_size=32, num_workers=2)
    print("Class mapping:", label_map)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples:   {len(val_loader.dataset)}")
    print(f"Test samples:  {len(test_loader.dataset)}")

    batch_x, batch_y = next(iter(train_loader))
    print("Batch tensor shape:", tuple(batch_x.shape))  # Expected: (32, 3, 224, 224)
    print("Batch labels shape:", tuple(batch_y.shape))  # Expected: (32,)