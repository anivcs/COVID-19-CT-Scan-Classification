from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

try:
    from augmentation import get_augmented_dataloaders
    from evaluation import (
        compute_error_breakdown,
        evaluate_model,
        predict_with_pct_threshold,
        select_diagnostic_samples,
        summarize_predictions,
        sweep_pct_threshold,
    )
    from models import (
        MODEL_DISPLAY_NAMES,
        build_model,
        count_parameters,
        load_model_checkpoint,
    )
    from preprocessing import (
        CLASSES,
        DEFAULT_ORIGINAL_DIR,
        collect_image_records,
        create_stratified_splits,
        get_device,
        seed_everything,
    )
    from visualizations import (
        plot_augmentation_showcase,
        plot_confusion_matrices,
        plot_cross_model_gradcam,
        plot_dataset_distribution,
        plot_error_gallery,
        plot_gradcam_grid,
        plot_intensity_distributions,
        plot_model_comparison_bar,
        plot_pct_error_breakdown,
        plot_pct_threshold_sweep,
        plot_roc_and_pr_curves,
        plot_sample_ct_grid,
        plot_training_curves_comparison,
    )
except ImportError:
    from src.augmentation import get_augmented_dataloaders
    from src.evaluation import (
        compute_error_breakdown,
        evaluate_model,
        predict_with_pct_threshold,
        select_diagnostic_samples,
        summarize_predictions,
        sweep_pct_threshold,
    )
    from src.models import (
        MODEL_DISPLAY_NAMES,
        build_model,
        count_parameters,
        load_model_checkpoint,
    )
    from src.preprocessing import (
        CLASSES,
        DEFAULT_ORIGINAL_DIR,
        collect_image_records,
        create_stratified_splits,
        get_device,
        seed_everything,
    )
    from src.visualizations import (
        plot_augmentation_showcase,
        plot_confusion_matrices,
        plot_cross_model_gradcam,
        plot_dataset_distribution,
        plot_error_gallery,
        plot_gradcam_grid,
        plot_intensity_distributions,
        plot_model_comparison_bar,
        plot_pct_error_breakdown,
        plot_pct_threshold_sweep,
        plot_roc_and_pr_curves,
        plot_sample_ct_grid,
        plot_training_curves_comparison,
    )


_SRC_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_DIR = _SRC_DIR / "checkpoints"
DEFAULT_REPORT_DIR = _SRC_DIR / "reports"

DEFAULT_MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "baseline_cnn": {
        "model_kwargs": {"num_blocks": 5, "base_channels": 32, "dropout": 0.30},
        "lr": 1e-3,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 20,
        "patience": 5,
        "is_pretrained": False,
    },
    "kaggle_custom_cnn": {
        "model_kwargs": {"channels": (32, 64, 128, 256), "dropout": 0.35},
        "lr": 8e-4,
        "head_lr": 8e-4,
        "weight_decay": 1e-4,
        "epochs": 20,
        "patience": 5,
        "is_pretrained": False,
    },
    "resnet50": {
        "model_kwargs": {"dropout": 0.20, "freeze_early_blocks": False},
        "lr": 1e-4,
        "head_lr": 5e-4,
        "weight_decay": 1e-4,
        "epochs": 15,
        "patience": 4,
        "is_pretrained": True,
    },
    "densenet121": {
        "model_kwargs": {"dropout": 0.25},
        "lr": 1e-4,
        "head_lr": 5e-4,
        "weight_decay": 1e-4,
        "epochs": 15,
        "patience": 4,
        "is_pretrained": True,
    },
    "efficientnet_b0": {
        "model_kwargs": {"dropout": 0.25},
        "lr": 1.5e-4,
        "head_lr": 6e-4,
        "weight_decay": 1e-4,
        "epochs": 15,
        "patience": 4,
        "is_pretrained": True,
    },
}

FINETUNE_AUG_KWARGS: Dict[str, Any] = {
    "degrees": 6.0,
    "scale_range": (0.95, 1.05),
    "translate_frac": (0.02, 0.02),
    "intensity_p": 0.35,
    "brightness_delta": 0.05,
    "contrast_delta": 0.05,
    "noise_std": 0.01,
    "noise_p": 0.35,
    "erasing_p": 0.15,
    "erasing_scale": (0.02, 0.08),
}


def compute_class_weights(train_labels: Sequence[int], device: torch.device) -> torch.Tensor:
    arr = np.asarray(train_labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=len(CLASSES))
    weights = len(arr) / (len(CLASSES) * np.maximum(counts, 1).astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_eda_visualizations(
    output_dir: Path = DEFAULT_REPORT_DIR,
    original_dir: Path = DEFAULT_ORIGINAL_DIR,
    seed: int = 42,
    show: bool = False,
) -> Dict[str, Tuple[List[Path], List[int]]]:
    """Generate and save Dataset EDA visualizations on the 70/15/15 stratified split."""
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    file_paths, labels, label_to_idx = collect_image_records(original_dir=original_dir, classes=CLASSES)
    splits = create_stratified_splits(file_paths=file_paths, labels=labels, seed=seed)

    plot_dataset_distribution(splits, classes=CLASSES, save_path=fig_dir / "eda_dataset_distribution.png", show=show)
    plot_sample_ct_grid(splits, classes=CLASSES, samples_per_class=5, seed=seed, save_path=fig_dir / "eda_sample_ct_scans.png", show=show)
    plot_intensity_distributions(splits, classes=CLASSES, max_per_class=300, seed=seed, save_path=fig_dir / "eda_intensity_distributions.png", show=show)

    # Preview augmentation on a positive CT scan from training set
    train_paths, train_labels = splits["train"]
    pct_idx = label_to_idx["pCT"]
    pct_sample = next(p for p, y in zip(train_paths, train_labels) if y == pct_idx)
    plot_augmentation_showcase(pct_sample, class_name="pCT", seed=seed, save_path=fig_dir / "eda_augmentation_preview.png", show=show)

    return splits


def _build_optimizer(model: nn.Module, model_name: str, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    if cfg.get("is_pretrained", False):
        head_prefixes = ("fc.", "classifier.")
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith(head_prefixes) and p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if n.startswith(head_prefixes) and p.requires_grad]
        return torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": cfg["lr"]},
                {"params": head_params, "lr": cfg["head_lr"]},
            ],
            weight_decay=cfg["weight_decay"],
        )
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )


def train_single_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: Optional[int] = None,
    patience: Optional[int] = None,
    pretrained: bool = True,
    use_amp: bool = False,
    seed: int = 42,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
) -> Tuple[nn.Module, Dict[str, List[float]], Dict[str, Any], Path]:
    """Train one model architecture with early stopping and save its best checkpoint."""
    seed_everything(seed)
    cfg = copy.deepcopy(DEFAULT_MODEL_CONFIGS[model_name])
    max_epochs = epochs if epochs is not None else cfg["epochs"]
    max_patience = patience if patience is not None else cfg["patience"]

    model = build_model(
        model_name=model_name,
        num_classes=len(CLASSES),
        pretrained=pretrained and cfg["is_pretrained"],
        **cfg["model_kwargs"],
    ).to(device)

    trainable_params, total_params = count_parameters(model)
    print(f"\n=== Training {MODEL_DISPLAY_NAMES[model_name]} on {device} ({trainable_params:,}/{total_params:,} params) ===")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = _build_optimizer(model, model_name, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "val_pct_recall": [],
        "val_roc_auc": [],
    }

    best_val_loss = float("inf")
    best_state_dict = copy.deepcopy(model.state_dict())
    best_val_metrics: Dict[str, Any] = {}
    epochs_no_improve = 0
    non_blocking = device.type == "cuda"
    amp_enabled = bool(use_amp and device.type in {"cuda", "mps"})

    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for inputs, targets in tqdm(train_loader, desc=f"{model_name} Ep {epoch:02d}/{max_epochs:02d}", leave=False):
            inputs = inputs.to(device, non_blocking=non_blocking)
            targets = targets.to(device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=torch.float16)
                if amp_enabled
                else nullcontext()
            )
            with amp_ctx:
                logits = model(inputs)
                loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == targets).sum().item())
            running_total += bs

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)

        val_metrics = evaluate_model(model, val_loader, criterion, device, classes=CLASSES, pct_idx=CLASSES.index("pCT"))
        val_loss = float(val_metrics["loss"])
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))
        history["val_pct_recall"].append(float(val_metrics["pct_recall"]))
        history["val_roc_auc"].append(float(val_metrics["roc_auc_macro"]))

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.4f}, "
            f"pCT Recall: {val_metrics['pct_recall']:.4f}, AUC: {val_metrics['roc_auc_macro']:.4f}"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= max_patience:
                print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f}).")
                break

    train_sec = time.perf_counter() - t_start
    model.load_state_dict(best_state_dict)

    sweep = sweep_pct_threshold(
        val_probs=best_val_metrics["probs"],
        val_targets=best_val_metrics["targets"],
        pct_idx=CLASSES.index("pCT"),
        classes=CLASSES,
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{model_name}_best.pt"
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "config": cfg["model_kwargs"],
            "label_to_idx": {c: i for i, c in enumerate(CLASSES)},
            "pct_threshold": sweep["best_fbeta_threshold"],
            "history": history,
            "train_seconds": train_sec,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path} (train time: {train_sec:.1f}s, val F2-tuned pCT thresh: {sweep['best_fbeta_threshold']:.2f})")
    return model, history, best_val_metrics, ckpt_path


def evaluate_and_compare_models(
    model_names: Sequence[str],
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    output_dir: Path = DEFAULT_REPORT_DIR,
    trained_models: Optional[Dict[str, Tuple[nn.Module, Dict[str, List[float]]]]] = None,
    show: bool = False,
) -> Dict[str, Any]:
    """Evaluate all available models on validation + held-out test set and generate all Section 5 plots."""
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pct_idx = CLASSES.index("pCT")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    test_paths = list(test_loader.dataset.file_paths)

    models_loaded: Dict[str, nn.Module] = {}
    histories: Dict[str, Dict[str, List[float]]] = {}
    val_results: Dict[str, Dict[str, Any]] = {}
    test_results_argmax: Dict[str, Dict[str, Any]] = {}
    test_results_tuned: Dict[str, Dict[str, Any]] = {}
    error_breakdowns_argmax: Dict[str, Dict[str, Any]] = {}
    error_breakdowns_tuned: Dict[str, Dict[str, Any]] = {}
    sweeps: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for m_name in model_names:
        if trained_models and m_name in trained_models:
            model, hist = trained_models[m_name]
            payload: Dict[str, Any] = {}
        else:
            ckpt_path = checkpoint_dir / f"{m_name}_best.pt"
            if not ckpt_path.exists():
                print(f"[Skip] Checkpoint not found for {m_name}: {ckpt_path}")
                continue
            model, payload = load_model_checkpoint(ckpt_path, model_name=m_name, device=device, num_classes=len(CLASSES))
            hist = payload.get("history") or {}

        models_loaded[m_name] = model
        if hist:
            histories[m_name] = hist

        val_res = evaluate_model(model, val_loader, criterion, device, classes=CLASSES, pct_idx=pct_idx)
        test_res = evaluate_model(model, test_loader, criterion, device, classes=CLASSES, pct_idx=pct_idx)

        sweep = sweep_pct_threshold(val_res["probs"], val_res["targets"], pct_idx=pct_idx, classes=CLASSES)
        chosen_thresh = float(sweep["best_fbeta_threshold"])
        tuned_preds = predict_with_pct_threshold(test_res["probs"], pct_idx=pct_idx, pct_threshold=chosen_thresh)
        tuned_res = summarize_predictions(
            targets=test_res["targets"],
            probs=test_res["probs"],
            preds=tuned_preds,
            loss=test_res["loss"],
            elapsed_sec=test_res["elapsed_sec"],
            classes=CLASSES,
            pct_idx=pct_idx,
        )

        val_results[m_name] = val_res
        test_results_argmax[m_name] = test_res
        test_results_tuned[m_name] = tuned_res
        sweeps[m_name] = sweep
        error_breakdowns_argmax[m_name] = compute_error_breakdown(test_res["targets"], test_res["preds"], classes=CLASSES, pct_idx=pct_idx)
        error_breakdowns_tuned[m_name] = compute_error_breakdown(tuned_res["targets"], tuned_res["preds"], classes=CLASSES, pct_idx=pct_idx)

        trainable_p, total_p = count_parameters(model)
        comparison_rows.append(
            {
                "model": m_name,
                "display_name": MODEL_DISPLAY_NAMES.get(m_name, m_name),
                "trainable_params": trainable_p,
                "total_params": total_p,
                "accuracy": test_res["accuracy"],
                "macro_f1": test_res["macro_f1"],
                "roc_auc_macro": test_res["roc_auc_macro"],
                "nct_f1": float(test_res["f1"][0]),
                "nict_f1": float(test_res["f1"][1]),
                "pct_f1": test_res["pct_f1"],
                "pct_precision": test_res["pct_precision"],
                "pct_recall": test_res["pct_recall"],
                "pct_roc_auc": float(test_res["roc_auc_per_class"][pct_idx]),
                "tuned_pct_threshold": chosen_thresh,
                "tuned_accuracy": tuned_res["accuracy"],
                "tuned_macro_f1": tuned_res["macro_f1"],
                "tuned_pct_precision": tuned_res["pct_precision"],
                "tuned_pct_recall": tuned_res["pct_recall"],
                "tuned_pct_f1": tuned_res["pct_f1"],
                "pct_fn_argmax": error_breakdowns_argmax[m_name]["pct_fn_total"],
                "pct_fp_argmax": error_breakdowns_argmax[m_name]["pct_fp_total"],
                "pct_fn_tuned": error_breakdowns_tuned[m_name]["pct_fn_total"],
                "pct_fp_tuned": error_breakdowns_tuned[m_name]["pct_fp_total"],
                "ms_per_image": test_res["ms_per_image"],
            }
        )

    if not comparison_rows:
        raise RuntimeError("No models were evaluated. Train models or provide valid checkpoints.")

    # Save tabular summaries
    _save_comparison_tables(comparison_rows, test_results_argmax, output_dir)

    # Generate comparison plots
    if histories:
        plot_training_curves_comparison(histories, save_path=fig_dir / "compare_training_curves.png", show=show)

    plot_model_comparison_bar(comparison_rows, save_path=fig_dir / "compare_metrics_bar.png", show=show)
    plot_roc_and_pr_curves(test_results_argmax, classes=CLASSES, pct_idx=pct_idx, save_path=fig_dir / "compare_roc_pr_curves.png", show=show)
    plot_confusion_matrices(test_results_argmax, classes=CLASSES, normalized=False, title_prefix="Test Confusion Matrices (Standard Softmax Argmax)", save_path=fig_dir / "confusion_matrices_argmax.png", show=show)
    plot_confusion_matrices(test_results_argmax, classes=CLASSES, normalized=True, title_prefix="Test Confusion Matrices Normalized % (Argmax)", save_path=fig_dir / "confusion_matrices_argmax_norm.png", show=show)
    plot_confusion_matrices(test_results_tuned, classes=CLASSES, normalized=False, title_prefix="Test Confusion Matrices (Validation-Tuned pCT Threshold)", save_path=fig_dir / "confusion_matrices_tuned.png", show=show)
    plot_pct_error_breakdown(error_breakdowns_argmax, save_path=fig_dir / "error_pct_breakdown_argmax.png", show=show)
    plot_pct_error_breakdown(error_breakdowns_tuned, save_path=fig_dir / "error_pct_breakdown_tuned.png", show=show)

    # Threshold sweep, error gallery, and Grad-CAM for primary model (prefer resnet50, else best macro ROC-AUC)
    primary_name = "resnet50" if "resnet50" in models_loaded else max(
        comparison_rows, key=lambda r: r["roc_auc_macro"]
    )["model"]
    plot_pct_threshold_sweep(sweeps[primary_name], model_name=primary_name, save_path=fig_dir / f"threshold_sweep_{primary_name}.png", show=show)

    diag = select_diagnostic_samples(
        targets=test_results_argmax[primary_name]["targets"],
        preds=test_results_argmax[primary_name]["preds"],
        probs=test_results_argmax[primary_name]["probs"],
        file_paths=test_paths,
        classes=CLASSES,
        pct_idx=pct_idx,
        max_errors=6,
    )
    if diag["pct_false_negatives"]:
        plot_error_gallery(
            diag["pct_false_negatives"],
            title=f"{MODEL_DISPLAY_NAMES.get(primary_name, primary_name)} — pCT False Negatives (Missed COVID Scans)",
            classes=CLASSES,
            save_path=fig_dir / f"error_gallery_pct_fn_{primary_name}.png",
            show=show,
        )
    if diag["pct_false_positives"]:
        plot_error_gallery(
            diag["pct_false_positives"],
            title=f"{MODEL_DISPLAY_NAMES.get(primary_name, primary_name)} — pCT False Positives (False Alarms)",
            classes=CLASSES,
            save_path=fig_dir / f"error_gallery_pct_fp_{primary_name}.png",
            show=show,
        )

    # Grad-CAM on primary model (TPs + errors) and cross-model comparison
    gradcam_items = diag["true_positives"] + diag["pct_false_negatives"][:2] + diag["pct_false_positives"][:1]
    if gradcam_items:
        plot_gradcam_grid(
            model=models_loaded[primary_name],
            model_name=primary_name,
            sample_items=gradcam_items,
            device=device,
            classes=CLASSES,
            save_path=fig_dir / f"gradcam_{primary_name}.png",
            show=show,
        )
        if len(models_loaded) > 1:
            plot_cross_model_gradcam(
                models_dict=models_loaded,
                sample_items=gradcam_items[:4],
                device=device,
                classes=CLASSES,
                save_path=fig_dir / "gradcam_cross_model_comparison.png",
                show=show,
            )

    return {
        "comparison_rows": comparison_rows,
        "test_results_argmax": test_results_argmax,
        "test_results_tuned": test_results_tuned,
        "error_breakdowns_argmax": error_breakdowns_argmax,
        "error_breakdowns_tuned": error_breakdowns_tuned,
        "sweeps": sweeps,
        "primary_model": primary_name,
    }


def _save_comparison_tables(
    comparison_rows: List[Dict[str, Any]],
    test_results_argmax: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "metrics_summary.csv"
    fieldnames = list(comparison_rows[0].keys())
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)

    json_path = output_dir / "metrics_summary.json"
    with json_path.open("w") as f:
        json.dump(comparison_rows, f, indent=2)

    md_path = output_dir / "comparison_report.md"
    lines = [
        "# Model Evaluation & Comparison Report (Held-Out 15% Test Set)\n",
        "| Model | Accuracy | Macro F1 | Macro ROC-AUC | pCT Recall (Argmax) | pCT Precision | pCT Recall (Tuned) | Tuned Thresh | pCT FN (Argmax -> Tuned) | ms/img |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison_rows:
        lines.append(
            f"| {r['display_name']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['roc_auc_macro']:.4f} | "
            f"{r['pct_recall']:.4f} | {r['pct_precision']:.4f} | {r['tuned_pct_recall']:.4f} | "
            f"{r['tuned_pct_threshold']:.2f} | {r['pct_fn_argmax']} -> {r['pct_fn_tuned']} | {r['ms_per_image']:.2f} |"
        )
    lines.append("\n## Per-Class Classification Reports (Argmax)\n")
    for r in comparison_rows:
        m = r["model"]
        lines.append(f"### {r['display_name']}\n```text\n{test_results_argmax[m]['classification_report']}```\n")

    md_path.write_text("\n".join(lines))
    print(f"Saved metrics tables & report to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Metal (MPS)-ready CT Scan Evaluation, Model Comparison, and Visualization Runner"
    )
    parser.add_argument(
        "--mode",
        choices=["eda", "train_eval", "eval_only"],
        default="train_eval",
        help="Run EDA visualizations only, train & evaluate, or evaluate saved checkpoints.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_DISPLAY_NAMES.keys()),
        choices=list(MODEL_DISPLAY_NAMES.keys()),
        help="Models to include in training/evaluation.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Compute device ('auto' selects CUDA -> Apple Metal MPS -> CPU).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size (default 64 on MPS/CUDA, 32 on CPU).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--amp", action="store_true", help="Enable float16 autocast on MPS/CUDA for faster runs.")
    parser.add_argument("--quick", action="store_true", help="Fast test mode (12% stratified subset, 3 epochs).")
    parser.add_argument("--subset-fraction", type=float, default=None, help="Optional stratified dataset fraction (0, 1].")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing checkpoints in train_eval mode.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weight downloads (for offline testing).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Output directory for figures & reports.")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR, help="Directory for model checkpoints.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(None if args.device == "auto" else args.device)
    print(f"Using device: {device} | MPS built={torch.backends.mps.is_built()}, MPS available={torch.backends.mps.is_available()}")

    if args.mode == "eda":
        run_eda_visualizations(output_dir=args.output_dir, seed=args.seed, show=False)
        print(f"EDA visualizations saved under {args.output_dir / 'figures'}")
        return

    # Always refresh EDA figures alongside evaluation
    run_eda_visualizations(output_dir=args.output_dir, seed=args.seed, show=False)

    subset_fraction = 0.12 if args.quick and args.subset_fraction is None else args.subset_fraction
    epochs_override = 3 if args.quick and args.epochs is None else args.epochs
    batch_size = args.batch_size if args.batch_size is not None else (64 if device.type in {"mps", "cuda"} else 32)

    # Strong augmentation loader for scratch models; gentle augmentation loader for transfer-learning models
    scratch_train_loader, val_loader, test_loader, _ = get_augmented_dataloaders(
        batch_size=batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        enable_hflip=False,
        subset_fraction=subset_fraction,
    )
    finetune_train_loader, _, _, _ = get_augmented_dataloaders(
        batch_size=batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        enable_hflip=False,
        aug_kwargs=FINETUNE_AUG_KWARGS,
        subset_fraction=subset_fraction,
    )
    class_weights = compute_class_weights(scratch_train_loader.dataset.labels, device=device)

    trained_models: Dict[str, Tuple[nn.Module, Dict[str, List[float]]]] = {}
    if args.mode == "train_eval":
        for m_name in args.models:
            ckpt_path = args.checkpoint_dir / f"{m_name}_best.pt"
            if args.skip_existing and ckpt_path.exists():
                print(f"[Skip] Using existing checkpoint: {ckpt_path}")
                continue
            is_pretrained = DEFAULT_MODEL_CONFIGS[m_name]["is_pretrained"]
            tr_loader = finetune_train_loader if is_pretrained else scratch_train_loader
            model, hist, _, _ = train_single_model(
                model_name=m_name,
                train_loader=tr_loader,
                val_loader=val_loader,
                class_weights=class_weights,
                device=device,
                epochs=epochs_override,
                pretrained=not args.no_pretrained,
                use_amp=args.amp,
                seed=args.seed,
                checkpoint_dir=args.checkpoint_dir,
            )
            trained_models[m_name] = (model, hist)

    results = evaluate_and_compare_models(
        model_names=args.models,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        trained_models=trained_models,
        show=False,
    )

    print("\n=== Final Held-Out Test Comparison ===")
    for row in results["comparison_rows"]:
        print(
            f"{row['display_name']:32s} | Acc: {row['accuracy']:.4f} | "
            f"Macro-F1: {row['macro_f1']:.4f} | AUC: {row['roc_auc_macro']:.4f} | "
            f"pCT Rec (argmax->tuned): {row['pct_recall']:.4f} -> {row['tuned_pct_recall']:.4f}"
        )


if __name__ == "__main__":
    main()
