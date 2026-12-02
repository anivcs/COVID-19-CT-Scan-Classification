from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve
import torch

try:
    from augmentation import build_training_augmentation_transform
    from gradcam import GradCAM, denormalize_ct_tensor
    from models import MODEL_DISPLAY_NAMES, get_gradcam_target_layer
    from preprocessing import CLASSES, build_rgb_224_transform, load_512_grayscale_matrix
except ImportError:
    from src.augmentation import build_training_augmentation_transform
    from src.gradcam import GradCAM, denormalize_ct_tensor
    from src.models import MODEL_DISPLAY_NAMES, get_gradcam_target_layer
    from src.preprocessing import CLASSES, build_rgb_224_transform, load_512_grayscale_matrix


CLASS_COLORS: Dict[str, str] = {
    "nCT": "#2563eb",
    "NiCT": "#d97706",
    "pCT": "#dc2626",
}

MODEL_COLORS: List[str] = [
    "#1d4ed8",
    "#059669",
    "#dc2626",
    "#7c3aed",
    "#ea580c",
]


def _finalize_fig(fig: plt.Figure, save_path: Optional[Path], show: bool = False) -> None:
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Dataset Exploratory Data Analysis (EDA) Visualizations
# ---------------------------------------------------------------------------

def plot_dataset_distribution(
    splits: Dict[str, Tuple[List[Path], List[int]]],
    classes: Sequence[str] = CLASSES,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot stratified 70/15/15 split counts and per-class balance."""
    split_names = ["train", "val", "test"]
    split_labels_pretty = ["Train (70%)", "Validation (15%)", "Test (15%)"]
    counts_matrix = np.zeros((len(split_names), len(classes)), dtype=int)

    for r, s_name in enumerate(split_names):
        _, ys = splits[s_name]
        counts_matrix[r] = np.bincount(ys, minlength=len(classes))

    total_per_class = counts_matrix.sum(axis=0)
    total_all = int(total_per_class.sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Overall class imbalance
    x = np.arange(len(classes))
    colors = [CLASS_COLORS.get(c, "#4b5563") for c in classes]
    bars = axes[0].bar(x, total_per_class, color=colors, width=0.55, edgecolor="#111827", linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c}" for c in classes], fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Number of CT Scans")
    axes[0].set_title(f"Overall Dataset Class Distribution (N = {total_all:,})", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    for bar, cnt in zip(bars, total_per_class):
        pct = 100.0 * cnt / max(total_all, 1)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total_all * 0.01,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(total_per_class) * 1.18)

    # Right: Stratified split breakdown
    x_s = np.arange(len(split_names))
    width = 0.25
    for c_idx, cls_name in enumerate(classes):
        offset = (c_idx - 1) * width
        b = axes[1].bar(
            x_s + offset,
            counts_matrix[:, c_idx],
            width=width,
            label=cls_name,
            color=CLASS_COLORS.get(cls_name, "#4b5563"),
            edgecolor="#111827",
            linewidth=0.6,
        )
        for rect, val in zip(b, counts_matrix[:, c_idx]):
            axes[1].text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height() + 80,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(split_labels_pretty, fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Number of CT Scans")
    axes[1].set_title("Stratified 70 / 15 / 15 Split Verification", fontweight="bold")
    axes[1].set_ylim(0, counts_matrix.max() * 1.18)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    axes[1].legend(title="Class", frameon=True)

    _finalize_fig(fig, save_path, show=show)


def plot_sample_ct_grid(
    splits: Dict[str, Tuple[List[Path], List[int]]],
    classes: Sequence[str] = CLASSES,
    samples_per_class: int = 5,
    seed: int = 42,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Display representative 512x512 CT scans from each class."""
    rng = np.random.default_rng(seed)
    paths, labels = splits["train"]
    labels_arr = np.asarray(labels)

    fig, axes = plt.subplots(len(classes), samples_per_class, figsize=(samples_per_class * 2.6, len(classes) * 2.7))
    for r, cls_name in enumerate(classes):
        cls_indices = np.where(labels_arr == r)[0]
        chosen = rng.choice(cls_indices, size=min(samples_per_class, len(cls_indices)), replace=False)
        for c, idx in enumerate(chosen):
            ax = axes[r, c]
            img_path = paths[int(idx)]
            mat = load_512_grayscale_matrix(img_path).numpy()
            ax.imshow(mat, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cls_name, fontsize=12, fontweight="bold", color=CLASS_COLORS.get(cls_name, "black"))
            ax.set_title(img_path.name, fontsize=8.5)

    fig.suptitle("Representative Original CT Scans by Class (512x512 Grayscale)", fontsize=13, fontweight="bold", y=1.01)
    _finalize_fig(fig, save_path, show=show)


def plot_intensity_distributions(
    splits: Dict[str, Tuple[List[Path], List[int]]],
    classes: Sequence[str] = CLASSES,
    max_per_class: int = 300,
    seed: int = 42,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Compare pixel intensity histograms, per-image mean/std stats, and average class CT maps."""
    rng = np.random.default_rng(seed)
    paths, labels = splits["train"]
    labels_arr = np.asarray(labels)

    bins = np.linspace(0.0, 1.0, 51)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])
    ax_hist = fig.add_subplot(gs[0, :2])
    ax_box = fig.add_subplot(gs[0, 2])

    per_class_means: List[List[float]] = []

    for cls_idx, cls_name in enumerate(classes):
        cls_indices = np.where(labels_arr == cls_idx)[0]
        chosen = rng.choice(cls_indices, size=min(max_per_class, len(cls_indices)), replace=False)

        hist_accum = np.zeros(len(bins) - 1, dtype=np.float64)
        mean_map = np.zeros((512, 512), dtype=np.float64)
        img_means: List[float] = []

        for idx in chosen:
            mat = load_512_grayscale_matrix(paths[int(idx)]).numpy()
            h, _ = np.histogram(mat, bins=bins, density=True)
            hist_accum += h
            mean_map += mat
            img_means.append(float(mat.mean()))

        hist_accum /= max(len(chosen), 1)
        mean_map /= max(len(chosen), 1)
        per_class_means.append(img_means)

        ax_hist.plot(
            bin_centers,
            hist_accum,
            label=f"{cls_name} (n={len(chosen)})",
            color=CLASS_COLORS.get(cls_name, "#111827"),
            linewidth=2.2,
        )
        ax_hist.fill_between(
            bin_centers,
            hist_accum,
            alpha=0.12,
            color=CLASS_COLORS.get(cls_name, "#111827"),
        )

        ax_img = fig.add_subplot(gs[1, cls_idx])
        im = ax_img.imshow(mean_map, cmap="inferno", vmin=0.0, vmax=0.8)
        ax_img.set_title(f"Mean {cls_name} CT Intensity", fontweight="bold", fontsize=10.5)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        fig.colorbar(im, ax=ax_img, fraction=0.046, pad=0.04)

    ax_hist.set_title("Normalized Pixel Intensity Distribution (Excluding Background Peak > 0.02)", fontweight="bold")
    ax_hist.set_xlabel("Normalized Intensity [0 = dark, 1 = bright]")
    ax_hist.set_ylabel("Density")
    ax_hist.set_xlim(0.02, 1.0)
    ax_hist.set_ylim(0.0, 5.0)
    ax_hist.grid(alpha=0.25, linestyle="--")
    ax_hist.legend(frameon=True)

    bp = ax_box.boxplot(per_class_means, tick_labels=list(classes), patch_artist=True)
    for patch, cls_name in zip(bp["boxes"], classes):
        patch.set_facecolor(CLASS_COLORS.get(cls_name, "#6b7280"))
        patch.set_alpha(0.65)
    ax_box.set_title("Per-Scan Mean Intensity", fontweight="bold")
    ax_box.set_ylabel("Mean Pixel Value [0, 1]")
    ax_box.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("CT Scan Intensity & Spatial Signature Analysis Across Classes", fontsize=13.5, fontweight="bold", y=1.01)
    _finalize_fig(fig, save_path, show=show)


def plot_augmentation_showcase(
    sample_path: Path,
    class_name: str,
    seed: int = 42,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Visualize the original 224x224 normalized scan alongside random training augmentations."""
    torch.manual_seed(seed)
    mat_512 = load_512_grayscale_matrix(sample_path)
    tensor_3ch = mat_512.unsqueeze(0).repeat(3, 1, 1)

    eval_tf = build_rgb_224_transform()
    aug_tf = build_training_augmentation_transform(enable_hflip=False)

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.2))
    axes = axes.ravel()

    clean_224 = denormalize_ct_tensor(eval_tf(tensor_3ch))
    axes[0].imshow(clean_224, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"Clean 224x224 ({class_name})", fontweight="bold")
    axes[0].axis("off")

    for i in range(1, 8):
        aug_img = denormalize_ct_tensor(aug_tf(tensor_3ch))
        axes[i].imshow(aug_img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[i].set_title(f"Train Augmentation #{i}", fontsize=10)
        axes[i].axis("off")

    fig.suptitle(f"Training-Only Augmentation Pipeline Preview — {sample_path.name}", fontsize=13, fontweight="bold")
    _finalize_fig(fig, save_path, show=show)


# ---------------------------------------------------------------------------
# 2. Model Comparison, ROC/PR Curves, and pCT Recall Optimization
# ---------------------------------------------------------------------------

def plot_training_curves_comparison(
    histories: Mapping[str, Dict[str, List[float]]],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Overlay validation loss, accuracy, pCT recall, and macro ROC-AUC curves across models."""
    if not histories:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    panels = [
        ("val_loss", "Validation Cross-Entropy Loss", "Loss"),
        ("val_acc", "Validation Accuracy", "Accuracy"),
        ("val_pct_recall", "Validation Positive CT (pCT) Recall", "pCT Recall"),
        ("val_roc_auc", "Validation Macro ROC-AUC (OVR)", "Macro ROC-AUC"),
    ]

    for ax, (metric_key, title, ylabel) in zip(axes.ravel(), panels):
        for idx, (model_key, hist) in enumerate(histories.items()):
            vals = hist.get(metric_key, [])
            if not vals:
                continue
            label = MODEL_DISPLAY_NAMES.get(model_key, model_key)
            epochs = np.arange(1, len(vals) + 1)
            ax.plot(
                epochs,
                vals,
                marker="o",
                markersize=4,
                linewidth=2.0,
                color=MODEL_COLORS[idx % len(MODEL_COLORS)],
                label=label,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Training Progression Comparison Across Models (Validation Set)", fontsize=13.5, fontweight="bold")
    _finalize_fig(fig, save_path, show=show)


def plot_model_comparison_bar(
    comparison_rows: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Bar chart comparing Accuracy, Macro F1, Macro ROC-AUC, pCT Recall (Argmax vs Tuned), and pCT Precision."""
    if not comparison_rows:
        return

    names = [MODEL_DISPLAY_NAMES.get(r["model"], r["model"]) for r in comparison_rows]
    x = np.arange(len(names))

    metrics_left = [
        ("accuracy", "Accuracy", "#2563eb"),
        ("macro_f1", "Macro F1", "#059669"),
        ("roc_auc_macro", "Macro ROC-AUC", "#7c3aed"),
    ]
    metrics_right = [
        ("pct_recall", "pCT Recall (Argmax)", "#f59e0b"),
        ("tuned_pct_recall", "pCT Recall (Tuned)", "#dc2626"),
        ("pct_precision", "pCT Precision (Argmax)", "#0891b2"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    width = 0.24

    for ax, specs, title in [
        (axes[0], metrics_left, "Overall Classification Quality (Held-Out Test)"),
        (axes[1], metrics_right, "Positive CT (pCT) Screening Performance"),
    ]:
        for offset_idx, (key, label, color) in enumerate(specs):
            vals = [float(row.get(key, np.nan)) for row in comparison_rows]
            bars = ax.bar(x + (offset_idx - 1) * width, vals, width=width, label=label, color=color, edgecolor="#111827", linewidth=0.6)
            for bar, val in zip(bars, vals):
                if np.isfinite(val):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() + 0.008,
                        f"{val:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        rotation=45,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=16, ha="right", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0.0, 1.25)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.3)

    _finalize_fig(fig, save_path, show=show)


def plot_roc_and_pr_curves(
    test_results: Mapping[str, Dict[str, Any]],
    classes: Sequence[str] = CLASSES,
    pct_idx: int = 2,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot per-class OVR ROC curves (primary model) + cross-model pCT ROC & Precision-Recall curves."""
    if not test_results:
        return

    primary_key = "resnet50" if "resnet50" in test_results else next(iter(test_results))
    primary = test_results[primary_key]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel 1: Per-class OVR ROC for primary model
    for c_idx, cls_name in enumerate(classes):
        y_bin = (primary["targets"] == c_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, primary["probs"][:, c_idx])
        cls_auc = auc(fpr, tpr)
        axes[0].plot(
            fpr,
            tpr,
            linewidth=2.2,
            color=CLASS_COLORS.get(cls_name, "#111827"),
            label=f"{cls_name} (AUC = {cls_auc:.4f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title(f"Per-Class ROC (OVR): {MODEL_DISPLAY_NAMES.get(primary_key, primary_key)}", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.25, linestyle="--")
    axes[0].legend(loc="lower right", frameon=True, fontsize=9)

    # Panel 2: Cross-model pCT ROC
    for idx, (m_key, res) in enumerate(test_results.items()):
        y_pct = (res["targets"] == pct_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_pct, res["probs"][:, pct_idx])
        m_auc = auc(fpr, tpr)
        axes[1].plot(
            fpr,
            tpr,
            linewidth=2.1,
            color=MODEL_COLORS[idx % len(MODEL_COLORS)],
            label=f"{MODEL_DISPLAY_NAMES.get(m_key, m_key)} ({m_auc:.4f})",
        )
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title("pCT One-vs-Rest ROC Comparison", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (pCT Recall)")
    axes[1].grid(alpha=0.25, linestyle="--")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.3)

    # Panel 3: Cross-model pCT Precision-Recall
    for idx, (m_key, res) in enumerate(test_results.items()):
        y_pct = (res["targets"] == pct_idx).astype(int)
        prec, rec, _ = precision_recall_curve(y_pct, res["probs"][:, pct_idx])
        pr_auc = auc(rec, prec)
        axes[2].plot(
            rec,
            prec,
            linewidth=2.1,
            color=MODEL_COLORS[idx % len(MODEL_COLORS)],
            label=f"{MODEL_DISPLAY_NAMES.get(m_key, m_key)} (PR-AUC={pr_auc:.4f})",
        )
    axes[2].set_title("pCT Precision-Recall Comparison", fontweight="bold")
    axes[2].set_xlabel("pCT Recall (Sensitivity)")
    axes[2].set_ylabel("pCT Precision (PPV)")
    axes[2].grid(alpha=0.25, linestyle="--")
    axes[2].legend(loc="lower left", frameon=True, fontsize=8.3)

    _finalize_fig(fig, save_path, show=show)


def plot_pct_threshold_sweep(
    sweep_data: Dict[str, Any],
    model_name: str,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Visualize validation pCT threshold tuning trade-offs (Recall vs Precision vs Accuracy)."""
    t = sweep_data["thresholds"]
    best_t = sweep_data["best_fbeta_threshold"]

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.plot(t, sweep_data["pct_recall"], label="pCT Recall", color="#dc2626", linewidth=2.4)
    ax.plot(t, sweep_data["pct_precision"], label="pCT Precision", color="#2563eb", linewidth=2.2)
    ax.plot(t, sweep_data["pct_fbeta"], label="pCT F2-Score (Recall-Weighted)", color="#7c3aed", linewidth=2.0, linestyle="--")
    ax.plot(t, sweep_data["accuracy"], label="Overall Accuracy", color="#059669", linewidth=2.0)

    ax.axvline(best_t, color="#111827", linestyle=":", linewidth=2.0, label=f"Selected Threshold = {best_t:.2f}")
    ax.set_title(f"Validation pCT Threshold Tuning — {MODEL_DISPLAY_NAMES.get(model_name, model_name)}", fontweight="bold")
    ax.set_xlabel("pCT Softmax Probability Override Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0.4, 1.03)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", frameon=True)

    _finalize_fig(fig, save_path, show=show)


# ---------------------------------------------------------------------------
# 3. Confusion Matrices & Error Analysis
# ---------------------------------------------------------------------------

def plot_confusion_matrices(
    test_results: Mapping[str, Dict[str, Any]],
    classes: Sequence[str] = CLASSES,
    normalized: bool = False,
    title_prefix: str = "Test Confusion Matrix",
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot confusion matrices side-by-side for every evaluated model."""
    n_models = len(test_results)
    if n_models == 0:
        return

    fig, axes = plt.subplots(1, n_models, figsize=(4.6 * n_models, 4.4))
    if n_models == 1:
        axes = [axes]

    for ax, (m_key, res) in zip(axes, test_results.items()):
        cm = res["confusion_matrix"].astype(np.float64)
        if normalized:
            row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            disp = cm / row_sums
            vmax = 1.0
        else:
            disp = cm
            vmax = float(cm.max()) if cm.size else 1.0

        im = ax.imshow(disp, cmap="Blues", vmin=0.0, vmax=vmax)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, fontweight="bold")
        ax.set_yticklabels(classes, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(MODEL_DISPLAY_NAMES.get(m_key, m_key), fontsize=10.5, fontweight="bold")

        thresh = vmax * 0.55
        for i in range(len(classes)):
            for j in range(len(classes)):
                val_text = f"{disp[i, j]*100:.1f}%\n({int(cm[i, j])})" if normalized else f"{int(cm[i, j])}"
                color = "white" if disp[i, j] > thresh else "black"
                ax.text(j, i, val_text, ha="center", va="center", color=color, fontsize=8.8)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title_prefix, fontsize=13, fontweight="bold", y=1.03)
    _finalize_fig(fig, save_path, show=show)


def plot_pct_error_breakdown(
    error_breakdowns: Mapping[str, Dict[str, Any]],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Visualize pCT False Negatives (missed COVID) and pCT False Positives across models."""
    if not error_breakdowns:
        return

    keys = list(error_breakdowns.keys())
    labels = [MODEL_DISPLAY_NAMES.get(k, k) for k in keys]
    fn_nct = [error_breakdowns[k]["pct_fn_breakdown"].get("nCT", 0) for k in keys]
    fn_nict = [error_breakdowns[k]["pct_fn_breakdown"].get("NiCT", 0) for k in keys]
    fp_nct = [error_breakdowns[k]["pct_fp_breakdown"].get("nCT", 0) for k in keys]
    fp_nict = [error_breakdowns[k]["pct_fp_breakdown"].get("NiCT", 0) for k in keys]

    x = np.arange(len(keys))
    w = 0.34

    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.bar(x - w / 2, fn_nct, width=w, label="pCT FN -> pred nCT (Missed COVID)", color="#dc2626")
    ax.bar(x - w / 2, fn_nict, width=w, bottom=fn_nct, label="pCT FN -> pred NiCT (Missed COVID)", color="#f87171")
    ax.bar(x + w / 2, fp_nct, width=w, label="pCT FP <- true nCT (False Alarm)", color="#2563eb")
    ax.bar(x + w / 2, fp_nict, width=w, bottom=fp_nct, label="pCT FP <- true NiCT (False Alarm)", color="#93c5fd")

    for i in range(len(keys)):
        tot_fn = fn_nct[i] + fn_nict[i]
        tot_fp = fp_nct[i] + fp_nict[i]
        ax.text(x[i] - w / 2, tot_fn + 1, f"FN:{tot_fn}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(x[i] + w / 2, tot_fp + 1, f"FP:{tot_fp}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=14, ha="right", fontweight="bold")
    ax.set_ylabel("Number of Test CT Scans")
    ax.set_title("Positive CT (pCT) False Negative & False Positive Breakdown", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8.8)

    _finalize_fig(fig, save_path, show=show)


def plot_error_gallery(
    error_items: Sequence[Dict[str, Any]],
    title: str,
    classes: Sequence[str] = CLASSES,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Display misclassified CT scans with true label, predicted label, and softmax probabilities."""
    if not error_items:
        return

    n = len(error_items)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.1 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, item in zip(axes_flat, error_items):
        mat = load_512_grayscale_matrix(item["path"]).numpy()
        probs = item["probs"]
        prob_str = ", ".join(f"{c}:{probs[i]:.2f}" for i, c in enumerate(classes))
        ax.imshow(mat, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"{item['tag']}\n{item['path'].name}\n[{prob_str}]",
            fontsize=8.8,
            fontweight="bold",
        )
        ax.axis("off")

    for ax in axes_flat[len(error_items):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    _finalize_fig(fig, save_path, show=show)


# ---------------------------------------------------------------------------
# 4. Grad-CAM Interpretability Visualizations
# ---------------------------------------------------------------------------

def plot_gradcam_grid(
    model: torch.nn.Module,
    model_name: str,
    sample_items: Sequence[Dict[str, Any]],
    device: torch.device,
    classes: Sequence[str] = CLASSES,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Render Original CT | Grad-CAM Heatmap | Overlay rows for selected samples."""
    if not sample_items:
        return

    eval_tf = build_rgb_224_transform()
    target_layer = get_gradcam_target_layer(model, model_name)

    fig, axes = plt.subplots(len(sample_items), 3, figsize=(10.5, 3.2 * len(sample_items)))
    if len(sample_items) == 1:
        axes = np.expand_dims(axes, axis=0)

    with GradCAM(model, target_layer) as cam_engine:
        for r, item in enumerate(sample_items):
            mat_512 = load_512_grayscale_matrix(item["path"])
            tensor_224 = eval_tf(mat_512.unsqueeze(0).repeat(3, 1, 1)).to(device)
            cam_map, probs, pred_cls = cam_engine.generate(tensor_224, target_class=item.get("cam_class"))
            img_gray = denormalize_ct_tensor(tensor_224)

            true_name = classes[item["true_idx"]]
            pred_name = classes[pred_cls]
            tag = item.get("tag", f"True:{true_name} / Pred:{pred_name}")

            axes[r, 0].imshow(img_gray, cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, 0].set_title(f"{tag}\n{item['path'].name}", fontsize=9, fontweight="bold")
            axes[r, 0].axis("off")

            axes[r, 1].imshow(cam_map, cmap="jet", vmin=0.0, vmax=1.0)
            axes[r, 1].set_title(f"Grad-CAM (target={classes[item.get('cam_class', pred_cls)]})", fontsize=9)
            axes[r, 1].axis("off")

            axes[r, 2].imshow(img_gray, cmap="gray", vmin=0.0, vmax=1.0)
            axes[r, 2].imshow(cam_map, cmap="jet", alpha=np.clip(cam_map * 0.65, 0.0, 0.65), vmin=0.0, vmax=1.0)
            axes[r, 2].set_title(f"Overlay | P({pred_name})={probs[pred_cls]:.2f}", fontsize=9)
            axes[r, 2].axis("off")

    fig.suptitle(
        f"Grad-CAM Interpretability — {MODEL_DISPLAY_NAMES.get(model_name, model_name)}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    _finalize_fig(fig, save_path, show=show)


def plot_cross_model_gradcam(
    models_dict: Mapping[str, torch.nn.Module],
    sample_items: Sequence[Dict[str, Any]],
    device: torch.device,
    classes: Sequence[str] = CLASSES,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Compare Grad-CAM overlays side-by-side across multiple CNN architectures on the same CT scans."""
    if not models_dict or not sample_items:
        return

    eval_tf = build_rgb_224_transform()
    n_rows = len(sample_items)
    n_cols = 1 + len(models_dict)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    # First column: clean CT scans
    tensors_224: List[torch.Tensor] = []
    grays: List[np.ndarray] = []
    for r, item in enumerate(sample_items):
        mat_512 = load_512_grayscale_matrix(item["path"])
        t224 = eval_tf(mat_512.unsqueeze(0).repeat(3, 1, 1)).to(device)
        tensors_224.append(t224)
        gray = denormalize_ct_tensor(t224)
        grays.append(gray)
        axes[r, 0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
        axes[r, 0].set_title(f"Original ({classes[item['true_idx']]})\n{item['path'].name}", fontsize=9, fontweight="bold")
        axes[r, 0].axis("off")

    for c_offset, (m_key, model) in enumerate(models_dict.items(), start=1):
        target_layer = get_gradcam_target_layer(model, m_key)
        with GradCAM(model, target_layer) as cam_engine:
            for r, item in enumerate(sample_items):
                cam_map, probs, pred_cls = cam_engine.generate(
                    tensors_224[r],
                    target_class=item.get("cam_class", item["true_idx"]),
                )
                axes[r, c_offset].imshow(grays[r], cmap="gray", vmin=0.0, vmax=1.0)
                axes[r, c_offset].imshow(cam_map, cmap="jet", alpha=np.clip(cam_map * 0.65, 0.0, 0.65), vmin=0.0, vmax=1.0)
                pred_name = classes[pred_cls]
                axes[r, c_offset].set_title(
                    f"{MODEL_DISPLAY_NAMES.get(m_key, m_key)}\nPred:{pred_name} ({probs[pred_cls]:.2f})",
                    fontsize=8.5,
                    fontweight="bold" if r == 0 else "normal",
                )
                axes[r, c_offset].axis("off")

    fig.suptitle("Cross-Model Grad-CAM Attention Comparison on Identical Test Scans", fontsize=13.5, fontweight="bold", y=1.01)
    _finalize_fig(fig, save_path, show=show)
