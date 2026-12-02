from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from preprocessing import CLASSES
except ImportError:
    from src.preprocessing import CLASSES


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    classes: Sequence[str] = CLASSES,
    pct_idx: int = 2,
) -> Dict[str, Any]:
    """Evaluate a model on a DataLoader and return comprehensive metrics and predictions."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    non_blocking = device.type == "cuda"

    _sync_device(device)
    t0 = time.perf_counter()

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)

        logits = model(inputs)
        loss = criterion(logits, targets)
        probs = F.softmax(logits, dim=-1)

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        all_probs.append(probs.detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())

    _sync_device(device)
    elapsed_sec = time.perf_counter() - t0

    probs_arr = np.concatenate(all_probs, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    preds_arr = np.argmax(probs_arr, axis=1)

    return summarize_predictions(
        targets=targets_arr,
        probs=probs_arr,
        preds=preds_arr,
        loss=total_loss / max(total_samples, 1),
        elapsed_sec=elapsed_sec,
        classes=classes,
        pct_idx=pct_idx,
    )


def summarize_predictions(
    targets: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    loss: float = 0.0,
    elapsed_sec: float = 0.0,
    classes: Sequence[str] = CLASSES,
    pct_idx: int = 2,
) -> Dict[str, Any]:
    """Compute classification accuracy, per-class P/R/F1, ROC-AUC, and confusion matrix."""
    n_classes = len(classes)
    label_indices = list(range(n_classes))

    acc = float(accuracy_score(targets, preds))
    prec, rec, f1, support = precision_recall_fscore_support(
        targets, preds, labels=label_indices, zero_division=0
    )

    present_classes = np.unique(targets)
    if len(present_classes) == n_classes:
        roc_auc_macro = float(
            roc_auc_score(targets, probs, multi_class="ovr", average="macro")
        )
        roc_auc_per_class = roc_auc_score(
            targets, probs, multi_class="ovr", average=None
        )
    else:
        roc_auc_macro = float("nan")
        roc_auc_per_class = np.full(n_classes, np.nan, dtype=np.float64)

    cm = confusion_matrix(targets, preds, labels=label_indices)
    report_str = classification_report(
        targets, preds, target_names=list(classes), digits=4, zero_division=0
    )

    n_samples = max(len(targets), 1)
    return {
        "loss": float(loss),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "support": support,
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=np.maximum(support, 1))),
        "pct_recall": float(rec[pct_idx]),
        "pct_precision": float(prec[pct_idx]),
        "pct_f1": float(f1[pct_idx]),
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_per_class": roc_auc_per_class,
        "confusion_matrix": cm,
        "classification_report": report_str,
        "probs": probs,
        "preds": preds,
        "targets": targets,
        "elapsed_sec": float(elapsed_sec),
        "ms_per_image": float((elapsed_sec * 1000.0) / n_samples),
    }


def predict_with_pct_threshold(
    probs: np.ndarray,
    pct_idx: int,
    pct_threshold: float,
) -> np.ndarray:
    """Override argmax with pCT whenever P(pCT) >= pct_threshold."""
    preds = np.argmax(probs, axis=1).copy()
    preds[probs[:, pct_idx] >= pct_threshold] = pct_idx
    return preds


def sweep_pct_threshold(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    pct_idx: int = 2,
    classes: Sequence[str] = CLASSES,
    thresholds: np.ndarray | None = None,
    beta: float = 2.0,
    min_recall_target: float = 0.95,
) -> Dict[str, Any]:
    """
    Sweep pCT probability thresholds on the validation set to optimize pCT recall
    via F-beta (default beta=2.0) and also locate the threshold hitting `min_recall_target`.
    """
    if thresholds is None:
        thresholds = np.round(np.linspace(0.10, 0.70, 61), 4)

    n_classes = len(classes)
    label_indices = list(range(n_classes))

    recalls, precisions, f1s, fbetas, accs, macro_f1s = [], [], [], [], [], []
    best_fbeta = -1.0
    best_thresh = 0.50

    for thresh in thresholds:
        preds_t = predict_with_pct_threshold(val_probs, pct_idx, float(thresh))
        acc_t = float(accuracy_score(val_targets, preds_t))
        prec_t, rec_t, f1_t, _ = precision_recall_fscore_support(
            val_targets, preds_t, labels=label_indices, zero_division=0
        )
        p_pct = float(prec_t[pct_idx])
        r_pct = float(rec_t[pct_idx])
        f_pct = float(f1_t[pct_idx])
        fb = ((1.0 + beta**2) * p_pct * r_pct) / max(beta**2 * p_pct + r_pct, 1e-8)

        recalls.append(r_pct)
        precisions.append(p_pct)
        f1s.append(f_pct)
        fbetas.append(fb)
        accs.append(acc_t)
        macro_f1s.append(float(np.mean(f1_t)))

        if fb > best_fbeta:
            best_fbeta = fb
            best_thresh = float(thresh)

    recalls_arr = np.asarray(recalls)
    eligible = np.where(recalls_arr >= min_recall_target)[0]
    if len(eligible) > 0:
        # Highest threshold that still achieves >= min_recall_target (preserves highest precision)
        high_recall_idx = int(eligible[-1])
    else:
        high_recall_idx = int(np.argmax(recalls_arr))

    return {
        "thresholds": thresholds,
        "pct_recall": recalls_arr,
        "pct_precision": np.asarray(precisions),
        "pct_f1": np.asarray(f1s),
        "pct_fbeta": np.asarray(fbetas),
        "accuracy": np.asarray(accs),
        "macro_f1": np.asarray(macro_f1s),
        "best_fbeta_threshold": best_thresh,
        "best_fbeta_score": float(best_fbeta),
        "target_recall_threshold": float(thresholds[high_recall_idx]),
        "target_recall_value": float(recalls_arr[high_recall_idx]),
    }


def compute_error_breakdown(
    targets: np.ndarray,
    preds: np.ndarray,
    classes: Sequence[str] = CLASSES,
    pct_idx: int = 2,
) -> Dict[str, Any]:
    """Compute TP, FP, FN, TN per class plus detailed pCT false-negative / false-positive splits."""
    cm = confusion_matrix(targets, preds, labels=list(range(len(classes))))
    total = int(cm.sum())
    per_class: Dict[str, Dict[str, float]] = {}

    for i, cls_name in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = total - tp - fn - fp
        per_class[cls_name] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1),
            "specificity": tn / max(tn + fp, 1),
        }

    pct_fn_breakdown = {
        classes[j]: int(cm[pct_idx, j])
        for j in range(len(classes))
        if j != pct_idx
    }
    pct_fp_breakdown = {
        classes[i]: int(cm[i, pct_idx])
        for i in range(len(classes))
        if i != pct_idx
    }

    return {
        "confusion_matrix": cm,
        "per_class": per_class,
        "pct_fn_breakdown": pct_fn_breakdown,
        "pct_fp_breakdown": pct_fp_breakdown,
        "pct_fn_total": sum(pct_fn_breakdown.values()),
        "pct_fp_total": sum(pct_fp_breakdown.values()),
    }


def select_diagnostic_samples(
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    file_paths: Sequence[Path],
    classes: Sequence[str] = CLASSES,
    pct_idx: int = 2,
    max_errors: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Pick representative True Positives (per class) and highest-confidence
    pCT False Negatives & False Positives for Grad-CAM and error galleries.
    """
    tp_items: List[Dict[str, Any]] = []
    for cls_idx, cls_name in enumerate(classes):
        matches = np.where((targets == cls_idx) & (preds == cls_idx))[0]
        if len(matches) > 0:
            best_idx = int(matches[np.argmax(probs[matches, cls_idx])])
            tp_items.append(
                {
                    "index": best_idx,
                    "path": file_paths[best_idx],
                    "true_idx": int(targets[best_idx]),
                    "pred_idx": int(preds[best_idx]),
                    "probs": probs[best_idx],
                    "tag": f"{cls_name} True Positive",
                }
            )

    # pCT False Negatives: true is pCT, predicted != pCT (sorted by lowest P(pCT) / highest wrong confidence)
    fn_mask = (targets == pct_idx) & (preds != pct_idx)
    fn_indices = np.where(fn_mask)[0]
    if len(fn_indices) > 0:
        fn_order = fn_indices[np.argsort(-probs[fn_indices].max(axis=1))]
    else:
        fn_order = np.array([], dtype=int)

    pct_fn_items = [
        {
            "index": int(idx),
            "path": file_paths[int(idx)],
            "true_idx": int(targets[int(idx)]),
            "pred_idx": int(preds[int(idx)]),
            "probs": probs[int(idx)],
            "tag": f"pCT FN (pred {classes[int(preds[int(idx)])]})",
        }
        for idx in fn_order[:max_errors]
    ]

    # pCT False Positives: true != pCT, predicted == pCT (sorted by highest P(pCT))
    fp_mask = (targets != pct_idx) & (preds == pct_idx)
    fp_indices = np.where(fp_mask)[0]
    if len(fp_indices) > 0:
        fp_order = fp_indices[np.argsort(-probs[fp_indices, pct_idx])]
    else:
        fp_order = np.array([], dtype=int)

    pct_fp_items = [
        {
            "index": int(idx),
            "path": file_paths[int(idx)],
            "true_idx": int(targets[int(idx)]),
            "pred_idx": int(preds[int(idx)]),
            "probs": probs[int(idx)],
            "tag": f"pCT FP (true {classes[int(targets[int(idx)])]})",
        }
        for idx in fp_order[:max_errors]
    ]

    return {
        "true_positives": tp_items,
        "pct_false_negatives": pct_fn_items,
        "pct_false_positives": pct_fp_items,
    }
