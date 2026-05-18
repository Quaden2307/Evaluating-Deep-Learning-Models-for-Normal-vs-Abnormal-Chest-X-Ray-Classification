"""Metrics, ROC, confusion matrix, threshold analysis.

Run after train.py has saved a checkpoint. Produces:
- results/{model}_metrics.json   (numbers for the paper's tables)
- results/{model}_roc.png        (ROC curve figure)
- results/{model}_confusion.png  (confusion matrix at default threshold)
- results/{model}_thresholds.csv (default / high-recall / Youden operating points)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import Config
from .data import ChestXrayDataset, build_transforms, load_labels, patient_grouped_split
from .models import build_model


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        all_logits.append(model(x).detach().cpu().numpy())
        all_labels.append(y.numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return probs, labels


def metrics_at_threshold(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(labels, preds).tolist()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "confusion_matrix": cm,  # [[TN, FP], [FN, TP]]
    }


def threshold_for_target_recall(labels: np.ndarray, probs: np.ndarray, target_recall: float) -> float:
    fpr, tpr, thresholds = roc_curve(labels, probs)
    # tpr is recall on the positive class. Pick the largest threshold whose recall >= target.
    valid = tpr >= target_recall
    if not valid.any():
        return float(thresholds.min())
    return float(thresholds[valid][-1])


def threshold_youden(labels: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


def plot_roc(labels, probs, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC — Normal vs Abnormal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_confusion(labels, probs, threshold: float, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Normal", "Abnormal"])
    ax.set_yticks([0, 1], ["Normal", "Abnormal"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    ax.set_title(f"Confusion @ threshold={threshold:.2f}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run(cfg: Config) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_labels(cfg.labels_csv)
    _, _, test_df = patient_grouped_split(df, cfg.val_frac, cfg.test_frac, cfg.seed)
    test_ds = ChestXrayDataset(test_df, cfg.images_dir, transform=build_transforms(cfg, train=False))
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True
    )

    model = build_model(cfg.model_name, pretrained=False).to(device)
    ckpt = cfg.results_dir / f"{cfg.model_name}_best.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))

    probs, labels = predict(model, test_loader, device)
    auc = float(roc_auc_score(labels, probs))

    rows = [
        metrics_at_threshold(labels, probs, cfg.default_threshold),
        metrics_at_threshold(labels, probs, threshold_for_target_recall(labels, probs, cfg.target_recall)),
        metrics_at_threshold(labels, probs, threshold_youden(labels, probs)),
    ]
    for row, name in zip(rows, ["default", f"recall>={cfg.target_recall}", "youden"]):
        row["operating_point"] = name

    pd.DataFrame(rows).to_csv(cfg.results_dir / f"{cfg.model_name}_thresholds.csv", index=False)
    with open(cfg.results_dir / f"{cfg.model_name}_metrics.json", "w") as f:
        json.dump({"auc": auc, "operating_points": rows}, f, indent=2)

    plot_roc(labels, probs, cfg.results_dir / f"{cfg.model_name}_roc.png")
    plot_confusion(labels, probs, cfg.default_threshold, cfg.results_dir / f"{cfg.model_name}_confusion.png")

    print(f"AUC: {auc:.4f}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run(Config())
