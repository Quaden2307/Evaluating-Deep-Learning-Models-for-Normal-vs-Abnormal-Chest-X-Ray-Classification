"""Training loop. Two-stage fine-tuning: head-only, then full network.

Usage (once data is in place):
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import ChestXrayDataset, build_transforms, load_labels, patient_grouped_split
from .models import build_model, set_backbone_trainable


def make_loaders(cfg: Config):
    df = load_labels(cfg.labels_csv)
    train_df, val_df, test_df = patient_grouped_split(df, cfg.val_frac, cfg.test_frac, cfg.seed)

    train_tf = build_transforms(cfg, train=True)
    eval_tf = build_transforms(cfg, train=False)

    train_ds = ChestXrayDataset(train_df, cfg.images_dir, transform=train_tf)
    val_ds = ChestXrayDataset(val_df, cfg.images_dir, transform=eval_tf)
    test_ds = ChestXrayDataset(test_df, cfg.images_dir, transform=eval_tf)

    common = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
        train_df,
    )


def compute_pos_weight(train_df) -> float:
    """For BCEWithLogitsLoss: weight on the positive (abnormal) class."""
    n_pos = int(train_df["abnormal"].sum())
    n_neg = int((1 - train_df["abnormal"]).sum())
    return n_neg / max(n_pos, 1)


@torch.no_grad()
def evaluate_auc(model, loader, device) -> tuple[float, float]:
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(y.numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs = 1.0 / (1.0 + np.exp(-logits))
    auc = roc_auc_score(labels, probs)
    # crude val loss for early stopping signal
    eps = 1e-7
    loss = -np.mean(labels * np.log(probs + eps) + (1 - labels) * np.log(1 - probs + eps))
    return float(auc), float(loss)


def train(cfg: Config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_loader, val_loader, test_loader, train_df = make_loaders(cfg)

    model = build_model(cfg.model_name, pretrained=cfg.pretrained).to(device)

    pos_weight = torch.tensor([compute_pos_weight(train_df)], device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Stage 1: head-only
    if cfg.model_name != "baseline_cnn":
        set_backbone_trainable(model, trainable=False)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr_head,
            weight_decay=cfg.weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_head, weight_decay=cfg.weight_decay)

    best_auc = -1.0
    epochs_since_improvement = 0
    history = []

    for epoch in range(cfg.epochs):
        # Switch to full fine-tuning after the freeze period
        if cfg.model_name != "baseline_cnn" and epoch == cfg.freeze_backbone_epochs:
            set_backbone_trainable(model, trainable=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_backbone, weight_decay=cfg.weight_decay)

        model.train()
        running_loss = 0.0
        n_seen = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
            pbar.set_postfix(loss=running_loss / n_seen)

        val_auc, val_loss = evaluate_auc(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": running_loss / n_seen, "val_auc": val_auc, "val_loss": val_loss})
        print(f"epoch {epoch}: val_auc={val_auc:.4f} val_loss={val_loss:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            epochs_since_improvement = 0
            torch.save(model.state_dict(), cfg.results_dir / f"{cfg.model_name}_best.pt")
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= cfg.early_stopping_patience:
                print("Early stopping.")
                break

    with open(cfg.results_dir / f"{cfg.model_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"Best val AUC: {best_auc:.4f}")
    return model, test_loader


if __name__ == "__main__":
    cfg = Config()
    train(cfg)
