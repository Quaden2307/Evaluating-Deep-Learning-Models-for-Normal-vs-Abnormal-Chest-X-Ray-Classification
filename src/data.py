"""NIH ChestX-ray14 loading, binarization, and patient-grouped splits.

Expected layout under DATA_DIR:
    data/Data_Entry_2017.csv      (official label CSV from NIH)
    data/images/*.png             (all images flat in one folder, or nested)

Binarization rule:
    "No Finding"           -> 0 (normal)
    anything else          -> 1 (abnormal)

Splits are stratified by binary label and grouped by Patient ID so the same
patient never appears in more than one split. This is non-negotiable for
medical imaging — random splits leak signal across train/val/test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import Config


def load_labels(labels_csv: Path) -> pd.DataFrame:
    """Read the NIH CSV and add a binary 'abnormal' column."""
    df = pd.read_csv(labels_csv)
    # NIH columns of interest: "Image Index", "Finding Labels", "Patient ID"
    df["abnormal"] = (df["Finding Labels"].str.strip() != "No Finding").astype(int)
    return df


def patient_grouped_split(
    df: pd.DataFrame,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by Patient ID so no patient appears in two splits.

    Returns (train_df, val_df, test_df). Approximately stratified by class
    rate at the patient level.
    """
    rng = np.random.default_rng(seed)
    # Patient-level label = max(abnormal across their images), so any
    # abnormal image makes the patient an "abnormal" patient for stratification.
    patient_labels = df.groupby("Patient ID")["abnormal"].max().reset_index()

    def split_one_class(pids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng.shuffle(pids)
        n = len(pids)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        return pids[: n - n_val - n_test], pids[n - n_val - n_test : n - n_test], pids[n - n_test :]

    pos = patient_labels.loc[patient_labels["abnormal"] == 1, "Patient ID"].to_numpy()
    neg = patient_labels.loc[patient_labels["abnormal"] == 0, "Patient ID"].to_numpy()

    train_pos, val_pos, test_pos = split_one_class(pos)
    train_neg, val_neg, test_neg = split_one_class(neg)

    train_ids = np.concatenate([train_pos, train_neg])
    val_ids = np.concatenate([val_pos, val_neg])
    test_ids = np.concatenate([test_pos, test_neg])

    return (
        df[df["Patient ID"].isin(train_ids)].reset_index(drop=True),
        df[df["Patient ID"].isin(val_ids)].reset_index(drop=True),
        df[df["Patient ID"].isin(test_ids)].reset_index(drop=True),
    )


def build_transforms(cfg: Config, train: bool) -> transforms.Compose:
    base = [
        transforms.Resize((cfg.image_size, cfg.image_size)),
    ]
    if train:
        base += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    base += [
        transforms.Grayscale(num_output_channels=3),  # 1ch X-ray -> 3ch for pretrained backbones
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
    ]
    return transforms.Compose(base)


class ChestXrayDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: Path, transform: Optional[transforms.Compose] = None):
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = self.images_dir / row["Image Index"]
        image = Image.open(img_path).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(row["abnormal"], dtype=torch.float32)
        return image, label
