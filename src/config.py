"""Single source of paths and hyperparameters. Edit values here; do not hardcode in scripts."""

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass
class Config:
    # Paths
    images_dir: Path = DATA_DIR / "images"
    labels_csv: Path = DATA_DIR / "Data_Entry_2017.csv"
    results_dir: Path = RESULTS_DIR

    # Splits
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42

    # Preprocessing
    image_size: int = 224
    imagenet_mean: tuple = (0.485, 0.456, 0.406)
    imagenet_std: tuple = (0.229, 0.224, 0.225)

    # Training
    batch_size: int = 32
    num_workers: int = 4
    epochs: int = 20
    lr_head: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5

    # Model
    model_name: str = "densenet121"  # one of: "baseline_cnn", "densenet121", "resnet50"
    pretrained: bool = True
    freeze_backbone_epochs: int = 5

    # Evaluation
    default_threshold: float = 0.5
    target_recall: float = 0.95  # for the high-recall operating point

    # Logging
    log_every: int = 50  # batches
