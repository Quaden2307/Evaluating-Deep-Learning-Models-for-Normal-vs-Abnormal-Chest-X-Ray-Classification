"""Download a small local test subset of NIH ChestX-ray14 for pipeline development.

Pulls the official 5% sample (nih-chest-xrays/sample, ~5,600 images) from Kaggle and
lays the PNGs out flat under data/images/ to match the local layout in src/config.py.
Optionally trims to a patient-grouped, class-balanced subset for an even smaller footprint.

Prereqs:
  1. pip install kaggle
  2. A Kaggle API token at ~/.kaggle/kaggle.json (Kaggle -> Settings -> Create New Token)

Run from the repo root:
  python scripts/download_sample.py                 # keep all ~5,600 sample images (~4 GB)
  python scripts/download_sample.py --n-patients 400  # smaller, class-balanced slice
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = REPO_ROOT / "data" / "images"
DATASET = "nih-chest-xrays/sample"


def check_kaggle():
    if shutil.which("kaggle") is None:
        sys.exit("kaggle CLI not found. Run:  pip install kaggle")
    if not (Path.home() / ".kaggle" / "kaggle.json").exists():
        sys.exit(
            "Kaggle API token not found at ~/.kaggle/kaggle.json.\n"
            "Create one at https://www.kaggle.com/settings -> 'Create New Token', then:\n"
            "  mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
        )


def select_images(labels_csv: Path, n_patients):
    df = pd.read_csv(labels_csv)
    if n_patients is None:
        return set(df["Image Index"])
    # Choose whole patients (never split one across the subset) and keep the two
    # classes balanced, so the trimmed set can still exercise patient-grouped splits.
    df["abnormal"] = (df["Finding Labels"] != "No Finding").astype(int)
    by_patient = df.groupby("Patient ID")["abnormal"].max()
    abnormal = by_patient[by_patient == 1].index.tolist()
    normal = by_patient[by_patient == 0].index.tolist()
    half = n_patients // 2
    chosen = set(abnormal[:half]) | set(normal[: n_patients - half])
    return set(df[df["Patient ID"].isin(chosen)]["Image Index"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--n-patients",
        type=int,
        default=None,
        help="Keep images from only this many patients (class-balanced). Omit to keep all ~5,600.",
    )
    args = ap.parse_args()

    check_kaggle()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        print(f"Downloading {DATASET} ...")
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(tmp), "--unzip"],
            check=True,
        )

        pngs = {p.name: p for p in tmp.rglob("*.png")}
        labels_csv = next(tmp.rglob("*labels*.csv"), None) or next(tmp.rglob("*.csv"))
        wanted = select_images(labels_csv, args.n_patients) & set(pngs)

        print(f"Copying {len(wanted)} images -> {IMAGES_DIR} ...")
        for name in wanted:
            shutil.copy2(pngs[name], IMAGES_DIR / name)

    total = len(list(IMAGES_DIR.glob("*.png")))
    print(f"Done. {total} images now under data/images/")


if __name__ == "__main__":
    main()
