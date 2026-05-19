# Evaluating Deep Learning Models for Normal vs Abnormal Chest X-Ray Classification

A research project around a chest X-ray binary classifier (normal vs abnormal) and a technical paper that goes alongside the code. Solo work, in progress.

## Status

As of May 2026: project scaffold is in place, NIH ChestX-ray14 dataset on hand, exploratory data analysis underway. No models trained yet. Paper drafts and experiment logs stay local until the work is further along.

This is also a learning project. I'm using it to actually understand how convolutional neural networks work end-to-end on a real dataset, and to get the evaluation side of medical ML right rather than just chasing a number.

## Approach

Binary classification: NIH's `No Finding` label maps to 0, any of the 14 disease labels maps to 1. The scope is intentionally narrow — the question is whether something looks off in the scan, not what it might be.

- **Dataset:** NIH ChestX-ray14, ~112,120 frontal-view chest X-rays.
- **Splits:** grouped by Patient ID so no patient appears in more than one split. Random splits inflate metrics in medical imaging.
- **Models:** a small CNN from scratch as a baseline, then DenseNet121 with ImageNet pretraining and fine-tuning.
- **Evaluation:** AUC plus a threshold analysis at three operating points (default 0.5, recall-optimized, and Youden's J). In a screening setting, false negatives are the worse failure mode, so the threshold story matters as much as the AUC.
- **Interpretability:** Grad-CAM applied to correct and incorrect predictions, watching for shortcut features (image markers, scanner artifacts) that would invalidate the model.

## What it isn't

This is research code. It is not a clinical tool. It does not diagnose any specific disease. It does not infer anything about a patient's lifestyle or behavior. It has been (or will be) evaluated on a single public dataset, with no external clinical validation.

I'm flagging that here because medical ML is full of overreach and I'd rather be explicit about scope than have someone read more into the numbers than the work supports.

## Layout

```
src/       core model code (skeleton during development; filled in as the work progresses)
data/      NIH dataset (not committed; ~45 GB)
results/   training outputs (not committed; regenerable from code + data + seed)
LICENSE    MIT
```

Detailed planning notes, paper drafts, and per-experiment logs live outside the repo while the work is in progress. They'll show up here once the project is mature enough to share.

## Note for visitors

There's no trained model or hosted demo yet. When there is, a link will go here. Until then, what's worth looking at is the methodology — the patient-grouped splits, the threshold analysis, the interpretability audit — rather than any headline number.
