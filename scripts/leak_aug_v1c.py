"""
leak_aug_v1c.py - The "augmented MOD, group split" row of the leak experiment (Figure 2) on split v1c.

Same recipe as scripts/leak_experiment.py (DINOv2-base, 30 epochs, lr 3e-4, backbone x0.1, seed 42, 7 classes):
every original photo + its 9 deterministic augmented copies, split by the photo's split v1c side. The other split
v1c rows of Figure 2 are the seed-42 DINOv2-base runs of the v1c sweep (rel_v1c, honest_v1c), trained the same way.

Writes the augmented copies and aug_group.csv to data/mouth/leak_experiment_v1c/ (the split v1 files in
data/mouth/leak_experiment/ are not touched), the model to models/paper_leak_v1c/aug_group_v1c_7cls/, and its
metrics and predictions (no images, no weights) to results/paper/leak_v1c/runs/aug_group_v1c_7cls/.
Resumable: run it again after a stop and training continues from the last finished epoch.

Usage (repo root):  python scripts/leak_aug_v1c.py
"""

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import leak_experiment as le  # noqa: E402

DATA = os.path.join(REPO, "data", "mouth", "mod")
SPLIT = os.path.join(DATA, "split_v1c", "split.csv")
WORK = os.path.join(REPO, "data", "mouth", "leak_experiment_v1c")
OUT = os.path.join(REPO, "models", "paper_leak_v1c", "aug_group_v1c_7cls")
RES = os.path.join(REPO, "results", "paper", "leak_v1c", "runs", "aug_group_v1c_7cls")


def main():
    csvs = le.prepare_splits(DATA, SPLIT, WORK, 9, 42, {})
    if not os.path.exists(os.path.join(OUT, "test_predictions.csv")):
        cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", DATA,
               "--split", csvs["aug_group"], "--out", OUT, "--arch", "dinov2_base", "--epochs", "30",
               "--lr", "3e-4", "--backbone-lr-mult", "0.1", "--resume",
               "--note", "paper leak experiment on split v1c: augmented MOD, group split, 7 classes"]
        subprocess.run(cmd, check=True)
    os.makedirs(RES, exist_ok=True)
    for fn in ("metrics.json", "test_report.txt", "test_predictions.csv", "history.csv"):
        if os.path.exists(os.path.join(OUT, fn)):
            shutil.copy2(os.path.join(OUT, fn), os.path.join(RES, fn))
    shutil.copy2(csvs["aug_group"], os.path.join(RES, "aug_group.csv"))
    print(f"done: results in {RES}")


if __name__ == "__main__":
    main()
