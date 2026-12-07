"""Figures for the paper (no training, no images needed: reads results/paper/leak/leak.json).

  fig2_splits.png / .pdf    (a) the same model on four splits of MOD, test accuracy with 95% intervals over photos;
                            (b) the shipped test folder: test images with a copy in training vs the rest
  fig4_pipeline.png / .pdf  how the leakage-free split is built (hashing -> groups -> split -> evaluation)

Usage (repo root):  python scripts/paper_figures.py [--classes 7]
"""

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LEAKY, CLEAN = "#f47230", "#257de0"     # copies in train AND test / no copies (validated pair, labels on every bar)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID, "svg.fonttype": "none",
                     "pdf.fonttype": 42})

LABEL = {"aug_random": "Augmented MOD,\nrandom split (as published)",
         "shipped": "Kaggle folders\nas shipped",
         "honest": "Our group split\n(leakage-free)",
         "aug_group": "Augmented MOD,\ngroup split",
         "rel_shipped": "Released augmented MOD,\nits own folders (as published)",
         "rel_v1": "Released augmented MOD,\nregrouped by photo"}
ORDER = ["rel_shipped", "aug_random", "shipped", "honest", "aug_group", "rel_v1"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def hbar(ax, y, val, lo, hi, color, text):
    ax.barh(y, val, height=0.56, color=color, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    ax.text(min(hi, 1.0) + 0.015, y, text, va="center", ha="left", fontsize=8.5, color=INK)


def fig_splits(leak, nc, out):
    runs = {r["protocol"]: r for r in leak["runs"] if r["classes"] == nc}
    a = leak["audit"]["shipped"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6 if len(runs) <= 4 else 5.6), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.85})

    # (a) four splits
    order = [p for p in ORDER if p in runs]
    ys = list(range(len(order)))[::-1]
    for y, p in zip(ys, order):
        r = runs[p]
        lo, hi = r["test_accuracy_ci95"]
        leaky = (r.get("test_with_copy_in_train") or 0) > 0
        hbar(ax1, y, r["test_accuracy"], lo, hi, LEAKY if leaky else CLEAN, f"{100 * r['test_accuracy']:.1f}%")
        ax1.text(-0.02, y - 0.38, f"{r['n_test']} images / {r['test_photo_groups']} photos", ha="right", va="center",
                 fontsize=7, color=INK2, transform=ax1.get_yaxis_transform())
    ax1.set_yticks(ys, [LABEL[p] for p in order])
    ax1.set_xlim(0, 1.12)
    ax1.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("Test accuracy (95% CI, resampling photos)")
    ax1.set_title(f"(a) Same model, {len(order)} splits of MOD ({nc} classes)", loc="left", fontsize=10, color=INK)
    style(ax1)

    # (b) shipped test folder: leaked vs rest, with the honest split for reference
    sh, ho = runs["shipped"], runs["honest"]
    n_l = sh["test_with_copy_in_train"]
    n_r = sh["n_test"] - n_l
    k_l, k_r = round(sh["acc_with_copy"] * n_l), round(sh["acc_without_copy"] * n_r)
    rows = [(f"Shipped test images with\na copy in training (n={n_l})", k_l / n_l, *wilson(k_l, n_l), LEAKY),
            (f"Shipped test images\nwithout a copy (n={n_r})", k_r / n_r, *wilson(k_r, n_r), CLEAN),
            (f"Our group split\n(n={ho['n_test']})", ho["test_accuracy"], *ho["test_accuracy_ci95"], CLEAN)]
    ys = list(range(len(rows)))[::-1]
    for y, (lab, v, lo, hi, c) in zip(ys, rows):
        hbar(ax2, y, v, lo, hi, c, f"{100 * v:.1f}%")
    ax2.set_yticks(ys, [r[0] for r in rows])
    ax2.set_xlim(0, 1.12)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Test accuracy (95% CI)")
    ax2.set_title("(b) Shipped test folder: leaked vs not", loc="left", fontsize=10, color=INK)
    style(ax2)

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=LEAKY, label="Copies of the test photos are in training"),
                        Patch(color=CLEAN, label="No copies in training")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    fig.subplots_adjust(left=0.19, right=0.95, top=0.88, bottom=0.25)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, fill="#f5f5f5", edge="#bdbdbd", title_color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fill, ec=edge, lw=1))
    ax.text(x + w / 2, y + h - 0.04, title, ha="center", va="top", fontsize=9, weight="bold", color=title_color)
    ax.text(x + w / 2, y + h - 0.13, body, ha="center", va="top", fontsize=7.6, color=INK, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2,
                                                                  shrinkA=0, shrinkB=0))


def fig_pipeline(leak, out):
    a = leak["audit"]["shipped"]
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h, y = 0.17, 0.36, 0.6
    xs = [0.01, 0.21, 0.41, 0.61, 0.81]
    steps = [("1. MOD photos", f"{a['images']} files in the\nTraining / Validation /\nTesting folders\n(7 classes)"),
             ("2. Find copies", "MD5 (identical files)\n+ dHash on the central 80%,\nminimum over 8 flips /\nrotations, distance ≤ 6"),
             ("3. Group copies", "union-find: a photo and\nall its copies = 1 group\n15 identical files dropped\n→ 501 photos"),
             ("4. Split by group", "stratified by class,\nevery group on one side\ntrain 351 / val 76 /\ntest 74 photos"),
             ("5. Evaluate", "augment training only\n5-fold group CV (427)\nfor model choice;\ntest set used once")]
    for x, (t, b) in zip(xs, steps):
        box(ax, x, y, w, h, t, b)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, x0 + w + 0.012, y + h / 2, x1 - 0.012, y + h / 2)
    # audit branch under step 2-3
    bx, bw, bh, by = 0.21, 0.37, 0.3, 0.04
    box(ax, bx, by, bw, bh, "Audit of the shipped folders",
        f"{a['test_leaked']} of {a['test']} test images ({100 * a['test_leaked'] / a['test']:.0f}%) have a copy in "
        f"Training/Validation\n({a['test_leaked_identical']} identical, {a['test_leaked_near']} flipped / rotated / "
        f"near copies);\n{a['label_conflicts']} copy pairs carry different labels",
        fill="#fef1ea", edge=LEAKY)
    arrow(ax, xs[1] + w / 2, y - 0.02, xs[1] + w / 2, by + bh + 0.02)
    # what the published studies do, under steps 4-5
    box(ax, 0.61, by, 0.37, bh, "Published protocol (for contrast)",
        "augment all photos first (~5,000 images),\nthen split the images at random\n→ copies of one photo in train and test",
        fill="#fef1ea", edge=LEAKY)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leak", default=os.path.join("results", "paper", "leak", "leak.json"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "figures"))
    ap.add_argument("--classes", type=int, default=7, help="Which run set to plot in figure 2 (7 or 6)")
    args = ap.parse_args()
    with open(args.leak) as f:
        leak = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    fig_splits(leak, args.classes, os.path.join(args.out, "fig2_splits"))
    fig_pipeline(leak, os.path.join(args.out, "fig4_pipeline"))
    print(f"Saved fig2_splits and fig4_pipeline (.png, .pdf) to {args.out}")


if __name__ == "__main__":
    main()
