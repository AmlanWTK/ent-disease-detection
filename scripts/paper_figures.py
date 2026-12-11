"""Figures for the paper (no training, no images needed: reads results/paper/leak/leak.json).

  fig2_splits.png / .pdf    (a) the same model on four splits of MOD, test accuracy with 95% intervals over photos;
                            (b) the shipped test folder: test images with a copy in training vs the rest
  fig3_coverage.png / .pdf  accuracy on answered test photos as low-confidence ones are skipped (v9c, v9 for comparison)
  fig4_pipeline.png / .pdf  how the leakage-free split is built (hashing -> groups -> split -> evaluation)
  fig5_sweep.png / .pdf     four networks x seeds on the released augmented MOD: its folders vs regrouped by photo
                            (only if results/paper/sweep/sweep.json exists: scripts/arch_sweep.py)
  fig6_external.png / .pdf  cancer-vs-rest AUROC of each model on the Sri Lankan photos, whole photo and lesion crop,
                            with patient-level 95% intervals (only if results/paper/external/zenodo/external.json exists)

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


def hbar(ax, y, val, lo, hi, color, text, fs=8.5):
    ax.barh(y, val, height=0.56, color=color, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    ax.text(min(hi, 1.0) + 0.015, y, text, va="center", ha="left", fontsize=fs, color=INK)


def fig_splits(leak, nc, out):
    with plt.rc_context({"font.size": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 7, "axes.labelsize": 7}):
        _fig_splits(leak, nc, out)


def _fig_splits(leak, nc, out):
    """Figure 2, 190 mm wide (one page width) at 300 dpi."""
    runs = {r["protocol"]: r for r in leak["runs"] if r["classes"] == nc}
    a = leak["audit"]["shipped"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.48, 2.9 if len(runs) <= 4 else 4.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.95})

    # (a) four splits
    order = [p for p in ORDER if p in runs]
    ys = list(range(len(order)))[::-1]
    for y, p in zip(ys, order):
        r = runs[p]
        lo, hi = r["test_accuracy_ci95"]
        leaky = (r.get("test_with_copy_in_train") or 0) > 0
        hbar(ax1, y, r["test_accuracy"], lo, hi, LEAKY if leaky else CLEAN, f"{100 * r['test_accuracy']:.1f}%", fs=6.5)
        ax1.text(-0.02, y - 0.40, f"{r['n_test']} images / {r['test_photo_groups']} photos", ha="right", va="center",
                 fontsize=5.5, color=INK2, transform=ax1.get_yaxis_transform())
    ax1.set_yticks(ys, [LABEL[p] for p in order])
    ax1.set_xlim(0, 1.12)
    ax1.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("Test accuracy (95% CI, resampling photos)")
    fig.text(0.01, 0.975, f"(a) Same model, {len(order)} splits of MOD ({nc} classes)", ha="left", va="top", fontsize=8,
             color=INK)
    style(ax1)

    # (b) shipped test folder: leaked vs rest, with the honest split for reference
    sh, ho = runs["shipped"], runs["honest"]
    n_l = sh["test_with_copy_in_train"]
    n_r = sh["n_test"] - n_l
    k_l, k_r = round(sh["acc_with_copy"] * n_l), round(sh["acc_without_copy"] * n_r)
    rows = [(f"Shipped test images with\na copy in training (n={n_l})", k_l / n_l, *wilson(k_l, n_l), LEAKY),
            (f"Shipped test images\nwithout a copy (n={n_r})", k_r / n_r, *wilson(k_r, n_r), CLEAN),
            (f"{LABEL['honest'].splitlines()[0]}\n(n={ho['n_test']})", ho["test_accuracy"], *ho["test_accuracy_ci95"], CLEAN)]
    ys = list(range(len(rows)))[::-1]
    for y, (lab, v, lo, hi, c) in zip(ys, rows):
        hbar(ax2, y, v, lo, hi, c, f"{100 * v:.1f}%", fs=6.5)
    ax2.set_yticks(ys, [r[0] for r in rows])
    ax2.set_xlim(0, 1.12)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Test accuracy (95% CI)")
    fig.text(ax2.get_position().x0 - 0.17, 0.975, "(b) Shipped test folder: leaked vs not", ha="left", va="top",
             fontsize=8, color=INK)
    style(ax2)

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=LEAKY, label="Copies of the test photos are in training"),
                        Patch(color=CLEAN, label="No copies in training")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=7)
    fig.subplots_adjust(left=0.215, right=0.97, top=0.92, bottom=0.17)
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
             ("5. Evaluate", "augment training only\n5-fold group CV (427)\nfor model choice;\nfixed test set,\nreuse reported (5.4)")]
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


SWEEP_ARCH = {"dinov2_base": "DINOv2-base", "vit_b_16": "ViT-B/16", "resnet50": "ResNet-50",
              "inception_resnet_v2": "InceptionResNetV2"}


def fig_sweep(sweep, out, regroup="rel_v1"):
    archs = [a for a in sweep["archs"] if any(r["arch"] == a for r in sweep["runs"])]
    pairs = [("rel_shipped", LEAKY, "Released folders (as published)"), (regroup, CLEAN, "Same files, regrouped by photo")]
    fig, ax = plt.subplots(figsize=(7.5, 0.75 * len(archs) + 1.4))
    ys = list(range(len(archs)))[::-1]
    for y, a in zip(ys, archs):
        for k, (p, c, _) in enumerate(pairs):
            xs = [r["test_accuracy"] for r in sweep["runs"] if r["arch"] == a and r["protocol"] == p]
            if not xs:
                continue
            yy = y + (0.14 if k == 0 else -0.14)
            ax.scatter(xs, [yy] * len(xs), s=64, color=c, edgecolor="white", linewidth=2, zorder=3)
            mean = sum(xs) / len(xs)
            ax.plot([mean, mean], [yy - 0.11, yy + 0.11], color=INK, lw=2, zorder=4)
            ax.text(max(xs) + 0.015, yy, f"{100 * mean:.1f}%", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(ys, [SWEEP_ARCH.get(a, a) for a in archs])
    vals = [r["test_accuracy"] for r in sweep["runs"] if r["arch"] in archs and r["protocol"] in ("rel_shipped", regroup)]
    lo = min(0.4, math.floor(10 * min(vals, default=0.4)) / 10)
    ax.set_xlim(lo, 1.08)
    ticks = [t / 10 for t in range(round(10 * lo), 11)]
    ax.set_xticks(ticks, [f"{100 * t:.0f}%" for t in ticks])
    ax.set_xlabel("Test accuracy (dots: seeds; bar: mean)")
    n_words = {1: "one network", 2: "two networks", 3: "three networks", 4: "four networks"}
    ax.set_title(f"Released augmented MOD: {n_words.get(len(archs), f'{len(archs)} networks')}, same recipe", loc="left", fontsize=10, color=INK)
    style(ax)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=t) for _, c, t in pairs], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    fig.subplots_adjust(left=0.2, right=0.95, top=0.88, bottom=0.3 if len(archs) <= 2 else 0.2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)


EXT_MODELS = [("mouth_mod_v9_dinov2_base_x10", "v9 (development, split v1)", False),
              ("mouth_mod_v7_dinov2_base", "v7 (development, split v1)", False),
              ("honest_6cls", "Our group split v1", False),
              ("rel_v1_6cls", "Released files, regrouped by split v1", False),
              ("rel_shipped_6cls", "Released folders (99.6% on its test)", True),
              ("aug_random_6cls", "Augmented, random split (99.9%)", True)]


def fig_external(ext, out):
    res = {(r["model"], r["view"]): r for r in ext["results"]}
    rows = [m for m in EXT_MODELS if any((m[0], v) in res for v in ("whole", "crop"))]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rows) + 1.5))
    ys = list(range(len(rows)))[::-1]
    for y, (key, _, leaky) in zip(ys, rows):
        c = LEAKY if leaky else CLEAN
        for k, (view, marker) in enumerate((("whole", "o"), ("crop", "D"))):
            r = res.get((key, view))
            if r is None or r["point"].get("auroc") is None:
                continue
            v, (lo, hi) = r["point"]["auroc"], r["ci95"]["auroc"]
            yy = y + (0.13 if k == 0 else -0.13)
            ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, elinewidth=1.1, capsize=2.5, zorder=2)
            ax.scatter([v], [yy], s=52 if marker == "o" else 40, marker=marker, color=c, edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.text(hi + 0.006, yy, f"{v:.3f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(ys, [t for _, t, _ in rows])
    ax.set_xlim(0.65, 0.97)
    ax.set_xlabel("Cancer vs everything else, AUROC (95% interval over patients)")
    n = ext.get("n_images")
    ax.set_title(f"External test: {n:,} Sri Lankan phone photos" if n else "External test", loc="left", fontsize=10,
                 color=INK)
    style(ax)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=CLEAN, label="trained without leakage"), Patch(color=LEAKY, label="trained on a leaky split"),
               Line2D([], [], marker="o", ls="", color=INK2, label="whole photo"),
               Line2D([], [], marker="D", ls="", color=INK2, label="lesion crop")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=8)
    fig.subplots_adjust(left=0.32, right=0.95, top=0.9, bottom=0.2)
    for ext_ in ("png", "pdf"):
        fig.savefig(f"{out}.{ext_}", dpi=300)
    plt.close(fig)


def fig_graphical_abstract(leak, sweep, out):
    """One-panel summary for the journal's graphical abstract: same files, two splits, two scores."""
    import matplotlib.patches as mp
    runs = {r["protocol"]: r for r in leak["runs"] if r["classes"] == 7}
    gaps = [g for d in (sweep or {}).get("gaps", {}).values() for g in d.values()]
    fig = plt.figure(figsize=(13.3, 5.3))
    # --- left: one photograph becomes ten files
    ax = fig.add_axes([0.01, 0.06, 0.25, 0.86]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(5, 9.4, "MOD as distributed", ha="center", fontsize=15, fontweight="bold")
    ax.text(5, 8.5, "~500 photographs, each shipped as\n~10 flipped, rotated, sheared copies", ha="center", va="top",
            fontsize=10.5, color=INK2)
    ax.add_patch(mp.FancyBboxPatch((3.6, 3.3), 2.8, 2.4, boxstyle="round,pad=0.05", fc="#d9d9d9", ec=INK, lw=1.5))
    ax.text(5, 4.5, "1 photo", ha="center", va="center", fontsize=10.5)
    for i, ang in enumerate((-25, -10, 10, 25)):
        x = 1.0 + i * 2.3
        ax.add_patch(mp.Rectangle((x, 0.8), 1.4, 1.1, angle=ang, fc="#d9d9d9", ec=INK2, lw=1))
        ax.annotate("", xy=(x + 0.7, 2.1), xytext=(5, 3.2), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    ax.text(5, 0.1, "= 5,143 image files", ha="center", fontsize=10.5, color=INK2)
    # --- middle: two ways to split the same files
    ax = fig.add_axes([0.29, 0.06, 0.40, 0.86]); ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(6, 9.4, "Same files, two splits", ha="center", fontsize=15, fontweight="bold")
    photo_cols = ["#8c564b", "#7f7f7f", "#bcbd22", "#17becf", "#9467bd"]
    def row(y, title, color, place):
        ax.text(0.1, y + 1.95, title, fontsize=11.5, color=color, fontweight="bold")
        for j, name in enumerate(("Train", "Test")):
            x0 = 0.1 + j * 6.1
            ax.add_patch(mp.FancyBboxPatch((x0, y), 5.6, 1.6, boxstyle="round,pad=0.05", fc="white", ec=color, lw=2))
            ax.text(x0 + 0.15, y + 1.25, name, fontsize=9.5, color=INK2)
        pos = [0.45, 0.45]
        for photo, side, n in place:
            for c in range(n):
                ax.add_patch(mp.Rectangle((side * 6.1 + pos[side], y + 0.25), 0.23, 0.7, fc=photo_cols[photo], ec="none"))
                pos[side] += 0.30
            pos[side] += 0.18
    row(5.3, "Released folders: copies of one photo on both sides", LEAKY,
        [(0, 0, 3), (0, 1, 2), (1, 0, 3), (1, 1, 2), (2, 0, 4), (2, 1, 1), (3, 0, 3), (4, 1, 3)])
    row(1.4, "Regrouped by photograph: each photo on one side only", CLEAN,
        [(0, 0, 5), (1, 0, 5), (2, 0, 5), (3, 1, 3), (4, 1, 3)])
    ax.text(6, 0.35, "colour = copies of one photograph", ha="center", fontsize=9.5, color=INK2)
    # --- right: the score
    ax = fig.add_axes([0.74, 0.30, 0.24, 0.52])
    rs, rv = runs["rel_shipped"], runs["rel_v1"]
    for y, r, c, lab in ((1, rs, LEAKY, "Released folders"), (0, rv, CLEAN, "Regrouped by photo")):
        lo, hi = r["test_accuracy_ci95"]
        ax.barh(y, 100 * r["test_accuracy"], color=c, height=0.55)
        ax.errorbar(100 * r["test_accuracy"], y, xerr=[[100 * (r["test_accuracy"] - lo)], [100 * (hi - r["test_accuracy"])]],
                    color=INK, capsize=4, lw=1.2)
        ax.text(0, y + 0.42, lab, va="bottom", fontsize=10.5, color=INK)
        ax.text(100 * hi + 1.5, y, f"{100 * r['test_accuracy']:.1f}%", va="center", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 118); ax.set_ylim(-0.5, 1.9); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Test accuracy, 7 classes (95% CI)", fontsize=10)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.text(0.86, 0.90, "Same model, same recipe", ha="center", fontsize=15, fontweight="bold")
    sub = "DINOv2-base"
    if gaps:
        sub += f"\n4 networks x 3 seeds:\nevery one loses {min(gaps):.0f}-{max(gaps):.0f} points"
    fig.text(0.86, 0.17, sub, ha="center", va="top", fontsize=10.5, color=INK2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def fig_coverage(final, out, final_label="v9c (final model, split v1c, 62 photos)",
                 refs=(("release/predictions/mouth_mod_v9_dinov2_base_x10.csv", "v9 (split v1, 74 photos)"),),
                 marks=((0.581, 0.889, "90% target"), (0.226, 1.0, "95% target"))):
    """Figure 3: accuracy on the answered test photographs as the least confident are skipped. `final` (bold) is the
    final model's test_predictions.csv; `refs` are drawn thin and grey for comparison. Marks are the operating points of
    thresholds chosen on out-of-fold predictions (results/paper/v9c/stats.md, section 3)."""
    import csv
    import numpy as np

    def curve(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        pk = [k for k in rows[0] if k.startswith("p_")]
        conf = np.array([max(float(r[k]) for k in pk) for r in rows])
        ok = np.array([r["true"] == r["pred"] for r in rows])[np.argsort(-conf, kind="stable")]
        ks = np.arange(1, len(ok) + 1)
        return ks / len(ok), np.cumsum(ok) / ks

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for path, lab in refs:
        if os.path.exists(path):
            x, y = curve(path)
            ax.plot(x, y, color="#9e9e9e", lw=1.2, ls="--", zorder=1, label=lab)
    x, y = curve(final)
    ax.plot(x, y, color=CLEAN, lw=2.2, zorder=3, label=final_label)
    offsets = [(10, -30), (-95, -62)]
    for (cx, cy, lab), off in zip(marks, offsets):
        ax.scatter([cx], [cy], s=36, color=CLEAN, edgecolor="white", linewidth=1.5, zorder=4)
        ax.annotate(f"{lab}: {cx:.0%} answered,\n{cy:.0%} correct", (cx, cy), xytext=off, textcoords="offset points",
                    fontsize=7.5, color=INK)
    style(ax)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_xlim(1.0, 0.2)
    ax.set_ylim(0.6, 1.03)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Test photographs answered (most confident first)")
    ax.set_ylabel("Accuracy on answered photographs")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leak", default=os.path.join("results", "paper", "leak", "leak.json"))
    ap.add_argument("--sweep", default=os.path.join("results", "paper", "sweep_v1c", "sweep.json"))
    ap.add_argument("--regroup", default="rel_v1c", help="Regrouped protocol in the sweep (rel_v1 for split v1)")
    ap.add_argument("--external", default=os.path.join("results", "paper", "external", "zenodo", "external.json"))
    ap.add_argument("--pred", default=os.path.join("release", "predictions"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "figures"))
    ap.add_argument("--classes", type=int, default=7, help="Which run set to plot in figure 2 (7 or 6)")
    args = ap.parse_args()
    with open(args.leak) as f:
        leak = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    fig_splits(leak, args.classes, os.path.join(args.out, "fig2_splits"))
    # Figure 4 is now drawn by scripts/figures_v1c.py (split v1c); fig_pipeline here is the old split v1 version
    made = "fig2_splits"
    sweep = None
    if os.path.exists(args.sweep):
        with open(args.sweep) as f:
            sweep = json.load(f)
        fig_sweep(sweep, os.path.join(args.out, "fig5_sweep"), args.regroup)
        made += " and fig5_sweep"
    fig_graphical_abstract(leak, sweep, os.path.join(args.out, "graphical_abstract"))
    made += " and graphical_abstract"
    if os.path.exists(args.external):
        with open(args.external) as f:
            fig_external(json.load(f), os.path.join(args.out, "fig6_external"))
        made += " and fig6_external"
    v9c = os.path.join("results", "paper", "v9c", "test_predictions.csv")
    if os.path.exists(v9c):
        fig_coverage(v9c, os.path.join(args.out, "fig3_coverage"),
                     refs=((os.path.join(args.pred, "mouth_mod_v9_dinov2_base_x10.csv"), "v9 (split v1, 74 photos)"),))
        made += " and fig3_coverage"
    print(f"Saved {made} (.png, .pdf) to {args.out}")


if __name__ == "__main__":
    main()
