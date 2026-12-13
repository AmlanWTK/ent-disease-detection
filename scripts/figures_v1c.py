"""Figure 4 (protocol diagram) and the graphical abstract, redrawn for split v1c.

  results/paper/figures/fig4_pipeline.{png,pdf}   the published protocol against ours, drawn as a flow: no images,
                                                  safe for the public repository
  submission/figures/graphical_abstract.{png,pdf,tif}
                                                  one real MOD photograph and its released copies, the two splits,
                                                  and the scores. Shows MOD images, so it is written to submission/
                                                  (git-ignored) only, like Figure 1

Numbers are read from the result files: split v1c (data/mouth/mod/split_v1c/split.csv), the network sweep on v1c
(results/paper/sweep_v1c/sweep.json) and the dataset authors' recipe (results/paper/rashid_repro_v1c/rashid.json).
Sizes follow Elsevier: 190 mm (7.48 in) wide, 300 dpi, text 7-9 pt.

Usage (repo root):  python scripts/figures_v1c.py [--no-abstract]
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LEAKY, CLEAN = "#f47230", "#257de0"
LEAKY_BG, CLEAN_BG = "#fef1ea", "#eaf2fc"
TRAIN_C, VAL_C, TEST_C = "#257de0", "#8fbcef", "#2b2b2b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "pdf.fonttype": 42,
                     "svg.fonttype": "none"})
W_IN = 7.48   # 190 mm
ARCH_ORDER = ["dinov2_base", "vit_b_16", "resnet50", "inception_resnet_v2"]


COPY_PAIRS = 52   # distinct verified copy pairs merged into split v1c (63 links: 13 by eye, 50 by keypoints, 10 pairs both;
                  # results/paper/split_v1c/copy_links.md)


def load_split(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = Counter(r["split"] for r in rows)
    out = {"photos": len(rows), "groups": len({r["group"] for r in rows}), "train": n["train"], "val": n["val"],
           "test": n["test"]}
    # groups before the verified copy links were merged: split v1 (hash links only), next to split v1c
    v1 = os.path.join(os.path.dirname(os.path.dirname(path)), "split_v1", "split.csv")
    if os.path.exists(v1) and os.path.abspath(v1) != os.path.abspath(path):
        with open(v1, newline="", encoding="utf-8") as f:
            out["groups_hash"] = len({r["group"] for r in csv.DictReader(f)})
    return out


def rbox(ax, x, y, w, h, fc, ec, lw=1.0):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=lw,
                                   mutation_aspect=1))


def step(ax, x, y, w, h, title, body, fc, ec):
    rbox(ax, x, y, w, h, fc, ec)
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=7.6, weight="bold")
    ax.text(x + w / 2, y + h - 0.105, body, ha="center", va="top", fontsize=6.6, linespacing=1.3)


def harrow(ax, x0, x1, y, color=INK2):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))


def fig_pipeline(sp, out):
    fig = plt.figure(figsize=(W_IN, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- lane A: the protocol behind the published 98-100% (leaky)
    ya, ha = 0.665, 0.255
    ax.text(0.012, 0.975, "A   Protocol behind the published 97.9–99.9%", fontsize=8.5, weight="bold", color=LEAKY,
            va="top")
    xs = [0.012, 0.21, 0.408, 0.606, 0.804]
    wa = 0.18
    lane_a = [("MOD photographs", "516 files,\n7 classes"),
              ("Augment first", "~10 flipped, rotated,\nsheared copies each\n→ 5,143 images"),
              ("Split the images", "released folders,\nor at random"),
              ("Copies on both sides", "every released test image\nhas a copy of its\nphotograph in training"),
              ("Test", "the model recognises\nthe photograph,\nnot the disease")]
    for x, (t, b) in zip(xs, lane_a):
        step(ax, x, ya, wa, ha, t, b, LEAKY_BG, LEAKY)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        harrow(ax, x0 + wa + 0.006, x1 - 0.006, ya + ha / 2, LEAKY)

    # ---- lane B: our protocol
    ax.text(0.012, 0.6, "B   Our protocol (split v1c)", fontsize=8.5, weight="bold", color=CLEAN, va="top")
    yb, hb = 0.02, 0.52
    wb = [0.15, 0.15, 0.36, 0.238]
    xb = [0.012]
    for w in wb[:-1]:
        xb.append(xb[-1] + w + 0.02)
    step(ax, xb[0], yb, wb[0], hb, "1  Find copies",
         "identical files (MD5)\n\nflip- and rotation-\ninvariant hash\n\nkeypoint matching,\nvisually inspected", CLEAN_BG,
         CLEAN)
    step(ax, xb[1], yb, wb[1], hb, "2  Group copies",
         (f"a photograph and all\nits copies = 1 group\n\n{sp['photos']} photographs\n↓ hash links\n"
          f"{sp['groups_hash']} groups\n↓ {COPY_PAIRS} verified copy\npairs merged\n{sp['groups']} groups"
          if "groups_hash" in sp else
          f"a photograph and all\nits copies = 1 group\n\n{sp['photos']} photographs\nin {sp['groups']} groups"), CLEAN_BG,
         CLEAN)
    # step 3: split drawn as blocks
    x3, w3 = xb[2], wb[2]
    rbox(ax, x3, yb, w3, hb, CLEAN_BG, CLEAN)
    ax.text(x3 + w3 / 2, yb + hb - 0.035, "3  Split by group, then cross-validate", ha="center", va="top", fontsize=7.6,
            weight="bold")
    ax.text(x3 + w3 / 2, yb + hb - 0.088, f"stratified by class; all {sp['photos']} photographs assigned,\n"
            f"each of the {sp['groups']} groups kept whole on one side", ha="center", va="top", fontsize=6.4,
            linespacing=1.15)
    n_tr, n_va, n_te = sp["train"], sp["val"], sp["test"]
    bx0, bw, by, bh = x3 + 0.015, w3 - 0.03, yb + 0.245, 0.065
    tot = n_tr + n_va + n_te
    seg = [(n_tr, TRAIN_C, f"train {n_tr}"), (n_va, VAL_C, f"val {n_va}"), (n_te, TEST_C, f"test {n_te}")]
    x = bx0
    for n, c, lab in seg:
        w = bw * n / tot
        ax.add_patch(mp.Rectangle((x, by), w - 0.003, bh, fc=c, ec="none"))
        inside = w > 0.07
        ax.text(x + (w - 0.003) / 2, by + bh / 2 if inside else by + bh + 0.012, lab, ha="center",
                va="center" if inside else "bottom", fontsize=6.4,
                color=("white" if c != VAL_C else INK) if inside else INK)
        x += w
    # 5 folds of train+val, one held out per row
    cv_w = bw * (n_tr + n_va) / tot
    fy = by - 0.03
    ax.text(bx0, fy, f"5-fold group CV on train + val ({n_tr + n_va}):", fontsize=6.2, color=INK2, va="top")
    cv_w *= 0.75
    fw = cv_w / 5
    for k in range(5):
        yy = fy - 0.035 - k * 0.03
        for j in range(5):
            ax.add_patch(mp.Rectangle((bx0 + j * fw, yy - 0.022), fw - 0.003, 0.022,
                                      fc=VAL_C if j == k else TRAIN_C, ec="none"))
    tx = bx0 + cv_w + 0.012
    ax.text(tx, fy - 0.035 - 2 * 0.03 - 0.011, "test photos\nkept out of\nall fitting", fontsize=6.2, color=INK2,
            va="center", linespacing=1.2)
    step(ax, xb[3], yb, wb[3], hb, "4  Augment, train, evaluate",
         "augment training images\nonly, after the split\n\nmodel choice by\ncross-validation; one fixed\ntest set (reuse reported,\nSection 5.4)\n\nintervals resample\nphotographs, not images", CLEAN_BG, CLEAN)
    for i in range(3):
        harrow(ax, xb[i] + wb[i] + 0.004, xb[i + 1] - 0.004, yb + hb / 2, CLEAN)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)


def sweep_numbers(path):
    with open(path) as f:
        sw = json.load(f)
    acc = defaultdict(list)
    for r in sw["runs"]:
        acc[(r["protocol"], r["arch"])].append(r["test_accuracy"])
    gaps = []
    for a in ARCH_ORDER:
        sh = {r["seed"]: r["test_accuracy"] for r in sw["runs"] if r["protocol"] == "rel_shipped" and r["arch"] == a}
        rg = {r["seed"]: r["test_accuracy"] for r in sw["runs"] if r["protocol"] == "rel_v1c" and r["arch"] == a}
        gaps += [100 * (sh[s] - rg[s]) for s in sh if s in rg]
    return acc, gaps


def thumbs(match_csv, root, cls, group):
    with open(match_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["class"] == cls and r["group"] == group]
    from PIL import Image
    out = {"train": [], "test": [], "val": []}
    for r in rows:
        p = os.path.join(root, r["released"].replace("\\", "/"))
        out[r["folder_split"]].append(Image.open(p).convert("RGB"))
    return out


def fig_abstract(sweep_path, rashid_path, match_csv, root, out, example=("OC", "271"), other=("OT", "430")):
    acc, gaps = sweep_numbers(sweep_path)
    a = "dinov2_base"
    leak_v, clean_v = acc[("rel_shipped", a)], acc[("rel_v1c", a)]
    with open(rashid_path) as f:
        rj = json.load(f)
    rash = defaultdict(list)
    for r in rj["runs"]:
        rash[r["protocol"]].append(r["test_accuracy"])
    ex = thumbs(match_csv, root, *example)
    ot = thumbs(match_csv, root, *other)

    fig = plt.figure(figsize=(W_IN, 3.1))
    # ---- left: one photograph, many files
    ax = fig.add_axes([0.0, 0.0, 0.25, 1.0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(5, 9.55, "One photograph,\nmany files", ha="center", va="top", fontsize=9, weight="bold")
    copies = ex["train"][:3] + ex["test"][:3]
    ax.imshow(copies[0], extent=(3.0, 7.0, 4.9, 7.31), aspect="auto")
    for i, im in enumerate(copies[1:6]):
        x = 0.25 + i * 1.95
        ax.imshow(im, extent=(x, x + 1.75, 2.2, 3.26), aspect="auto")
        ax.annotate("", xy=(x + 0.87, 3.36), xytext=(5, 4.8),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, mutation_scale=6))
    ax.text(5, 1.9, "MOD ships ~500 photographs\nas 5,143 augmented images", ha="center", va="top", fontsize=6.6,
            color=INK2)

    # ---- middle: the two splits, with the same photograph's copies
    ax = fig.add_axes([0.255, 0.0, 0.45, 1.0])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(6, 9.55, "Same files, two splits", ha="center", va="top", fontsize=9, weight="bold")

    def panel(y, title, color, bg, train_imgs, test_imgs):
        ax.text(0.15, y + 3.05, title, fontsize=7.2, color=color, weight="bold", va="bottom")
        for j, (name, imgs) in enumerate((("Train", train_imgs), ("Test", test_imgs))):
            x0 = 0.15 + j * 6.0
            ax.add_patch(mp.FancyBboxPatch((x0, y), 5.6, 2.85, boxstyle="round,pad=0,rounding_size=0.25", fc=bg,
                                           ec=color, lw=1.2))
            ax.text(x0 + 0.2, y + 2.6, name, fontsize=6.6, color=INK2, va="top")
            for k, im in enumerate(imgs[:3]):
                xx = x0 + 0.3 + k * 1.75
                ax.imshow(im, extent=(xx, xx + 1.55, y + 0.35, y + 1.75), zorder=3, aspect="auto")

    panel(5.0, "Released folders: copies of one photograph on both sides", LEAKY, LEAKY_BG, ex["train"], ex["test"])
    panel(0.7, "Regrouped by photograph: each photograph on one side", CLEAN, CLEAN_BG, ex["train"] + ex["test"],
          ot["train"] + ot["test"] + ot["val"])

    # ---- right: scores
    ax = fig.add_axes([0.745, 0.33, 0.235, 0.47])
    rows = [("Released folders", sum(leak_v) / len(leak_v), leak_v, LEAKY),
            ("Regrouped by photograph", sum(clean_v) / len(clean_v), clean_v, CLEAN)]
    for y, (lab, m, vals, c) in zip((1, 0), rows):
        ax.barh(y, 100 * m, color=c, height=0.5)
        ax.scatter([100 * v for v in vals], [y] * len(vals), s=9, color="white", edgecolor=INK, linewidth=0.6,
                   zorder=3)
        ax.text(0, y + 0.33, lab, fontsize=7, va="bottom")
        ax.text(100 * max([m] + vals) + 3, y, f"{100 * m:.1f}%", va="center", fontsize=9, weight="bold")
    ax.set_xlim(0, 132)
    ax.set_ylim(-0.45, 1.75)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=6.5, length=2, colors=INK2)
    ax.set_xlabel("Test accuracy, DINOv2-base\n(bar: mean; dots: 3 seeds)", fontsize=6.6, color=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.text(0.862, 0.955, "Same model,\nsame recipe", ha="center", va="top", fontsize=9, weight="bold")
    lines = []
    if len(gaps) == 12:
        lines.append(f"4 networks × 3 seeds: every one\nloses {min(gaps):.0f}–{max(gaps):.0f} points")
    else:
        lines.append(f"{len(gaps)} of 12 network–seed runs done:\neach loses {min(gaps):.0f}–{max(gaps):.0f} points")
    rs, rv = rash.get("rel_shipped"), rash.get("rel_v1c")
    if rs and rv:
        lines.append(f"dataset authors' own recipe:\n{100 * sum(rs) / len(rs):.0f}% → {100 * sum(rv) / len(rv):.0f}%")
    fig.text(0.862, 0.17, "\n".join(lines), ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.3)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    from PIL import Image
    Image.open(f"{out}.png").convert("RGB").save(f"{out}.tif", compression="tiff_lzw", dpi=(300, 300))
    plt.close(fig)


def photo_ci(pred_csv, split_csv, n_boot=2000, seed=0):
    """Accuracy with a 95% bootstrap interval over test photo groups (column `group` of split_csv)."""
    import numpy as np
    def norm(q):   # last three path parts: predictions may hold absolute paths, the split relative ones
        return "/".join(os.path.normcase(q.replace("\\", "/")).split("/")[-3:])
    with open(split_csv, newline="", encoding="utf-8") as f:
        grp = {norm(r["path"]): r["group"] for r in csv.DictReader(f)}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ok, ids, gid = [], [], {}
    for i, r in enumerate(rows):
        ok.append(r["true"] == r["pred"])
        ids.append(gid.setdefault(grp.get(norm(r["path"]), f"__{i}"), len(gid)))
    ok, ids = np.array(ok, float), np.array(ids)
    members = [np.where(ids == g)[0] for g in range(len(gid))]
    rng = np.random.default_rng(seed)
    accs = [ok[np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])].mean()
            for _ in range(n_boot)]
    return float(ok.mean()), [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))], len(rows), len(gid)


def fig_splits_v1c(leak_path, sweep_path, aug_dir, out):
    """Figure 2 on split v1c: the split v1 leak figure with its three split-dependent rows replaced by split v1c runs
    (same DINOv2-base recipe, seed 42, 7 classes): honest_v1c and rel_v1c from the v1c sweep, aug_group_v1c from
    scripts/leak_aug_v1c.py. The Kaggle folders, the random split of our augmentation and the release's own folders
    do not depend on our split and are taken from the split v1 leak experiment."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paper_figures as pf
    with open(leak_path) as f:
        leak = json.load(f)
    with open(sweep_path) as f:
        sweep = json.load(f)
    runs = [r for r in leak["runs"] if r["classes"] == 7 and r["protocol"] in ("shipped", "aug_random", "rel_shipped")]
    for r in sweep["runs"]:
        if r["arch"] == "dinov2_base" and r["seed"] == 42 and r["protocol"] in ("honest_v1c", "rel_v1c"):
            runs.append(dict(r, classes=7, protocol={"honest_v1c": "honest", "rel_v1c": "rel_v1"}[r["protocol"]]))
    acc, ci, n, g = photo_ci(os.path.join(aug_dir, "test_predictions.csv"), os.path.join(aug_dir, "aug_group.csv"))
    runs.append({"protocol": "aug_group", "classes": 7, "test_accuracy": acc, "test_accuracy_ci95": ci, "n_test": n,
                 "test_photo_groups": g, "test_with_copy_in_train": 0})
    label = dict(pf.LABEL)
    pf.LABEL.update({"honest": "Our group split v1c\n(leakage-controlled)", "aug_group": "Augmented MOD,\ngroup split v1c",
                     "rel_v1": "Released augmented MOD,\nregrouped by split v1c"})
    try:
        pf.fig_splits({"runs": runs, "audit": leak["audit"]}, 7, out)
    finally:
        pf.LABEL.clear()
        pf.LABEL.update(label)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1c", "split.csv"))
    ap.add_argument("--sweep", default=os.path.join("results", "paper", "sweep_v1c", "sweep.json"))
    ap.add_argument("--rashid", default=os.path.join("results", "paper", "rashid_repro_v1c", "rashid.json"))
    ap.add_argument("--match", default=os.path.join("results", "paper", "leak", "released_match.csv"))
    ap.add_argument("--released", default=os.path.join("data", "mouth", "mod_released"))
    ap.add_argument("--fig-out", default=os.path.join("results", "paper", "figures"))
    ap.add_argument("--sub-out", default=os.path.join("submission", "figures"))
    ap.add_argument("--no-abstract", action="store_true")
    ap.add_argument("--leak", default=os.path.join("results", "paper", "leak", "leak.json"))
    ap.add_argument("--aug", default=os.path.join("results", "paper", "leak_v1c", "runs", "aug_group_v1c_7cls"))
    args = ap.parse_args()
    fig_pipeline(load_split(args.split), os.path.join(args.fig_out, "fig4_pipeline"))
    print(f"Saved {args.fig_out}/fig4_pipeline (.png, .pdf)")
    if os.path.exists(os.path.join(args.aug, "test_predictions.csv")):
        for r in fig_splits_v1c(args.leak, args.sweep, args.aug, os.path.join(args.fig_out, "fig2_splits")):
            print(f"  fig2 {r['protocol']}: {100 * r['test_accuracy']:.1f}% {r['test_accuracy_ci95']} "
                  f"({r['n_test']} images / {r['test_photo_groups']} photos)")
        print(f"Saved {args.fig_out}/fig2_splits (.png, .pdf)")
    if not args.no_abstract:
        os.makedirs(args.sub_out, exist_ok=True)
        fig_abstract(args.sweep, args.rashid, args.match, args.released,
                     os.path.join(args.sub_out, "graphical_abstract"))
        print(f"Saved {args.sub_out}/graphical_abstract (.png, .pdf, .tif; shows MOD photographs: keep out of git)")


if __name__ == "__main__":
    main()
