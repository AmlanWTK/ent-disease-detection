"""
sweep_stats.py - Statistics on the architecture x seed sweep (arch_sweep.py): is the leak gap real for every network,
does it differ between networks, and is any network really better on the honest split?

Two levels:
  seeds   (always; from results/paper/sweep/sweep.json) mean and 95% t-interval over the 3 seeds of each network's
          leak gap and honest accuracy; the pooled interval over all 12 network x seed gaps.
  photos  (when the per-run predictions are on disk, i.e. on the training PC: models/paper_sweep/<run>/ and
          models/paper_leak/<protocol>_7cls/ with test_predictions.csv + test_groups.csv) each photo's correctness is
          averaged over the 3 seeds of a network, then a bootstrap over test PHOTO groups (2,000 resamples) gives
          95% intervals and two-sided p for: each network's gap (> 0?), the gap difference between every pair of
          networks, and the honest-split accuracy difference between every pair of networks. Holm correction within
          each family of comparisons. The released folders and the regrouped split have different test images, so
          their groups are resampled independently in each draw.

Writes <sweep dir>/sweep_stats.md and sweep_stats.json.

Usage (repo root):  python scripts/sweep_stats.py
                    python scripts/sweep_stats.py --sweep-dir results/paper/sweep_v1c --regroup rel_v1c --honest honest_v1c
Per-run predictions are read from models/ (training PC) or, failing that, from <sweep dir>/runs/<run name>/.
The 12 network x seed gaps are reported as a range only: they share one training and one test set, so they are not
pooled into one interval or test (statistics audit, results/paper/stats_audit.md).
"""

import csv
import itertools
import json
import os
import statistics
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ARCH_TEXT = {"dinov2_base": "DINOv2-base", "vit_b_16": "ViT-B/16", "resnet50": "ResNet-50",
             "inception_resnet_v2": "InceptionResNetV2"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}


def t_ci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return statistics.mean(xs) if xs else None, None, None
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    t = T975.get(len(xs) - 1, 1.96)
    h = t * sd / len(xs) ** 0.5
    return m, m - h, m + h


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    out, running = [None] * len(ps), 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        out[k] = running
    return out


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def norm_path(p):
    return os.path.normcase(os.path.normpath(p.replace("\\", "/")))


RUNS_DIR = None   # <sweep dir>/runs, set in main()


def load_correct(model_dir, name=None):
    """{photo path: 1/0 correct}, {photo path: group} for one run, or None if the files are not here."""
    pc = os.path.join(REPO, model_dir.replace("\\", os.sep), "test_predictions.csv")
    gc = os.path.join(REPO, model_dir.replace("\\", os.sep), "test_groups.csv")
    if not (os.path.exists(pc) and os.path.exists(gc)) and name and RUNS_DIR:
        pc, gc = (os.path.join(RUNS_DIR, name, f) for f in ("test_predictions.csv", "test_groups.csv"))
    if not (os.path.exists(pc) and os.path.exists(gc)):
        return None
    with open(pc, newline="", encoding="utf-8") as f:
        corr = {norm_path(r["path"]): float(r["true"] == r["pred"]) for r in csv.DictReader(f)}
    with open(gc, newline="", encoding="utf-8") as f:
        grp = {norm_path(r["path"]): r["group"] for r in csv.DictReader(f)}
    return corr, grp


def photo_level(runs, archs, boot=2000, seed=0, REG="rel_v1", HON="honest"):
    """Bootstrap over test photo groups; returns None when predictions are missing."""
    data = {}       # (protocol, arch) -> (paths, groups, mean correctness over seeds)
    for p in ("rel_shipped", REG, HON):
        for a in archs:
            rs = [r for r in runs if r["protocol"] == p and r["arch"] == a]
            loaded = [load_correct(r["model_dir"], r.get("name")) for r in rs]
            if not rs or any(x is None for x in loaded):
                return None
            paths = sorted(set.intersection(*[set(c) for c, _ in loaded]))
            acc = np.mean([[c[x] for x in paths] for c, _ in loaded], axis=0)
            data[(p, a)] = (paths, [loaded[0][1].get(x, x) for x in paths], acc)
    # one group index per protocol (same test images for every network of a protocol)
    idx = {}
    for p in ("rel_shipped", REG, HON):
        paths, groups, _ = data[(p, archs[0])]
        g = defaultdict(list)
        for i, gname in enumerate(groups):
            g[gname].append(i)
        idx[p] = (paths, list(g.values()))
        for a in archs[1:]:
            if data[(p, a)][0] != paths:
                return None
    rng = np.random.default_rng(seed)

    def draw(p):
        members = idx[p][1]
        return np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
    B = defaultdict(list)
    for _ in range(boot):
        d = {p: draw(p) for p in idx}
        for a in archs:
            acc = {p: data[(p, a)][2][d[p]].mean() for p in idx}
            B[("gap", a)].append(acc["rel_shipped"] - acc[REG])
            B[("honest", a)].append(acc[HON])
    point = {}
    for a in archs:
        acc = {p: data[(p, a)][2].mean() for p in idx}
        point[("gap", a)] = acc["rel_shipped"] - acc[REG]
        point[("honest", a)] = acc[HON]

    def test(k1, k2=None):
        b = np.array(B[k1]) - (np.array(B[k2]) if k2 else 0)
        d0 = point[k1] - (point[k2] if k2 else 0)
        p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
        return {"diff": float(d0), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "p": float(p)}

    out = {"n_groups": {p: len(idx[p][1]) for p in idx},
           "gap": {a: test(("gap", a)) for a in archs},
           "gap_diff": {f"{a}|{b}": test(("gap", a), ("gap", b)) for a, b in itertools.combinations(archs, 2)},
           "honest_diff": {f"{a}|{b}": test(("honest", a), ("honest", b)) for a, b in itertools.combinations(archs, 2)}}
    for fam in ("gap", "gap_diff", "honest_diff"):
        keys = list(out[fam])
        for k, ph in zip(keys, holm([out[fam][k]["p"] for k in keys])):
            out[fam][k]["p_holm"] = ph
    return out


def main():
    global RUNS_DIR
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--sweep-dir", default=os.path.join("results", "paper", "sweep"))
    ap.add_argument("--regroup", default="rel_v1", help="Protocol of the released files regrouped by photo")
    ap.add_argument("--honest", default="honest", help="Protocol of our photo-level split")
    args = ap.parse_args()
    REG, HON = args.regroup, args.honest
    sweep_dir = os.path.join(REPO, args.sweep_dir)
    RUNS_DIR = os.path.join(sweep_dir, "runs")
    path = os.path.join(sweep_dir, "sweep.json")
    with open(path) as f:
        sw = json.load(f)
    runs, archs = sw["runs"], sw["archs"]
    acc = {(r["protocol"], r["arch"], r["seed"]): r["test_accuracy"] for r in runs}
    seeds = sw["seeds"]

    L = ["# Sweep statistics: is the leak gap real, and do networks differ?", "",
         "## Seed level (3 seeds per network; 95% t-interval)", "",
         "| Network | Leak gap, mean (95% CI), points | Honest accuracy, mean (95% CI) |", "|---|---|---|"]
    res = {"seed_level": {}}
    all_gaps = []
    for a in archs:
        gaps = [100 * (acc[("rel_shipped", a, s)] - acc[(REG, a, s)]) for s in seeds
                if ("rel_shipped", a, s) in acc and (REG, a, s) in acc]
        all_gaps += gaps
        hon = [100 * acc[(HON, a, s)] for s in seeds if (HON, a, s) in acc]
        g, h = t_ci(gaps), t_ci(hon)
        res["seed_level"][a] = {"gaps": gaps, "gap_mean_ci": g, "honest": hon, "honest_mean_ci": h}
        L.append(f"| {ARCH_TEXT.get(a, a)} | +{g[0]:.1f} ({g[1]:+.1f} to {g[2]:+.1f}) | {h[0]:.1f}% "
                 f"({h[1]:.1f} to {h[2]:.1f}) |")
    res["seed_level"]["all_gaps"] = {"n": len(all_gaps), "mean": statistics.mean(all_gaps), "min": min(all_gaps),
                                     "max": max(all_gaps), "all_positive": all(x > 0 for x in all_gaps)}
    L += ["", f"All {len(all_gaps)} network x seed gaps: range +{min(all_gaps):.1f} to +{max(all_gaps):.1f} points "
          f"(mean +{statistics.mean(all_gaps):.1f}); {'every one is positive' if all(x > 0 for x in all_gaps) else 'not all positive'}. "
          "The runs share one training set and one test set, so they are not pooled into an interval or test; the "
          "seed-level intervals reflect training randomness only."]

    ph = photo_level(runs, archs, REG=REG, HON=HON)
    res["photo_level"] = ph
    if ph is None:
        L += ["", "## Photo level", "", "Per-run predictions are not on this computer (they are on the training PC, "
              "under models/). Run this script there for the photo-level tests."]
    else:
        L += ["", "## Photo level (each photo's correctness averaged over 3 seeds; bootstrap over test photo groups)", "",
              f"Test photo groups: released folders {ph['n_groups']['rel_shipped']}, regrouped "
              f"{ph['n_groups'][REG]}, honest split {ph['n_groups'][HON]}. p two-sided, Holm within each "
              "table. These intervals hold the trained models fixed (seed variation is in the seed-level table).", "", "| Network | Leak gap (95% CI), points | p | p (Holm) |", "|---|---|---|---|"]
        for a in archs:
            t = ph["gap"][a]
            L.append(f"| {ARCH_TEXT.get(a, a)} | +{100 * t['diff']:.1f} ({100 * t['ci95'][0]:+.1f} to "
                     f"{100 * t['ci95'][1]:+.1f}) | {fp(t['p'])} | {fp(t['p_holm'])} |")
        for fam, title in (("gap_diff", "Does the gap differ between networks? (first minus second)"),
                           ("honest_diff", "Honest split: accuracy difference between networks (first minus second)")):
            L += ["", f"### {title}", "", "| Networks | Difference (95% CI), points | p | p (Holm) |",
                  "|---|---|---|---|"]
            for k, t in ph[fam].items():
                a, b = k.split("|")
                L.append(f"| {ARCH_TEXT.get(a, a)} vs {ARCH_TEXT.get(b, b)} | {100 * t['diff']:+.1f} "
                         f"({100 * t['ci95'][0]:+.1f} to {100 * t['ci95'][1]:+.1f}) | {fp(t['p'])} | {fp(t['p_holm'])} |")
    out = sweep_dir
    with open(os.path.join(out, "sweep_stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out, "sweep_stats.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))
    print(f"\nSaved {out}/sweep_stats.md and sweep_stats.json")


if __name__ == "__main__":
    main()
