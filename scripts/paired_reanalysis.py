"""paired_reanalysis.py - Paired resampling and null-based p-values for the paper's main comparisons (review response).

Two families, from saved per-image predictions only (no images, no training):

  1. MOD leak gaps (split v1c sweep, results/paper/sweep_v1c/runs): for each network, accuracy on the release's own
     test folder minus accuracy on the same files regrouped by split v1c, each image's correctness averaged over the
     three seeds. The two test sets hold different images of overlapping photograph groups, so here both are scored on
     ONE draw of photograph groups (union of the groups in either test set; a drawn group brings its images in each
     set). Reported: the gap, a paired 95% percentile interval, a null-centred bootstrap p (share of |b - d| >= |d|),
     the earlier independent-resampling interval for comparison, and the number of groups.

  2. External cancer-vs-rest AUROC comparisons (results/paper/external/zenodo, 3 leakage pairs + v9 vs the released-
     folder model, whole photographs and crops): paired bootstrap over patient groups (the 651 groups of
     release/sri_lanka_splits, in which patient IDs sharing a near-identical photograph are joined; stricter than the
     714 recorded IDs used before), plus a permutation test
     that swaps the two models' within-model score ranks for all photographs of a randomly chosen half of the patient
     groups (Venkatraman and Begg 1996; ranks, because AUROC depends only on ranks and the models' scales differ). Holm correction over the 8 comparisons.

Writes results/paper/stats/paired_reanalysis.md and .json.

Usage (repo root):  python scripts/paired_reanalysis.py [--boot 10000]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SWEEP = os.path.join(REPO, "results", "paper", "sweep_v1c", "runs")
EXT = os.path.join(REPO, "results", "paper", "external", "zenodo")
GROUPS = os.path.join(REPO, "release", "sri_lanka_splits", "image_s42.csv")   # photo -> merged patient group
OUT = os.path.join(REPO, "results", "paper", "stats")
ARCHS = {"dinov2_base": "DINOv2-base", "vit_b_16": "ViT-B/16", "resnet50": "ResNet-50",
         "inception_resnet_v2": "InceptionResNetV2"}
SEEDS = (42, 43, 44)
PAIRS = [("rel_shipped_6cls", "rel_v1_6cls", "released folders vs the same files regrouped by split v1"),
         ("rel_shipped_6cls", "honest_6cls", "released folders vs group split v1"),
         ("aug_random_6cls", "honest_6cls", "random split of augmented images vs group split v1"),
         ("mouth_mod_v9_dinov2_base_x10", "rel_shipped_6cls", "v9 vs released folders")]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    out, running = [None] * len(ps), 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[k]))
        out[k] = running
    return out


def fp(p, B):
    return f"< {1 / (B + 1):.4f}" if p == 0 else f"{p:.4f}"


# ---------------------------------------------------------------- 1. MOD leak gaps
def key(p):
    return os.path.basename(p.replace("\\", "/")).lower()


def load_run(name):
    d = os.path.join(SWEEP, name)
    with open(os.path.join(d, "test_predictions.csv"), newline="", encoding="utf-8") as f:
        corr = {key(r["path"]): float(r["true"] == r["pred"]) for r in csv.DictReader(f)}
    with open(os.path.join(d, "test_groups.csv"), newline="", encoding="utf-8") as f:
        grp = {key(r["path"]): r["group"] for r in csv.DictReader(f)}
    return corr, grp


def per_group(proto, arch):
    """{group: (sum of seed-averaged correctness, n images)} for one protocol and network."""
    runs = [load_run(f"{proto}_{arch}_s{s}") for s in SEEDS]
    paths = sorted(set.intersection(*[set(c) for c, _ in runs]))
    g = defaultdict(lambda: [0.0, 0])
    for p in paths:
        g[runs[0][1][p]][0] += np.mean([c[p] for c, _ in runs])
        g[runs[0][1][p]][1] += 1
    return dict(g), len(paths)


def leak_gaps(B, rng):
    out = {}
    for arch, text in ARCHS.items():
        A, nA = per_group("rel_shipped", arch)
        R, nR = per_group("rel_v1c", arch)
        groups = sorted(set(A) | set(R))
        cA = np.array([A.get(g, (0, 0))[0] for g in groups]); mA = np.array([A.get(g, (0, 0))[1] for g in groups])
        cR = np.array([R.get(g, (0, 0))[0] for g in groups]); mR = np.array([R.get(g, (0, 0))[1] for g in groups])
        d0 = cA.sum() / mA.sum() - cR.sum() / mR.sum()
        b = np.empty(B)
        for k in range(B):
            idx = rng.integers(0, len(groups), len(groups))
            b[k] = cA[idx].sum() / max(mA[idx].sum(), 1) - cR[idx].sum() / max(mR[idx].sum(), 1)
        # the earlier method: each test set's groups drawn independently
        gA, gR = [g for g in groups if g in A], [g for g in groups if g in R]
        ia, ir = np.array([groups.index(g) for g in gA]), np.array([groups.index(g) for g in gR])
        bi = np.empty(B)
        for k in range(B):
            sa, sr = ia[rng.integers(0, len(ia), len(ia))], ir[rng.integers(0, len(ir), len(ir))]
            bi[k] = cA[sa].sum() / mA[sa].sum() - cR[sr].sum() / mR[sr].sum()
        out[arch] = {"network": text, "gap": float(d0), "ci95_paired": [float(np.percentile(b, 2.5)),
                     float(np.percentile(b, 97.5))], "p_null_centred": float(np.mean(np.abs(b - d0) >= abs(d0))),
                     "ci95_independent": [float(np.percentile(bi, 2.5)), float(np.percentile(bi, 97.5))],
                     "images": [nA, nR], "groups_union": len(groups), "groups_shared": len(set(A) & set(R)),
                     "groups": [len(A), len(R)]}
    ps = holm([v["p_null_centred"] for v in out.values()])
    for v, p in zip(out.values(), ps):
        v["p_holm"] = p
    return out


# ---------------------------------------------------------------- 2. external AUROC pairs
def rankdata(x):
    """Average ranks (1..n), ties sharing the mean rank, as scipy.stats.rankdata."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    ids = np.cumsum(first) - 1
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(x)]
    r = np.empty(len(x))
    r[order] = ((starts + ends + 1) / 2)[ids]
    return r


def auroc(s, y):
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load_ext(model, view):
    with open(os.path.join(EXT, f"predictions_{model}_{view}.csv"), newline="", encoding="utf-8") as f:
        return {r["name"]: (r["target"] == "cancer", float(r["p_cancer"])) for r in csv.DictReader(f)}


def external(B, rng):
    with open(os.path.join(EXT, "external.json")) as f:
        old = {(t["a"], t["b"], t["view"]): t for t in json.load(f)["paired_auroc_tests"]}
    with open(GROUPS, newline="", encoding="utf-8") as f:
        pgroup = {r["photo"]: r["patient_group"] for r in csv.DictReader(f)}
    out = []
    for view in ("whole", "crop"):
        for a, b, text in PAIRS:
            pa, pb = load_ext(a, view), load_ext(b, view)
            names = sorted(set(pa) & set(pb))
            y = np.array([pa[n][0] for n in names])
            sa, sb = np.array([pa[n][1] for n in names]), np.array([pb[n][1] for n in names])
            pat = defaultdict(list)
            for i, n in enumerate(names):
                pat[pgroup[n]].append(i)
            plist = [np.array(v) for v in pat.values()]
            d0 = auroc(sa, y) - auroc(sb, y)
            ra, rb = rankdata(sa) / len(sa), rankdata(sb) / len(sb)   # permute ranks, not raw scores
            bb, pp = np.empty(B), np.empty(B)
            for k in range(B):
                idx = np.concatenate([plist[j] for j in rng.integers(0, len(plist), len(plist))])
                bb[k] = auroc(sa[idx], y[idx]) - auroc(sb[idx], y[idx])
                swap = np.zeros(len(names), bool)
                for j in np.flatnonzero(rng.random(len(plist)) < 0.5):
                    swap[plist[j]] = True
                xa, xb = np.where(swap, rb, ra), np.where(swap, ra, rb)
                pp[k] = auroc(xa, y) - auroc(xb, y)
            bb = bb[~np.isnan(bb)]
            o = old.get((a, b, view), {})
            out.append({"a": a, "b": b, "view": view, "what": text, "photos": len(names), "patients": len(plist),
                        "cancer_photos": int(y.sum()), "diff": float(d0),
                        "ci95_paired_bootstrap": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))],
                        "p_null_centred_bootstrap": float(np.mean(np.abs(bb - d0) >= abs(d0))),
                        "p_permutation": float((1 + np.sum(np.abs(pp) >= abs(d0))) / (B + 1)),
                        "reported": {k: o.get(k) for k in ("diff", "ci95", "p", "p_holm")}})
    for k in ("p_null_centred_bootstrap", "p_permutation"):
        for t, p in zip(out, holm([t[k] for t in out])):
            t[k + "_holm"] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B, rng = args.boot, np.random.default_rng(args.seed)
    gaps = leak_gaps(B, rng)
    ext = external(B, rng)
    L = ["# Paired reanalysis of the main comparisons", "",
         f"{B} resamples. Produced by scripts/paired_reanalysis.py from saved predictions only.", "",
         "## 1. MOD leak gap per network (split v1c sweep; released test folder minus the same files regrouped by v1c)",
         "", "Each image's correctness is averaged over seeds 42-44. Paired: one draw of photograph groups (union of both "
         "test sets) scores both sets. Null-centred p = share of resampled gaps at least as far from the estimate as "
         "the estimate is from zero; Holm over the four networks.", "",
         "| Network | Gap (points) | Paired 95% CI | Independent 95% CI (earlier method) | p, null-centred (Holm) | "
         "Test images (released / regrouped) | Photo groups (released / regrouped / union) |",
         "|---|---|---|---|---|---|---|"]
    for v in gaps.values():
        L.append(f"| {v['network']} | {100 * v['gap']:+.1f} | {100 * v['ci95_paired'][0]:+.1f} to "
                 f"{100 * v['ci95_paired'][1]:+.1f} | {100 * v['ci95_independent'][0]:+.1f} to "
                 f"{100 * v['ci95_independent'][1]:+.1f} | {fp(v['p_null_centred'], B)} ({fp(v['p_holm'], B)}) | "
                 f"{v['images'][0]} / {v['images'][1]} | {v['groups'][0]} / {v['groups'][1]} / {v['groups_union']} |")
    L += ["", "## 2. External cancer-vs-rest AUROC, paired comparisons (Sri Lankan photographs)", "",
          "Paired bootstrap over merged patient groups (both models on each resample); null-centred bootstrap p; permutation p "
          "(the two models' within-model score ranks swapped for all photographs of a random half of the patient groups; Venkatraman and Begg 1996). Holm over the 8 "
          "comparisons. 'Reported' = the paper's earlier values (uncentred tail-area p).", "",
          "| View | Comparison | Difference | Paired 95% CI | p, null-centred (Holm) | p, permutation (Holm) | "
          "Reported: CI; p (Holm) | Photos / patient groups / cancer photos |",
          "|---|---|---|---|---|---|---|---|"]
    for t in ext:
        r = t["reported"]
        rep = "-" if r["diff"] is None else (f"{r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f}; {r['p']:.3f} "
                                             f"({r['p_holm']:.3f})")
        L.append(f"| {t['view']} | {t['what']} | {t['diff']:+.3f} | {t['ci95_paired_bootstrap'][0]:+.3f} to "
                 f"{t['ci95_paired_bootstrap'][1]:+.3f} | {fp(t['p_null_centred_bootstrap'], B)} "
                 f"({fp(t['p_null_centred_bootstrap_holm'], B)}) | {fp(t['p_permutation'], B)} "
                 f"({fp(t['p_permutation_holm'], B)}) | {rep} | {t['photos']} / {t['patients']} / "
                 f"{t['cancer_photos']} |")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "paired_reanalysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "paired_reanalysis.json"), "w") as f:
        json.dump({"resamples": B, "leak_gaps": gaps, "external": ext}, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
