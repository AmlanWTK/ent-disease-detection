"""paired_external_v1c.py - Paired cancer-vs-rest AUROC comparisons for the split-v1c external test, as fixed in
docs/v1c_external_protocol.md (Section 4), from saved Sri Lankan predictions only.

Primary (Holm over the 8): for whole photographs and crops,
  1. released folders (rel_shipped_6cls) vs the same files regrouped by split v1c (rel_v1c_6cls)
  2. released folders vs group split v1c (honest_v1c_6cls)
  3. random split of augmented images (aug_random_6cls) vs group split v1c
  4. v9c vs released folders
  paired bootstrap over the 651 merged patient groups, null-centred bootstrap p, permutation p (scores of the two
  models swapped for all photographs of a random half of the groups).
Secondary, interval only: v9c vs v9; honest_v1c_6cls vs honest_6cls; rel_v1c_6cls vs rel_v1_6cls.

Writes results/paper/stats/paired_external_v1c.md and .json.
Usage (repo root):  python scripts/paired_external_v1c.py [--boot 10000]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from paired_reanalysis import GROUPS, OUT, REPO, auroc, fp, holm, rankdata

DIRS = [os.path.join(REPO, "results", "paper", "external", d) for d in ("zenodo_v1c", "zenodo")]
V9C, V9 = "mouth_mod_v9c_dinov2_base_x10", "mouth_mod_v9_dinov2_base_x10"
PRIMARY = [("rel_shipped_6cls", "rel_v1c_6cls", "released folders vs the same files regrouped by split v1c"),
           ("rel_shipped_6cls", "honest_v1c_6cls", "released folders vs group split v1c"),
           ("aug_random_6cls", "honest_v1c_6cls", "random split of augmented images vs group split v1c"),
           (V9C, "rel_shipped_6cls", "v9c vs released folders")]
SECONDARY = [(V9C, V9, "v9c vs v9"),
             ("honest_v1c_6cls", "honest_6cls", "group split v1c vs group split v1"),
             ("rel_v1c_6cls", "rel_v1_6cls", "released files regrouped by v1c vs by v1")]


def load(model, view):
    for d in DIRS:
        p = os.path.join(d, f"predictions_{model}_{view}.csv")
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                return {r["name"]: (r["target"] == "cancer", float(r["p_cancer"])) for r in csv.DictReader(f)}
    raise FileNotFoundError(f"predictions_{model}_{view}.csv")


def compare(a, b, view, B, rng, pgroup, tests=True):
    pa, pb = load(a, view), load(b, view)
    names = sorted(set(pa) & set(pb))
    assert len(names) == len(pa) == len(pb), (a, b, view)
    y = np.array([pa[n][0] for n in names])
    sa, sb = np.array([pa[n][1] for n in names]), np.array([pb[n][1] for n in names])
    groups = defaultdict(list)
    for i, n in enumerate(names):
        groups[pgroup[n]].append(i)
    gl = [np.array(v) for v in groups.values()]
    d0 = auroc(sa, y) - auroc(sb, y)
    # permutation on ranks (Venkatraman and Begg 1996): AUROC depends only on ranks, and swapping raw scores between
    # models whose probability scales differ would break exchangeability under the null
    ra, rb = rankdata(sa) / len(sa), rankdata(sb) / len(sb)
    bb, pp = np.empty(B), np.empty(B)
    for k in range(B):
        idx = np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])
        bb[k] = auroc(sa[idx], y[idx]) - auroc(sb[idx], y[idx])
        if tests:
            swap = np.zeros(len(names), bool)
            for j in np.flatnonzero(rng.random(len(gl)) < 0.5):
                swap[gl[j]] = True
            pp[k] = auroc(np.where(swap, rb, ra), y) - auroc(np.where(swap, ra, rb), y)
    bb = bb[~np.isnan(bb)]
    r = {"a": a, "b": b, "view": view, "auroc_a": float(auroc(sa, y)), "auroc_b": float(auroc(sb, y)),
         "diff": float(d0), "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))],
         "photos": len(names), "patient_groups": len(gl), "cancer_photos": int(y.sum())}
    if tests:
        r["p_null_centred"] = float(np.mean(np.abs(bb - d0) >= abs(d0)))
        r["p_permutation"] = float((1 + np.sum(np.abs(pp) >= abs(d0))) / (B + 1))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B, rng = args.boot, np.random.default_rng(args.seed)
    with open(GROUPS, newline="", encoding="utf-8") as f:
        pgroup = {r["photo"]: r["patient_group"] for r in csv.DictReader(f)}
    prim, sec = [], []
    for view in ("whole", "crop"):
        for a, b, text in PRIMARY:
            prim.append(dict(compare(a, b, view, B, rng, pgroup), what=text))
        for a, b, text in SECONDARY:
            sec.append(dict(compare(a, b, view, B, rng, pgroup, tests=False), what=text))
    for k in ("p_null_centred", "p_permutation"):
        for t, p in zip(prim, holm([t[k] for t in prim])):
            t[k + "_holm"] = p
    L = ["# Split-v1c external test: paired AUROC comparisons (protocol docs/v1c_external_protocol.md)", "",
         f"Cancer vs rest on {prim[0]['photos']} Sri Lankan photographs ({prim[0]['cancer_photos']} cancer), "
         f"{prim[0]['patient_groups']} merged patient groups, {B} resamples. Produced by scripts/paired_external_v1c.py.",
         "", "## Primary (Holm over the 8 comparisons)", "",
         "| View | Comparison | AUROC A | AUROC B | A - B | Paired 95% CI | p, null-centred (Holm) | "
         "p, permutation (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for t in prim:
        L.append(f"| {t['view']} | {t['what']} | {t['auroc_a']:.3f} | {t['auroc_b']:.3f} | {t['diff']:+.3f} | "
                 f"{t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f} | {fp(t['p_null_centred'], B)} "
                 f"({fp(t['p_null_centred_holm'], B)}) | {fp(t['p_permutation'], B)} ({fp(t['p_permutation_holm'], B)}) |")
    L += ["", "## Secondary (descriptive: interval only, no test)", "",
          "| View | Comparison | AUROC A | AUROC B | A - B | Paired 95% CI |", "|---|---|---|---|---|---|"]
    for t in sec:
        L.append(f"| {t['view']} | {t['what']} | {t['auroc_a']:.3f} | {t['auroc_b']:.3f} | {t['diff']:+.3f} | "
                 f"{t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f} |")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "paired_external_v1c.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "paired_external_v1c.json"), "w") as f:
        json.dump({"resamples": B, "primary": prim, "secondary": sec}, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
