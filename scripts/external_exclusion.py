"""Sensitivity check: the external results without the Sri Lankan patients found in the Roboflow PANGIL collection.

PANGIL re-uploads part of the Sri Lankan set (results/paper/external/v6_overlap/). No externally tested model was
trained on it, but v6 was, so this re-runs the cancer-vs-rest AUROCs and the paired comparisons of external_eval.py
after removing every patient with a photo found in PANGIL (a superset of the 4 patients whose photos reached v6).

Uses only the saved per-photo predictions (results/paper/external/zenodo/predictions_*.csv); no images, no GPU.
Patient ID = the first two '-' parts of the photo name (e.g. R-252-03 -> R-252), which gives the 714 patients of the
main analysis. Writes results/paper/external/v6_overlap/exclusion.{md,json}.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from external_eval import MODEL_TEXT, PAIRS, auroc, paired_auroc_tests  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "results/paper/external/zenodo"
OUT = ROOT / "results/paper/external/v6_overlap"
MODELS = ["mouth_mod_v9_dinov2_base_x10", "mouth_mod_v7_dinov2_base", "honest_6cls", "rel_v1_6cls",
          "rel_shipped_6cls", "aug_random_6cls"]


def patient(name):
    return "-".join(name.split("-")[:2])


def load(model, view):
    rows = list(csv.DictReader(open(PRED / f"predictions_{model}_{view}.csv")))
    return {r["name"]: (r["target"], float(r["p_cancer"])) for r in rows}


def auroc_ci(score, pos, pats, boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, p in enumerate(pats):
        groups[p].append(i)
    plist = list(groups.values())
    vals = []
    for _ in range(boot):
        idx = np.concatenate([plist[j] for j in rng.integers(0, len(plist), len(plist))])
        vals.append(auroc(score[idx], pos[idx]))
    vals = np.array(vals)
    vals = vals[~np.isnan(vals)]
    return auroc(score, pos), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run(names, excluded_pats):
    keep = [n for n in names if patient(n) not in excluded_pats]
    items, results, aurocs = None, [], {}
    for view in ("whole", "crop"):
        for m in MODELS:
            p = load(m, view)
            if items is None:
                items = [{"name": n, "target": p[n][0], "patient": patient(n)} for n in keep]
            s = np.array([p[n][1] for n in keep])
            pos = np.array([it["target"] == "cancer" for it in items])
            aurocs[(m, view)] = auroc_ci(s, pos, [it["patient"] for it in items])
            results.append({"model": m, "view": view, "_score": s})
    tests = paired_auroc_tests(items, results)
    return items, aurocs, tests


def main():
    ov = json.load(open(OUT / "overlap.json"))
    sl = {p["sri_lanka"].rsplit(".", 1)[0] for p in ov["pairs"] if p["copy"]}
    excl = {patient(s) for s in sl}
    names = list(load(MODELS[0], "whole"))
    assert len({patient(n) for n in names}) == 714, "patient rule does not reproduce the 714 patients"

    full_items, full_auc, full_tests = run(names, set())
    items, auc, tests = run(names, excl)
    n_c = sum(it["target"] == "cancer" for it in items)
    n_c_full = sum(it["target"] == "cancer" for it in full_items)

    L = ["# External results without the patients found in PANGIL", "",
         f"Removed every Sri Lankan patient with a photo found in the Roboflow PANGIL collection: {len(excl)} patients "
         f"({len(sl)} matched photos; all their photos removed). Left: {len(items)} of {len(full_items)} photos, "
         f"{len({it['patient'] for it in items})} of 714 patients, {n_c} of {n_c_full} cancer photos. No externally "
         "tested model was trained on PANGIL; this checks that the results do not depend on these patients.", "",
         "## Cancer-vs-rest AUROC (95% CI, bootstrap over patients)", "",
         "| Model | View | All 714 patients | Without PANGIL patients |", "|---|---|---|---|"]
    for view in ("whole", "crop"):
        for m in MODELS:
            a, b = full_auc[(m, view)], auc[(m, view)]
            L.append(f"| {MODEL_TEXT[m]} | {view} | {a[0]:.3f} ({a[1]:.2f}-{a[2]:.2f}) | {b[0]:.3f} ({b[1]:.2f}-{b[2]:.2f}) |")
    L += ["", "## Paired comparisons (Holm over the same 8)", "",
          "| View | Comparison | All: difference, Holm p | Without PANGIL patients: difference (95% CI), Holm p |",
          "|---|---|---|---|"]
    for f, t in zip(full_tests, tests):
        assert (f["a"], f["b"], f["view"]) == (t["a"], t["b"], t["view"])
        L.append(f"| {t['view']} | {t['what']} | {f['diff']:+.3f}, {f['p_holm']:.3f} | "
                 f"{t['diff']:+.3f} ({t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f}), {t['p_holm']:.3f} |")
    (OUT / "exclusion.md").write_text("\n".join(L) + "\n")
    json.dump({"excluded_patients": len(excl), "matched_photos": len(sl), "n_images": len(items),
               "n_patients": len({it['patient'] for it in items}), "n_cancer": n_c,
               "auroc": {f"{m}|{v}": a for (m, v), a in auc.items()},
               "auroc_full": {f"{m}|{v}": a for (m, v), a in full_auc.items()},
               "tests": tests, "tests_full": full_tests}, open(OUT / "exclusion.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
