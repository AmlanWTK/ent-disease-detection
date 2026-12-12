"""results_table.py - One machine-readable table of the paper's main results, read from the result files.

Writes results/paper/results_table.csv with one row per number:
    section, analysis, condition, model, seed, view, metric, value, ci_low, ci_high, n, unit, source
Nothing is typed in by hand: every value is read from the JSON written by the script that computed it, so the table
can be checked against the manuscript and re-made after any re-run. Proportions are stored as fractions (0-1).

Usage:  python scripts/results_table.py [--out results/paper/results_table.csv]
"""
import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "results" / "paper"
COLS = ["section", "analysis", "condition", "model", "seed", "view", "metric", "value", "ci_low", "ci_high", "n",
        "unit", "source"]


def load(rel):
    p = P / rel
    return json.load(open(p)) if p.exists() else None


def ci(x):
    return (x[0], x[1]) if isinstance(x, (list, tuple)) and len(x) == 2 else ("", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", default=str(P / "results_table.csv"))
    args = ap.parse_args()
    rows = []

    def add(section, analysis, metric, value, source, condition="", model="", seed="", view="", lo="", hi="", n="",
            unit="fraction"):
        rows.append({"section": section, "analysis": analysis, "condition": condition, "model": model, "seed": seed,
                     "view": view, "metric": metric, "value": round(value, 4) if isinstance(value, float) else value,
                     "ci_low": round(lo, 4) if isinstance(lo, float) else lo,
                     "ci_high": round(hi, 4) if isinstance(hi, float) else hi, "n": n, "unit": unit,
                     "source": source})

    # 4.3 network x seed sweep on split v1c (7 classes)
    s = load("sweep_v1c/sweep.json")
    if s:
        for r in s["runs"]:
            for m in ("accuracy", "macro_f1"):
                lo, hi = ci(r.get(f"test_{m}_ci95"))
                add("4.3", "network x seed sweep, split v1c, 7 classes", m, r[f"test_{m}"],
                    "results/paper/sweep_v1c/sweep.json", r["protocol"], r["arch"], r["seed"], "", lo, hi,
                    r.get("test_photo_groups", r.get("n_test")))

    # 4.3 dataset authors' recipe on split v1c
    s = load("rashid_repro_v1c/rashid.json")
    if s:
        for r in s["runs"]:
            lo, hi = ci(r.get("test_accuracy_ci95"))
            add("4.3", "dataset authors' recipe, split v1c", "accuracy", r["test_accuracy"],
                "results/paper/rashid_repro_v1c/rashid.json", r["protocol"], "authors' recipe", r["seed"], "", lo, hi,
                r.get("test_photo_groups", r.get("n_test")))

    # 4.2 single leak-experiment run on our augmentation, group split v1c
    m = load("leak_v1c/runs/aug_group_v1c_7cls/metrics.json")
    if m:
        for k in ("accuracy", "macro_f1"):
            if f"test_{k}" in m:
                # no interval here: metrics.json resamples images; the paper's interval (leak_table.md) resamples photos
                add("4.2", "leak experiment, our augmentation, group split v1c, 7 classes", k, m[f"test_{k}"],
                    "results/paper/leak_v1c/runs/aug_group_v1c_7cls/metrics.json", "aug_group_v1c", "dinov2_base",
                    "", "", n=m.get("n_test", ""))

    # 4.4 honest benchmark: v9c
    m = load("v9c/metrics.json")
    if m:
        for k in ("accuracy", "macro_f1"):
            lo, hi = ci(m.get(f"test_{k}_ci95"))
            add("4.4", "honest benchmark, split v1c test (viewed before)", k, m[f"test_{k}"],
                "results/paper/v9c/metrics.json", "split v1c test", "v9c", "", "", lo, hi, m.get("n_test", ""))
            add("4.4", "honest benchmark, cross-validation", k, m[f"cv_{k}"], "results/paper/v9c/metrics.json",
                "split v1c train+val, 5 folds x 2 repeats", "v9c", "", "", n=m.get("n_train", "") and
                m["n_train"] + m.get("n_val", 0))

    # 4.7 external test: per model and view, then paired comparisons
    e = load("external/zenodo/external.json")
    if e:
        for r in e["results"]:
            pt, c = r["point"], r.get("ci95", {})
            for k in ("auroc", "auroc_lesions", "sens", "spec"):
                if k in pt:
                    lo, hi = ci(c.get(k))
                    add("4.7", "external test, cancer vs rest", k, pt[k], "results/paper/external/zenodo/external.json",
                        "all 714 patients", r.get("model", ""), "", r.get("view", ""), lo, hi, e["n_images"])
        for t in e["paired_auroc_tests"]:
            add("4.7", "external test, paired AUROC difference", "auroc_difference", t["diff"],
                "results/paper/external/zenodo/external.json", t["what"], f"{t['a']} - {t['b']}", "", t["view"],
                t["ci95"][0], t["ci95"][1], e["n_images"], "AUROC")
            add("4.7", "external test, paired AUROC difference", "p_holm", t["p_holm"],
                "results/paper/external/zenodo/external.json", t["what"], f"{t['a']} - {t['b']}", "", t["view"],
                unit="p")

    # 3.5 / S6d sensitivity: without the overlapping Sri Lankan patients
    x = load("external/v6_overlap/exclusion.json")
    if x:
        for title, v in x.items():
            if not isinstance(v, dict) or "auroc" not in v:
                continue
            for key, a in v["auroc"].items():
                mdl, view = key.split("|")
                add("3.5, S6d", "external sensitivity, cancer-vs-rest AUROC", "auroc", a[0],
                    "results/paper/external/v6_overlap/exclusion.json", title, mdl, "", view, a[1], a[2],
                    v["n_images"], "AUROC")
            for t in v["tests"]:
                add("3.5, S6d", "external sensitivity, paired AUROC difference", "auroc_difference", t["diff"],
                    "results/paper/external/v6_overlap/exclusion.json", f"{title}: {t['what']}",
                    f"{t['a']} - {t['b']}", "", t["view"], t["ci95"][0], t["ci95"][1], v["n_images"], "AUROC")
                add("3.5, S6d", "external sensitivity, paired AUROC difference", "p_holm", t["p_holm"],
                    "results/paper/external/v6_overlap/exclusion.json", f"{title}: {t['what']}",
                    f"{t['a']} - {t['b']}", "", t["view"], unit="p")

    # 4.8 patient leakage on the Sri Lankan photographs
    z = load("zenodo_leak/zenodo_leak.json")
    if z:
        for r in z["runs"]:
            for k in ("accuracy", "macro_f1", "balanced_accuracy"):
                if f"test_{k}" in r:
                    lo, hi = ci(r.get(f"test_{k}_ci95"))
                    add("4.8", "Sri Lankan photographs: split by photo vs by patient", k, r[f"test_{k}"],
                        "results/paper/zenodo_leak/zenodo_leak.json", r["protocol"], "dinov2_base", r["seed"], "",
                        lo, hi, r.get("test_photo_groups", r.get("n_test")))

    # 4.9 leak dose-response (S13)
    ld = load("leak_dose/leak_dose.json")
    if ld:
        for r in ld["runs"]:
            cond = f"leaked {int(round(r['fraction'] * 100))}%, {r['copy_type']} copies"
            for k, nk in (("acc_all", "n_all"), ("acc_leaked", "n_leaked"), ("acc_not_leaked", "n_not_leaked")):
                if r.get(k) is not None:
                    add("4.9, S13", "leak dose-response, split v1c test photographs", "accuracy", r[k],
                        "results/paper/leak_dose/leak_dose.json", cond, "dinov2_base", r["seed"],
                        {"acc_all": "all", "acc_leaked": "leaked", "acc_not_leaked": "not leaked"}[k], n=r[nk])
        for ct, v in ld.get("slope_points_per_10pct", {}).items():
            add("4.9, S13", "leak dose-response slope", "points per 10% leaked", v,
                "results/paper/leak_dose/leak_dose.json", f"{ct} copies", "dinov2_base", unit="points")

    # S12 copy-detection benchmark (share of copies found at the 0.5% false-match threshold, and at fixed operating points)
    cb = load("copy_benchmark/copy_benchmark.json")
    if cb:
        for kind, dets in cb["summary"].items():
            for det, v in dets.items():
                for k, view in (("found", "threshold at 0.5% false matches"), ("top1", "top-ranked original"),
                                ("found_fixed", "paper operating point")):
                    if v.get(k) is not None:
                        add("S12", "copy-detection benchmark", "share of copies found", v[k],
                            "results/paper/copy_benchmark/copy_benchmark.json", kind, det, "", view, n=v["n"])

    # 4.10 Kaggle "Oral Diseases": random vs copy-group split (S14)
    ko = load("kaggle_oral/leak/leak.json")
    if ko:
        for r in ko["runs"]:
            add("4.10, S14", "Kaggle Oral Diseases: random vs copy-group split", "accuracy", r["acc_all"],
                "results/paper/kaggle_oral/leak/leak.json", r["protocol"], "dinov2_base", r["seed"], "", n=r["n_all"])
            add("4.10, S14", "Kaggle Oral Diseases: random vs copy-group split", "macro_f1", r["test_macro_f1"],
                "results/paper/kaggle_oral/leak/leak.json", r["protocol"], "dinov2_base", r["seed"], "", n=r["n_all"])

    # 4.7, S6e-S6h: added external measures and within-category leak comparisons
    ex = load("external/extra/extra.json")
    if ex:
        src = "results/paper/external/extra/extra.json"
        for key, r in ex["models"].items():
            m, v = key.split("|")
            for k in ("auroc", "auprc", "sens", "spec", "ppv", "npv"):
                add("4.7, S6e", "external test, cancer vs rest (added measures)", k, r[k]["value"], src, "", m, "", v,
                    r[k]["ci95"][0], r[k]["ci95"][1], ex["n_photos"])
            for k in ("mean_pred", "ece", "brier", "slope"):
                add("4.7, S6f", "external test, calibration of p(cancer)", k, r["calibration"][k], src, "", m, "", v)
            for c, val in r["auroc_cancer_vs"].items():
                add("4.7, S6g", "external test, AUROC of cancer against one category", "auroc", val, src, f"vs {c}", m, "", v)
        for g in ex["gaps"]:
            add("4.7, S6h", "external test, paired difference within subset", f"{g['metric'].lower()}_difference", g["diff"],
                src, f"{g['subset']}; share of resamples first lower {g['share_first_lower']:.3f}",
                f"{g['first']} - {g['second']}", "", g["view"], g["ci95"][0], g["ci95"][1], g["n_photos"])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by[r["section"]] = by.get(r["section"], 0) + 1
    print(f"[results_table] {len(rows)} rows -> {args.out}  " + ", ".join(f"{k}: {v}" for k, v in by.items()))


if __name__ == "__main__":
    main()
