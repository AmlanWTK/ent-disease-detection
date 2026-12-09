"""
mod_cancer_stats.py - Cancer detection and calibration on the honest MOD test photographs (pre-submission review C4,
D3). No training: reads the per-image predictions that paper_stats.py also uses (models/*/test_predictions.csv and,
for ensembles, oof_predictions.csv on the 427 train+val photographs).

Per model:
  1. Cancer vs everything else on the 74 test photographs (the same measure as the Sri Lankan external test):
     AUROC of p(cancer) (6-class models) or p(MC) + p(OC) (7-class models), sensitivity and specificity of the
     predicted class, 95% intervals from a bootstrap over test photographs (2,000 resamples).
  2. Calibration before and after temperature scaling. The temperature T is fitted on the OUT-OF-FOLD predictions
     only (minimum negative log-likelihood of softmax(log p / T), grid search), then applied once to the test
     predictions: expected calibration error (ECE, 10 bins) and Brier score, before and after. Models without
     out-of-fold predictions are reported without scaling.

Writes results/paper/stats/cancer_calibration.md and cancer_calibration.json.

Usage (repo root):  python scripts/mod_cancer_stats.py [--models models]
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_stats as ps  # noqa: E402
from external_eval import auroc  # noqa: E402

CANCER = ("cancer", "MC", "OC")


def cancer_score(t):
    idx = [i for i, c in enumerate(t["classes"]) if c in CANCER]
    if not idx:
        return None, None, None
    score = t["p"][:, idx].sum(1)
    is_c = np.isin(t["y"], idx)
    pred_c = np.isin(t["pred"], idx)
    return score, is_c, pred_c


def scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(p, y):
    grid = np.exp(np.linspace(np.log(0.25), np.log(6.0), 400))
    losses = [nll(scale(p, T), y) for T in grid]
    return float(grid[int(np.argmin(losses))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default=os.path.join("results", "paper", "stats"))
    args = ap.parse_args()

    models = [m for m in ps.discover(args.models)
              if not m["leak"] or m["name"] in ("honest_6cls", "honest_7cls")]   # honest split only
    if not models:
        sys.exit(f"no test_predictions.csv under {args.models} (run this on the training PC)")
    out = {}
    for m in models:
        t = m["test"]
        score, is_c, pred_c = cancer_score(t)
        if score is None:
            continue
        idx = ps.boot_idx(len(t["y"]), groups=t["groups"])

        def stats(ii):
            c, pc = is_c[ii], pred_c[ii]
            return (auroc(score[ii], c), pc[c].mean() if c.any() else np.nan,
                    (~pc[~c]).mean() if (~c).any() else np.nan)
        point = stats(np.arange(len(t["y"])))
        boots = np.array([stats(ii) for ii in idx])
        ci = [[float(np.nanpercentile(boots[:, k], 2.5)), float(np.nanpercentile(boots[:, k], 97.5))] for k in range(3)]
        r = {"n_test": len(t["y"]), "n_cancer": int(is_c.sum()), "auroc": point[0], "sensitivity": float(point[1]),
             "specificity": float(point[2]), "ci95": {"auroc": ci[0], "sensitivity": ci[1], "specificity": ci[2]},
             "ece": ps.ece(t["p"], t["y"]), "brier": ps.brier(t["p"], t["y"]), "temperature": None}
        if m["oof"] is not None and m["oof"]["classes"] == t["classes"]:
            T = fit_temperature(m["oof"]["p"], m["oof"]["y"])
            pt = scale(t["p"], T)
            r.update({"temperature": T, "ece_scaled": ps.ece(pt, t["y"]), "brier_scaled": ps.brier(pt, t["y"]),
                      "oof_ece": ps.ece(m["oof"]["p"], m["oof"]["y"]),
                      "oof_ece_scaled": ps.ece(scale(m["oof"]["p"], T), m["oof"]["y"])})
        out[m["name"]] = r

    L = ["# Cancer detection and calibration on the honest MOD test photographs", "",
         "Cancer = MC + OC (7-class models) or the merged cancer class (6-class models). 95% intervals: bootstrap over "
         "test photographs (2,000 resamples). Temperature fitted on out-of-fold predictions only, then applied once.",
         "", "| Model | Test photos (cancer) | Cancer AUROC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | "
         "ECE | ECE after scaling (T) | Brier | Brier after scaling |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in out.items():
        c = r["ci95"]
        sc = (f"{r['ece_scaled']:.3f} (T = {r['temperature']:.2f})" if r["temperature"] else "- (no OOF)")
        bs = f"{r['brier_scaled']:.3f}" if r["temperature"] else "-"
        L.append(f"| {name} | {r['n_test']} ({r['n_cancer']}) | {r['auroc']:.3f} ({c['auroc'][0]:.2f}-{c['auroc'][1]:.2f}) | "
                 f"{100 * r['sensitivity']:.0f}% ({100 * c['sensitivity'][0]:.0f}-{100 * c['sensitivity'][1]:.0f}) | "
                 f"{100 * r['specificity']:.0f}% ({100 * c['specificity'][0]:.0f}-{100 * c['specificity'][1]:.0f}) | "
                 f"{r['ece']:.3f} | {sc} | {r['brier']:.3f} | {bs} |")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "cancer_calibration.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.out, "cancer_calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(L))
    print(f"\nSaved {args.out}/cancer_calibration.md and cancer_calibration.json")


if __name__ == "__main__":
    main()
