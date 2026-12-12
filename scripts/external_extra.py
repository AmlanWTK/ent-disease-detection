"""Extra external analyses on the Sri Lankan photographs (Supplement S6e-S6h).

Uses only the saved per-photo predictions of external_eval.py (results/paper/external/zenodo/predictions_*.csv) and
the dataset's own label file (Imagewise_Data.csv, for the category of each photo: Healthy / Benign / OPMD / OCA).
No images, no GPU, no retraining, no threshold is tuned: the decision rule is each model's own (argmax), as in S6a.

  D. Cancer vs everything else, per model and view: AUROC, AUPRC, sensitivity, specificity, PPV, NPV at the observed
     prevalence, and calibration of p(cancer) (mean predicted vs observed, ECE over 10 bins, Brier score, calibration
     slope). Which category the model calls cancer, and the confusion of category x predicted MOD class.
  E. Is the leak penalty robust? For each pair of models in external_eval.PAIRS, the paired AUROC difference on
     all photos, without healthy photos, and cancer against each category alone; AUPRC difference; and the share of
     patient-bootstrap resamples in which the first (leaky) model scores lower.

Intervals: 95%, bootstrap over patients (patient = first two '-' parts of the photo name; 714 patients).

  python scripts/external_extra.py --labels "<path>/Imagewise_Data.csv"
  python scripts/external_extra.py --stand-in      # code check only: category guessed from the saved target column

Writes results/paper/external/extra/{extra.md, extra.json} (counts and statistics only; no image names).
"""
import argparse
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from external_eval import MODEL_TEXT, PAIRS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "results/paper/external/zenodo"
OUT = ROOT / "results/paper/external/extra"
MODELS = ["mouth_mod_v9_dinov2_base_x10", "mouth_mod_v7_dinov2_base", "honest_6cls", "rel_v1_6cls",
          "rel_shipped_6cls", "aug_random_6cls"]
VIEWS = ["whole", "crop"]
CATS = ["Healthy", "Benign", "OPMD", "OCA"]


def patient(name):
    return "-".join(name.split("-")[:2])


def norm_cat(c):
    c = re.sub(r"\s+", "", (c or "")).lower()
    return {"healthy": "Healthy", "benign": "Benign", "opmd": "OPMD", "oca": "OCA"}.get(c)


def load_labels(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    col = {re.sub(r"\s+", " ", k.strip().lower()): k for k in rows[0]}
    k_name, k_cat = col["image name"], col["category"]
    out = {}
    for r in rows:
        stem = Path(r[k_name].strip()).stem
        out[stem] = norm_cat(r[k_cat])
    return out


def stand_in(rows):
    m = {"cancer": "OCA", "healthy": "Healthy", "OLP": "OPMD", "OLP/LR": "OPMD"}
    return {r["name"]: m.get(r["target"], "Benign") for r in rows}


def auroc(s, y):
    y = y.astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = np.empty(len(s))
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    i = 0
    while i < len(ss):                     # average ranks for ties
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(s, y):                           # average precision
    y = y.astype(bool)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-s, kind="mergesort")
    yy = y[o]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return prec[yy].sum() / y.sum()


def calib(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    brier = np.mean((p - y) ** 2)
    x = np.log(p / (1 - p))                # calibration slope: logistic regression of y on logit(p)
    a, b = 0.0, 1.0
    for _ in range(50):
        z = 1 / (1 + np.exp(-(a + b * x)))
        w = z * (1 - z) + 1e-9
        g = np.array([np.sum(y - z), np.sum((y - z) * x)])
        H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-8:
            break
    return {"mean_pred": float(p.mean()), "observed": float(y.mean()), "ece": float(ece), "brier": float(brier),
            "slope": float(b)}


def point(p, pred_c, y):
    tp = (pred_c & y).sum(); fp = (pred_c & ~y).sum(); fn = (~pred_c & y).sum(); tn = (~pred_c & ~y).sum()
    d = lambda a, b: a / b if b else np.nan  # noqa: E731
    return {"auroc": auroc(p, y), "auprc": auprc(p, y), "sens": d(tp, tp + fn), "spec": d(tn, tn + fp),
            "ppv": d(tp, tp + fp), "npv": d(tn, tn + fn)}


def boot_idx(pats, rng):
    keys = list(pats)
    pick = rng.integers(0, len(keys), len(keys))
    return np.concatenate([pats[keys[k]] for k in pick])


def ci(vals):
    v = np.array([x for x in vals if not np.isnan(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def load_model(model, view):
    rows = list(csv.DictReader(open(PRED / f"predictions_{model}_{view}.csv")))
    pcols = [k for k in rows[0] if k.startswith("p_")]
    P = np.array([[float(r[k]) for k in pcols] for r in rows])
    cls = [k[2:] for k in pcols]
    return rows, P, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="Imagewise_Data.csv of the Sri Lankan dataset (searched under data/external if omitted)")
    ap.add_argument("--stand-in", action="store_true", help="code check: guess the category from the target column")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    base_rows, _, _ = load_model(MODELS[0], "whole")
    names = [r["name"] for r in base_rows]
    if args.stand_in:
        cat_of = stand_in(base_rows)
        out = OUT / "stand_in"
        print("[extra] STAND-IN categories (code check only; not for the paper)")
    else:
        lab = args.labels or next(iter(glob.glob(str(ROOT / "data/external/**/Imagewise_Data.csv"), recursive=True)), None)
        if not lab:
            sys.exit("Imagewise_Data.csv not found; pass --labels")
        cat_of = load_labels(lab)
        out = OUT
    missing = [n for n in names if not cat_of.get(n)]
    if missing:
        sys.exit(f"{len(missing)} photos without a category, e.g. {missing[:3]}")
    cat = np.array([cat_of[n] for n in names])
    y = cat == "OCA"
    tgt = np.array([r["target"] for r in base_rows])
    if not args.stand_in:
        agree = ((tgt == "cancer") == y).mean()
        print(f"[extra] category OCA agrees with the saved cancer target on {agree:.1%} of photos")
        if agree < 1:
            sys.exit("cancer labels disagree with the saved predictions; check the label file")
    pats = defaultdict(list)
    for i, n in enumerate(names):
        pats[patient(n)].append(i)
    pats = {k: np.array(v) for k, v in pats.items()}
    print(f"[extra] {len(names)} photos, {len(pats)} patients, categories " +
          ", ".join(f"{c} {int((cat == c).sum())}" for c in CATS))

    res, scores = {}, {}
    for m in MODELS:
        for v in VIEWS:
            rows, P, cls = load_model(m, v)
            assert [r["name"] for r in rows] == names, f"photo order differs in {m} {v}"
            ci_ = cls.index("cancer")
            p = P[:, ci_]
            pred = np.array(cls)[P.argmax(1)]
            pc = pred == "cancer"
            scores[(m, v)] = p
            pt = point(p, pc, y)
            rng = np.random.default_rng(0)
            bs = defaultdict(list)
            for _ in range(args.boot):
                ix = boot_idx(pats, rng)
                for k, val in point(p[ix], pc[ix], y[ix]).items():
                    bs[k].append(val)
            r = {k: {"value": float(pt[k]), "ci95": ci(bs[k])} for k in pt}
            r["calibration"] = calib(p, y.astype(float))
            r["called_cancer_by_category"] = {c: float(pc[cat == c].mean()) for c in CATS}
            r["auroc_cancer_vs"] = {c: float(auroc(p[(cat == c) | y], y[(cat == c) | y])) for c in CATS if c != "OCA"}
            r["confusion"] = {c: {k: int(((cat == c) & (pred == k)).sum()) for k in cls} for c in CATS}
            res[f"{m}|{v}"] = r
            print(f"[extra] {m:30s} {v:5s} AUROC {pt['auroc']:.3f} AUPRC {pt['auprc']:.3f} PPV {pt['ppv']:.3f} "
                  f"NPV {pt['npv']:.3f} ECE {r['calibration']['ece']:.3f}")

    subsets = {"all photos": np.ones(len(y), bool), "without healthy photos": cat != "Healthy",
               "cancer vs OPMD": (cat == "OPMD") | y, "cancer vs benign": (cat == "Benign") | y,
               "cancer vs healthy": (cat == "Healthy") | y}
    gaps = []
    for a, b, what in PAIRS:
        for v in VIEWS:
            pa, pb = scores[(a, v)], scores[(b, v)]
            for sname, mask in subsets.items():
                for metric, fn in (("AUROC", auroc), ("AUPRC", auprc)):
                    if metric == "AUPRC" and sname != "all photos":
                        continue
                    d0 = fn(pa[mask], y[mask]) - fn(pb[mask], y[mask])
                    rng = np.random.default_rng(1)
                    ds = []
                    for _ in range(args.boot):
                        ix = boot_idx(pats, rng)
                        ix = ix[mask[ix]]
                        ds.append(fn(pa[ix], y[ix]) - fn(pb[ix], y[ix]))
                    ds = np.array([d for d in ds if not np.isnan(d)])
                    gaps.append({"first": a, "second": b, "what": what, "view": v, "subset": sname, "metric": metric,
                                 "n_photos": int(mask.sum()), "n_cancer": int((mask & y).sum()), "diff": float(d0),
                                 "ci95": ci(ds), "share_first_lower": float((ds < 0).mean())})

    out.mkdir(parents=True, exist_ok=True)
    json.dump({"n_photos": len(names), "n_patients": len(pats), "categories": {c: int((cat == c).sum()) for c in CATS},
               "boot": args.boot, "stand_in": bool(args.stand_in), "models": res, "gaps": gaps},
              open(out / "extra.json", "w"), indent=1)

    f = lambda r, k: f"{100 * r[k]['value']:.1f}% ({100 * r[k]['ci95'][0]:.0f}–{100 * r[k]['ci95'][1]:.0f})"  # noqa: E731
    g = lambda r, k: f"{r[k]['value']:.3f} ({r[k]['ci95'][0]:.2f}–{r[k]['ci95'][1]:.2f})"  # noqa: E731
    L = ["# External test: extra analyses (S6e-S6h)", "",
         f"{len(names)} photographs, {len(pats)} patients: " + ", ".join(f"{c} {int((cat == c).sum())}" for c in CATS) +
         f". Cancer = OCA (prevalence {y.mean():.1%}). Decision rule: each model's own (argmax), not tuned. 95% intervals: "
         f"{args.boot} bootstrap resamples over patients." + (" **STAND-IN categories: code check only.**" if args.stand_in else ""),
         "", "## S6e. Cancer versus everything else: more measures", "",
         "| Model | View | AUROC | AUPRC | Sensitivity | Specificity | PPV | NPV |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for v in VIEWS:
            r = res[f"{m}|{v}"]
            L.append(f"| {MODEL_TEXT[m]} | {v} | {g(r, 'auroc')} | {g(r, 'auprc')} | {f(r, 'sens')} | {f(r, 'spec')} | "
                     f"{f(r, 'ppv')} | {f(r, 'npv')} |")
    L += ["", "## S6f. Calibration of p(cancer)", "",
          "| Model | View | Mean predicted | Observed | ECE (10 bins) | Brier | Calibration slope |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for v in VIEWS:
            c = res[f"{m}|{v}"]["calibration"]
            L.append(f"| {MODEL_TEXT[m]} | {v} | {100 * c['mean_pred']:.1f}% | {100 * c['observed']:.1f}% | {c['ece']:.3f} | "
                     f"{c['brier']:.3f} | {c['slope']:.2f} |")
    L += ["", "## S6g. By category: share called cancer, and AUROC of cancer against each category alone", "",
          "| Model | View | Called cancer: healthy | benign | OPMD | cancer (sensitivity) | AUROC vs healthy | vs benign | vs OPMD |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for v in VIEWS:
            r = res[f"{m}|{v}"]
            cc, av = r["called_cancer_by_category"], r["auroc_cancer_vs"]
            L.append(f"| {MODEL_TEXT[m]} | {v} | " + " | ".join(f"{100 * cc[c]:.1f}%" for c in CATS) + " | " +
                     " | ".join(f"{av[c]:.3f}" for c in ("Healthy", "Benign", "OPMD")) + " |")
    L += ["", "Confusion matrices (category x predicted MOD class) are in extra.json.", "",
          "## S6h. Is the leak penalty robust? Paired differences, first minus second model", "",
          "| Comparison | View | Subset | Photos (cancer) | Measure | Difference (95% CI) | Resamples with first lower |",
          "|---|---|---|---|---|---|---|"]
    for d in gaps:
        L.append(f"| {d['what']} | {d['view']} | {d['subset']} | {d['n_photos']} ({d['n_cancer']}) | {d['metric']} | "
                 f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) | {100 * d['share_first_lower']:.1f}% |")
    (out / "extra.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[extra] wrote {out / 'extra.md'}")


if __name__ == "__main__":
    main()
