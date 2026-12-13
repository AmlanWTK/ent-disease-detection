"""Cancer-vs-rest AUROC on the Sri Lankan photographs by patient sex and age band (Supplement S6i).

Descriptive only: no significance tests. For each subgroup it reports the number of patients, photographs and cancer
patients, each model's AUROC with a 95% bootstrap interval over the subgroup's patients, and the paired AUROC
difference for each leaky-vs-controlled pair of external_eval.PAIRS. Cells with fewer than --min-cancer cancer
patients are left blank, because an AUROC from a handful of patients is not interpretable.

Uses only the saved per-photo predictions (results/paper/external/zenodo/predictions_*.csv) and the dataset's
Patientwise_Data.csv (Patient ID, Age, Gender). No images, no GPU. Per-patient sex and age never leave this machine:
the outputs hold counts and statistics only.

  python scripts/external_subgroups.py                  # finds data/external/**/Patientwise_Data.csv
  python scripts/external_subgroups.py --patients "<path>/Patientwise_Data.csv"
  python scripts/external_subgroups.py --stand-in       # code check only: invented sex and age, not for the paper

Writes results/paper/external/subgroups/{subgroups.md, subgroups.json}.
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
from external_extra import auroc, boot_idx, ci, load_model, patient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/paper/external/subgroups"
MODELS = ["mouth_mod_v9_dinov2_base_x10", "mouth_mod_v7_dinov2_base", "honest_6cls", "rel_v1_6cls",
          "rel_shipped_6cls", "aug_random_6cls"]
VIEWS = ["whole", "crop"]
AGE_BANDS = [("age < 40", 0, 40), ("age 40-59", 40, 60), ("age >= 60", 60, 200)]


def pid_key(s):
    """'R-01', 'R-1', 'R01', 'r 001' -> 'R|1': letters and numbers, leading zeros dropped."""
    parts = re.findall(r"[A-Za-z]+|\d+", str(s))
    return "|".join(p.upper() if p.isalpha() else str(int(p)) for p in parts)


def load_patients(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    col = {re.sub(r"[\s_]+", " ", k.strip().lower()): k for k in rows[0]}
    k_id = col.get("patient id")
    k_age = col.get("age")
    k_sex = col.get("gender") or col.get("sex")
    if not (k_id and k_age and k_sex):
        sys.exit(f"expected Patient ID, Age and Gender columns; found {list(rows[0])}")
    out = {}
    for r in rows:
        sex = r[k_sex].strip().upper()[:1]
        try:
            age = float(r[k_age])
        except ValueError:
            age = np.nan
        out[pid_key(r[k_id])] = (sex, age)
    return out


def stand_in(pats):
    rng = np.random.default_rng(7)
    return {pid_key(p): (("M", "F")[rng.integers(2)], float(rng.integers(5, 90))) for p in pats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", help="Patientwise_Data.csv (searched under data/external if omitted)")
    ap.add_argument("--stand-in", action="store_true", help="code check: invented sex and age")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-cancer", type=int, default=10, help="fewest cancer patients for an AUROC to be shown")
    args = ap.parse_args()

    base_rows, _, _ = load_model(MODELS[0], "whole")
    names = [r["name"] for r in base_rows]
    y = np.array([r["target"] == "cancer" for r in base_rows])
    pat_of = np.array([patient(n) for n in names])
    if args.stand_in:
        demo = stand_in(set(pat_of))
        out = OUT / "stand_in"
        print("[subgroups] STAND-IN sex and age (code check only; not for the paper)")
    else:
        path = args.patients or next(iter(glob.glob(str(ROOT / "data/external/**/Patientwise_Data.csv"),
                                                   recursive=True)), None)
        if not path:
            sys.exit("Patientwise_Data.csv not found; pass --patients")
        demo = load_patients(path)
        out = OUT
    missing = sorted({p for p in pat_of if pid_key(p) not in demo})
    if missing:
        sys.exit(f"{len(missing)} of {len(set(pat_of))} patients in the predictions have no row in the patient "
                 f"table (IDs do not match; e.g. key {pid_key(missing[0])!r}); nothing written")
    sex = np.array([demo[pid_key(p)][0] for p in pat_of])
    age = np.array([demo[pid_key(p)][1] for p in pat_of])

    groups = [("all patients", np.ones(len(names), bool)),
              ("male", sex == "M"), ("female", sex == "F")]
    groups += [(lab, (age >= lo) & (age < hi)) for lab, lo, hi in AGE_BANDS]

    scores = {}
    for m in MODELS:
        for v in VIEWS:
            rows, P, cls = load_model(m, v)
            assert [r["name"] for r in rows] == names, f"photo order differs in {m} {v}"
            scores[(m, v)] = P[:, cls.index("cancer")]

    res = []
    for gname, mask in groups:
        idx = np.flatnonzero(mask)
        pats = defaultdict(list)
        for i in idx:
            pats[pat_of[i]].append(i)
        pats = {k: np.array(v) for k, v in pats.items()}
        n_cp = len({pat_of[i] for i in idx if y[i]})
        g = {"group": gname, "patients": len(pats), "photos": int(len(idx)), "cancer_patients": n_cp,
             "cancer_photos": int(y[idx].sum()), "shown": n_cp >= args.min_cancer, "auroc": {}, "pairs": {}}
        print(f"[subgroups] {gname:14s} patients {len(pats):3d}  photos {len(idx):4d}  "
              f"cancer patients {n_cp:3d}  cancer photos {int(y[idx].sum()):3d}")
        if g["shown"]:
            for v in VIEWS:
                rng = np.random.default_rng(0)
                boots = [boot_idx(pats, rng) for _ in range(args.boot)]
                for m in MODELS:
                    s = scores[(m, v)]
                    g["auroc"][f"{m}|{v}"] = {"value": float(auroc(s[idx], y[idx])),
                                             "ci95": ci([auroc(s[b], y[b]) for b in boots])}
                for a, b, _ in PAIRS:
                    sa, sb = scores[(a, v)], scores[(b, v)]
                    d = [auroc(sa[bb], y[bb]) - auroc(sb[bb], y[bb]) for bb in boots]
                    g["pairs"][f"{a}|{b}|{v}"] = {"diff": float(auroc(sa[idx], y[idx]) - auroc(sb[idx], y[idx])),
                                                 "ci95": ci(d)}
        res.append(g)

    out.mkdir(parents=True, exist_ok=True)
    json.dump({"min_cancer_patients": args.min_cancer, "boot": args.boot, "stand_in": args.stand_in,
               "age_bands": [b[0] for b in AGE_BANDS], "groups": res},
              open(out / "subgroups.json", "w"), indent=1)

    f3 = lambda r: f"{r['value']:.3f} ({r['ci95'][0]:.3f}-{r['ci95'][1]:.3f})"  # noqa: E731
    fd = lambda r: f"{r['diff']:+.3f} ({r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f})"  # noqa: E731
    L = ["# Sri Lankan photographs: cancer-vs-rest AUROC by sex and age band", "",
         ("**STAND-IN sex and age: code check only.**\n" if args.stand_in else "") +
         f"Descriptive only, no tests. 95% intervals: {args.boot} bootstrap resamples over the subgroup's patients. "
         f"Cells with fewer than {args.min_cancer} cancer patients are left blank. Sex as recorded in the dataset's "
         "Gender field (M/F).", "",
         "| Subgroup | Patients | Photos | Cancer patients | Cancer photos |", "| --- | --- | --- | --- | --- |"]
    L += [f"| {g['group']} | {g['patients']} | {g['photos']} | {g['cancer_patients']} | {g['cancer_photos']} |"
          for g in res]
    for v in VIEWS:
        L += ["", f"## AUROC, {v} photographs", "",
              "| Model | " + " | ".join(g["group"] for g in res) + " |", "| --- |" + " --- |" * len(res)]
        for m in MODELS:
            L.append(f"| {MODEL_TEXT[m]} | " + " | ".join(
                f3(g["auroc"][f"{m}|{v}"]) if g["shown"] else "-" for g in res) + " |")
        L += ["", f"## Paired AUROC difference (first minus second), {v} photographs", "",
              "| Pair | " + " | ".join(g["group"] for g in res) + " |", "| --- |" + " --- |" * len(res)]
        for a, b, text in PAIRS:
            L.append(f"| {text} | " + " | ".join(
                fd(g["pairs"][f"{a}|{b}|{v}"]) if g["shown"] else "-" for g in res) + " |")
    (out / "subgroups.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[subgroups] wrote {out / 'subgroups.md'} and subgroups.json (counts and statistics only)")


if __name__ == "__main__":
    main()
