"""Specialist review analysis (PROTOCOL.md Sections 6 and 7, as amended 21 December 2026).

Run on the PC, after the joint discussion is recorded, from the repository root:
    python scripts/specialist_analysis.py

Reads (all under data/specialist_review/, git-ignored):
  key_PRIVATE.csv                          review_id, image_name, patient, category (OCA/Healthy/Benign/OPMD), stratum
  answers_specialist1_A.csv                specialist 1, independent (file A)
  answers_specialist2_C.csv                specialist 2, independent (file C)
  discussion_agreed_FINAL_2026-12-24.csv   agreed category for the 79 photographs on which A and C differ
and the per-photograph model predictions in results/paper/external/zenodo/predictions_<model>_<view>.csv.

Writes aggregate results only (safe to commit):
  results/paper/specialist_review/specialist_results.md and .json
Per-photograph reference labels stay in data/specialist_review/reference_PRIVATE.csv (git-ignored).

  --stand-in   test run with a made-up key (random photographs); numbers are meaningless, nothing is written to results/
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/specialist_review"
PRED = ROOT / "results/paper/external/zenodo"
OUT = ROOT / "results/paper/specialist_review"

CAT4 = ["Healthy", "Benign", "Potentially malignant (OPMD)", "Oral cancer"]
DS2SP = {"OCA": "Oral cancer", "Healthy": "Healthy", "Benign": "Benign", "OPMD": "Potentially malignant (OPMD)"}
POP = {"OCA": 129, "Healthy": 722, "Benign": 748, "OPMD": 1387}          # evaluated photographs per category (Sec. 2)
MODELS = [("rel_shipped_6cls", "released folders (leaky)"),
          ("rel_v1_6cls", "same released files, regrouped by photograph"),
          ("aug_random_6cls", "augmented MOD, random split (leaky)"),
          ("honest_6cls", "our group split"),
          ("mouth_mod_v9_dinov2_base_x10", "v9 development model"),
          ("mouth_mod_v7_dinov2_base", "v7 development model")]
PAIRS = [("rel_shipped_6cls", "rel_v1_6cls", "released folders vs same files regrouped"),
         ("rel_shipped_6cls", "honest_6cls", "released folders vs our group split"),
         ("aug_random_6cls", "honest_6cls", "augmented random split vs our group split"),
         ("mouth_mod_v9_dinov2_base_x10", "rel_shipped_6cls", "v9 vs released folders")]
BOOT, SEED = 2000, 0


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def kappa(a, b, labels):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def kappa_ci(a, b, labels, rng):
    a, b, n = np.asarray(a), np.asarray(b), len(a)
    ks = [kappa(a[i], b[i], labels) for i in (rng.integers(0, n, n) for _ in range(BOOT))]
    return [float(np.nanpercentile(ks, 2.5)), float(np.nanpercentile(ks, 97.5))]


def auroc(s, y, w=None):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s)
    s, y, w = s[order], y[order], w[order]
    # weighted Mann-Whitney with ties counted half
    tot, neg_below = 0.0, 0.0
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        wp, wn = w[i:j][y[i:j]].sum(), w[i:j][~y[i:j]].sum()
        tot += wp * (neg_below + 0.5 * wn)
        neg_below += wn
        i = j
    return float(tot / (w[y].sum() * w[~y].sum()))


def binary(pred, y, w):
    pred, y, w = np.asarray(pred, bool), np.asarray(y, bool), np.asarray(w, float)
    tp, fn = w[pred & y].sum(), w[~pred & y].sum()
    tn, fp = w[~pred & ~y].sum(), w[pred & ~y].sum()
    f = lambda a, b: float(a / (a + b)) if a + b > 0 else float("nan")
    return {"sens": f(tp, fn), "spec": f(tn, fp), "ppv": f(tp, fp), "npv": f(tn, fn)}


def auprc(s, y, w):
    s, y, w = np.asarray(s, float), np.asarray(y, bool), np.asarray(w, float)
    o = np.argsort(-s)
    y, w = y[o], w[o]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * ~y)
    prec = tp / (tp + fp)
    return float((prec * (w * y)).sum() / (w * y).sum()) if y.any() else float("nan")


def strat_draws(cats, rng):
    idx = defaultdict(list)
    for i, c in enumerate(cats):
        idx[c].append(i)
    groups = [np.array(v) for v in idx.values()]
    return [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(BOOT)]


def ci(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


def load_predictions(model, view):
    p = PRED / f"predictions_{model}_{view}.csv"
    if not p.exists():
        return None
    out = {}
    for r in read_csv(p):
        probs = {k[2:]: float(v) for k, v in r.items() if k.startswith("p_") and v != ""}
        if not probs:
            continue
        out[r["name"]] = (probs["cancer"], max(probs, key=probs.get) == "cancer")
    return out


def stand_in_key(rng):
    rows = read_csv(PRED / "predictions_mouth_mod_v9_dinov2_base_x10_whole.csv")
    t2c = {"cancer": "OCA", "healthy": "Healthy", "OLP": "OPMD", "OLP/LR": "OPMD", "other": "Benign", "OT": "Benign",
           "CaS": "Benign"}
    by = defaultdict(list)
    for r in rows:
        by[t2c[r["target"]]].append(r["name"])
    picks = []
    for c, n in (("OCA", 50), ("Healthy", 34), ("Benign", 33), ("OPMD", 33)):
        for nm in rng.choice(by[c], n, replace=False):
            picks.append((nm, c))
    ids = [f"SR-{i:04d}" for i in range(1, 151)]
    rng.shuffle(picks)
    return [{"review_id": i, "image_name": n, "patient": n.rsplit("-", 1)[0], "category": c, "stratum": c}
            for i, (n, c) in zip(ids, picks)]


def fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand-in", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    A = {r["review_id"]: r for r in read_csv(DATA / "answers_specialist1_A.csv")}
    C = {r["review_id"]: r for r in read_csv(DATA / "answers_specialist2_C.csv")}
    D = {r["review_id"]: r for r in read_csv(DATA / "discussion_agreed_FINAL_2026-12-24.csv")}
    key = stand_in_key(rng) if args.stand_in else read_csv(DATA / "key_PRIVATE.csv")
    K = {r["review_id"]: r for r in key}
    ids = sorted(K)
    assert set(ids) == set(A) == set(C), "review IDs differ between key and answer files"
    differ = [i for i in ids if A[i]["category"].strip() != C[i]["category"].strip()]
    assert set(differ) == set(D), "discussion file does not cover exactly the photographs on which A and C differ"

    res = {"n": len(ids), "stand_in": args.stand_in}

    # ---- agreement between independent files (A vs C), "Cannot assess" left out
    a_cat = [A[i]["category"].strip() for i in ids]
    c_cat = [C[i]["category"].strip() for i in ids]
    both = [k for k in range(len(ids)) if a_cat[k] in CAT4 and c_cat[k] in CAT4]
    aa, cc = [a_cat[k] for k in both], [c_cat[k] for k in both]
    res["agreement"] = {
        "n": len(both),
        "four": {"agree": int(sum(x == y for x, y in zip(aa, cc))), "kappa": kappa(aa, cc, CAT4),
                 "ci": kappa_ci(aa, cc, CAT4, rng)},
        "cancer": {"agree": int(sum((x == "Oral cancer") == (y == "Oral cancer") for x, y in zip(aa, cc))),
                   "kappa": kappa([x == "Oral cancer" for x in aa], [y == "Oral cancer" for y in cc], [True, False]),
                   "ci": kappa_ci([x == "Oral cancer" for x in aa], [y == "Oral cancer" for y in cc], [True, False],
                                  rng)}}
    res["per_reviewer"] = {}
    for name, R in (("specialist 1", A), ("specialist 2", C)):
        conf = [float(R[i]["confidence_1to5"]) for i in ids if R[i]["confidence_1to5"].strip()]
        res["per_reviewer"][name] = {"cannot_assess": sum(R[i]["category"].strip() == "Cannot assess" for i in ids),
                                     "inadequate": sum(R[i]["image_adequate"].strip() == "No" for i in ids),
                                     "median_confidence": float(np.median(conf))}

    # ---- reference standard: same category independently, else the agreed category
    ref, how = {}, {}
    for i in ids:
        if i in D:
            ref[i], how[i] = D[i]["agreed_category"].strip(), "discussion"
        else:
            ref[i], how[i] = A[i]["category"].strip(), "independent"
    usable = [i for i in ids if ref[i] in CAT4]
    res["reference"] = {"independent": sum(how[i] == "independent" for i in ids),
                        "discussion": sum(how[i] == "discussion" for i in ids),
                        "counts": dict(Counter(ref[i] for i in ids)),
                        "excluded": {"No agreement": sum(ref[i] == "No agreement" for i in ids),
                                     "Cannot assess": sum(ref[i] == "Cannot assess" for i in ids)},
                        "usable": len(usable)}
    if not args.stand_in:
        DATA.joinpath("reference_PRIVATE.csv").write_text(
            "review_id,image_name,dataset_category,reference,source\n" +
            "".join(f"{i},{K[i]['image_name']},{K[i]['category']},\"{ref[i]}\",{how[i]}\n" for i in ids), encoding="utf-8")

    # ---- reference vs dataset category
    cross = defaultdict(Counter)
    for i in usable:
        cross[K[i]["category"]][ref[i]] += 1
    ds = [DS2SP[K[i]["category"]] for i in usable]
    rf = [ref[i] for i in usable]
    res["vs_dataset"] = {"agree": int(sum(x == y for x, y in zip(ds, rf))), "n": len(usable),
                         "kappa": kappa(ds, rf, CAT4), "ci": kappa_ci(ds, rf, CAT4, rng),
                         "cancer_agree": int(sum((x == "Oral cancer") == (y == "Oral cancer") for x, y in zip(ds, rf))),
                         "cross": {k: dict(v) for k, v in cross.items()}}

    # ---- model re-evaluation, cancer vs rest
    subsets = {"main": usable,
               "independent agreement only": [i for i in usable if how[i] == "independent"],
               "adequate for both": [i for i in usable if A[i]["image_adequate"].strip() == "Yes"
                                     and C[i]["image_adequate"].strip() == "Yes"]}
    for name, R in (("specialist 1 own labels", A), ("specialist 2 own labels", C)):
        subsets[name] = [i for i in ids if R[i]["category"].strip() in CAT4]
    sample_n = Counter(K[i]["category"] for i in ids)
    wt = {i: POP[K[i]["category"]] / sample_n[K[i]["category"]] for i in ids}

    def labels_for(subset_name, i):
        if subset_name == "specialist 1 own labels":
            return A[i]["category"].strip() == "Oral cancer"
        if subset_name == "specialist 2 own labels":
            return C[i]["category"].strip() == "Oral cancer"
        return ref[i] == "Oral cancer"

    models_out, scores = [], {}
    for view in ("whole", "crop"):
        for m, text in MODELS:
            P = load_predictions(m, view)
            if P is None:
                continue
            for sname, sub in subsets.items():
                sub = [i for i in sub if K[i]["image_name"] in P]
                if not sub:
                    continue
                s = np.array([P[K[i]["image_name"]][0] for i in sub])
                pr = np.array([P[K[i]["image_name"]][1] for i in sub])
                y = np.array([labels_for(sname, i) for i in sub])
                yd = np.array([K[i]["category"] == "OCA" for i in sub])
                w = np.array([wt[i] for i in sub])
                cats = [K[i]["category"] for i in sub]
                row = {"model": m, "what": text, "view": view, "subset": sname, "n": len(sub), "n_cancer": int(y.sum()),
                       "auroc_w": auroc(s, y, w), "auroc_u": auroc(s, y), "auprc_w": auprc(s, y, w),
                       **{k + "_w": v for k, v in binary(pr, y, w).items()},
                       "auroc_dataset_w": auroc(s, yd, w), "auroc_dataset_u": auroc(s, yd)}
                if sname == "main":
                    draws = strat_draws(cats, rng)
                    row["auroc_w_ci"] = ci([auroc(s[d], y[d], w[d]) for d in draws])
                    row["auroc_dataset_w_ci"] = ci([auroc(s[d], yd[d], w[d]) for d in draws])
                    scores[(m, view)] = (sub, s)
                models_out.append(row)
    res["models"] = models_out

    # ---- leak comparisons against the specialist reference (descriptive)
    pairs_out = []
    for view in ("whole", "crop"):
        for a, b, text in PAIRS:
            if (a, view) not in scores or (b, view) not in scores:
                continue
            sa_ids, sa = scores[(a, view)]
            sb_ids, sb = scores[(b, view)]
            common = [i for i in sa_ids if i in set(sb_ids)]
            ia, ib = {i: k for k, i in enumerate(sa_ids)}, {i: k for k, i in enumerate(sb_ids)}
            xa = np.array([sa[ia[i]] for i in common])
            xb = np.array([sb[ib[i]] for i in common])
            y = np.array([ref[i] == "Oral cancer" for i in common])
            w = np.array([wt[i] for i in common])
            draws = strat_draws([K[i]["category"] for i in common], rng)
            d0 = auroc(xa, y, w) - auroc(xb, y, w)
            d = [auroc(xa[k], y[k], w[k]) - auroc(xb[k], y[k], w[k]) for k in draws]
            pairs_out.append({"a": a, "b": b, "view": view, "what": text, "diff_w": d0, "ci": ci(d)})
    res["pairs"] = pairs_out

    # ---- write
    lines = ["# Specialist review: results", "",
             "STAND-IN TEST RUN: made-up key, numbers meaningless." if args.stand_in else
             "Generated by `scripts/specialist_analysis.py` after the joint discussion was recorded (PROTOCOL.md Section 7).",
             "", f"150 photographs, two oral medicine specialists labelling independently from the photograph alone.", "",
             "## Agreement between the independent files (A vs C)", "",
             f"\"Cannot assess\" left out: n = {res['agreement']['n']}.", "",
             "| | Agree | Cohen's kappa (95% CI) |", "|---|---|---|",
             f"| Four categories | {res['agreement']['four']['agree']}/{res['agreement']['n']} | "
             f"{fmt(res['agreement']['four']['kappa'], 2)} ({fmt(res['agreement']['four']['ci'][0], 2)}–{fmt(res['agreement']['four']['ci'][1], 2)}) |",
             f"| Cancer vs not cancer | {res['agreement']['cancer']['agree']}/{res['agreement']['n']} | "
             f"{fmt(res['agreement']['cancer']['kappa'], 2)} ({fmt(res['agreement']['cancer']['ci'][0], 2)}–{fmt(res['agreement']['cancer']['ci'][1], 2)}) |",
             "", "| | Cannot assess | Image inadequate | Median confidence |", "|---|---|---|---|"]
    for k, v in res["per_reviewer"].items():
        lines.append(f"| {k} | {v['cannot_assess']} | {v['inadequate']} | {v['median_confidence']:.0f} |")
    rr = res["reference"]
    lines += ["", "## Reference standard", "",
              f"Same category independently: {rr['independent']}; agreed in the joint discussion: {rr['discussion']}. "
              f"Excluded: {rr['excluded']['No agreement']} \"No agreement\", {rr['excluded']['Cannot assess']} \"Cannot assess\". "
              f"Usable: {rr['usable']}.", "",
              "| Reference category | Photographs |", "|---|---|"]
    lines += [f"| {c} | {rr['counts'].get(c, 0)} |" for c in CAT4 + ["No agreement", "Cannot assess"]]
    vd = res["vs_dataset"]
    lines += ["", "## Reference vs the dataset's category", "",
              f"Four categories: {vd['agree']}/{vd['n']} agree, kappa {fmt(vd['kappa'], 2)} ({fmt(vd['ci'][0], 2)}–{fmt(vd['ci'][1], 2)}). "
              f"Cancer vs not cancer: {vd['cancer_agree']}/{vd['n']} agree.", "",
              "| Dataset category | " + " | ".join(CAT4) + " |", "|---" * 5 + "|"]
    for dc in ("OCA", "Healthy", "Benign", "OPMD"):
        lines.append(f"| {dc} | " + " | ".join(str(vd["cross"].get(dc, {}).get(c, 0)) for c in CAT4) + " |")
    lines += ["", "## Models, cancer vs rest, against the specialist reference", "",
              "Weighted to the 2,986 evaluated photographs (Section 6); unweighted AUROC alongside. Decision rule: "
              "the model's top class is cancer.", "",
              "| Model | View | n (cancer) | AUROC weighted (95% CI) | unweighted | AUPRC | Sens | Spec | PPV | NPV | AUROC vs dataset labels, same photos |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in models_out:
        if r["subset"] != "main":
            continue
        c1 = r.get("auroc_w_ci", [float("nan")] * 2)
        c2 = r.get("auroc_dataset_w_ci", [float("nan")] * 2)
        lines.append(f"| {r['what']} | {r['view']} | {r['n']} ({r['n_cancer']}) | {fmt(r['auroc_w'])} ({fmt(c1[0])}–{fmt(c1[1])}) | "
                     f"{fmt(r['auroc_u'])} | {fmt(r['auprc_w'])} | {fmt(r['sens_w'], 2)} | {fmt(r['spec_w'], 2)} | "
                     f"{fmt(r['ppv_w'], 2)} | {fmt(r['npv_w'], 2)} | {fmt(r['auroc_dataset_w'])} ({fmt(c2[0])}–{fmt(c2[1])}) |")
    lines += ["", "## Leak comparisons against the specialist reference (descriptive)", "",
              "| Comparison | View | AUROC difference, weighted (95% CI) |", "|---|---|---|"]
    lines += [f"| {p['what']} | {p['view']} | {fmt(p['diff_w'])} ({fmt(p['ci'][0])}–{fmt(p['ci'][1])}) |" for p in pairs_out]
    lines += ["", "## Sensitivity analyses: weighted AUROC, whole photograph", "",
              "| Model | " + " | ".join(s for s in subsets if s != "main") + " |", "|---" * len(subsets) + "|"]
    for m, text in MODELS:
        cells = []
        for sname in subsets:
            if sname == "main":
                continue
            r = next((x for x in models_out if x["model"] == m and x["view"] == "whole" and x["subset"] == sname), None)
            cells.append(f"{fmt(r['auroc_w'])} (n={r['n']})" if r else "–")
        lines.append(f"| {text} | " + " | ".join(cells) + " |")
    text_out = "\n".join(lines) + "\n"
    if args.stand_in:
        print(text_out)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "specialist_results.md").write_text(text_out, encoding="utf-8")
    (OUT / "specialist_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(text_out)
    print(f"[specialist] wrote {OUT}/specialist_results.md and .json; per-photograph reference in {DATA}/reference_PRIVATE.csv")


if __name__ == "__main__":
    sys.exit(main())
