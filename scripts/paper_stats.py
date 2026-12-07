"""
paper_stats.py - Statistics for the paper, from the per-image predictions of every disease model
(test_predictions.csv, written by train_classifier.py, or by src/mouth/predict_test.py for older models).

  1. Per model: accuracy and macro F1 with 95% bootstrap intervals, recall per class with 95% Wilson
     intervals, calibration (expected calibration error, ECE; Brier score).
  2. Model vs model, on the SAME test images: McNemar's exact test (do the two models get different
     images right more often than chance?), and a paired bootstrap interval of the macro-F1 difference.
     p-values are Holm-corrected within each group of comparisons. With 74 test images only large
     differences can be significant: the table says so instead of over-claiming.
  3. Abstention ("not sure, see a doctor"): accuracy on the images the model answers when it may skip its
     least confident ones (coverage 100% ... 50%). If the model has out-of-fold predictions
     (oof_predictions.csv), a confidence threshold is chosen on those 427 train+val images for a target
     accuracy and then applied to test, so the test numbers stay honest.

Outputs (results/paper/stats/): stats.md, stats.json, coverage.png

Usage (repo root):
    python scripts\\paper_stats.py
    python scripts\\paper_stats.py --variant live     # compare models with their cancer boost, as the demo runs
"""

import argparse
import csv
import glob
import json
import math
import os
from itertools import combinations

import numpy as np

BOOT = 2000


# ------------------------------------------------------------------ loading

def norm_path(p):
    return os.path.normcase(p.replace("\\", "/"))


def load_preds(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    classes = [k[2:] for k in rows[0] if k.startswith("p_")]
    c2i = {c: i for i, c in enumerate(classes)}
    return {"paths": [norm_path(r["path"]) for r in rows], "classes": classes,
            "y": np.array([c2i[r["true"]] for r in rows]),
            "pred": np.array([c2i[r["pred"]] for r in rows]),
            "pred_boost": (np.array([c2i[r["pred_boost"]] for r in rows]) if rows[0].get("pred_boost") else None),
            "p": np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])}


def load_groups(model_dir, metrics, paths):
    """Photo group of every test image, so the bootstrap resamples PHOTOS, not images: in augmented MOD one photo
    appears as up to 10 copies, and copies are not independent. Source, first found: test_groups.csv (written by
    leak_experiment.py: near-duplicate group of the original photo), else the `group` column of the model's split
    csv. Returns an int array (one id per test image) or None (every image is its own photo)."""
    mp = {}
    tg = os.path.join(model_dir, "test_groups.csv")
    src = tg if os.path.exists(tg) else metrics.get("split")
    if src and os.path.exists(src):
        with open(src, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("group"):
                    mp[norm_path(r["path"])] = r["group"]
    if not mp:
        return None
    ids, out = {}, []
    for i, p in enumerate(paths):
        out.append(ids.setdefault(mp.get(p, f"__img{i}"), len(ids)))
    out = np.array(out)
    return None if len(ids) == len(paths) else out


def discover(models_dir):
    out = []
    pats = [os.path.join(models_dir, "*", "test_predictions.csv"),
            os.path.join(models_dir, "paper_leak", "*", "test_predictions.csv")]
    for pat in pats:
        for tp in sorted(glob.glob(pat)):
            d = os.path.dirname(tp)
            m = {}
            if os.path.exists(os.path.join(d, "metrics.json")):
                with open(os.path.join(d, "metrics.json")) as f:
                    m = json.load(f)
            if m.get("kind", "disease_classifier") != "disease_classifier":
                continue
            t = load_preds(tp)
            if t is None:
                continue
            oof = os.path.join(d, "oof_predictions.csv")
            t["groups"] = load_groups(d, m, t["paths"])
            out.append({"name": os.path.basename(d), "dir": d, "leak": "paper_leak" in d.replace("\\", "/").split("/"),
                        "metrics": m, "test": t, "oof": load_preds(oof) if os.path.exists(oof) else None})
    return out


# ------------------------------------------------------------------ statistics

def confusion(y, pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def macro_f1(y, pred, n):
    cm = confusion(y, pred, n)
    tp = np.diag(cm).astype(float)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    return float((2 * prec * rec / np.maximum(prec + rec, 1e-9)).mean())


def acc(y, pred):
    return float(np.mean(y == pred)) if len(y) else float("nan")


def boot_idx(n, seed=0, groups=None):
    """BOOT resamples of the test images. With `groups`, whole photo groups are drawn with replacement (cluster
    bootstrap), so copies of one photo are counted as one unit of evidence."""
    rng = np.random.default_rng(seed)
    if groups is None:
        return list(rng.integers(0, n, (BOOT, n)))
    members = [np.flatnonzero(groups == g) for g in range(groups.max() + 1)]
    return [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(BOOT)]


def q95(a):
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def ece(p, y, bins=10):
    conf, hit = p.max(1), (p.argmax(1) == y)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def brier(p, y):
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1
    return float(((p - oh) ** 2).sum(1).mean())


def mcnemar_exact(a_ok, b_ok):
    """Two-sided exact McNemar test on paired correctness."""
    b = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def coverage_curve(p, y, n_cls, levels=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    order = np.argsort(-p.max(1), kind="stable")
    out = []
    for c in levels:
        k = max(1, int(round(c * len(y))))
        idx = order[:k]
        out.append({"coverage": c, "answered": k, "accuracy": round(acc(y[idx], p[idx].argmax(1)), 4),
                    "macro_f1": round(macro_f1(y[idx], p[idx].argmax(1), n_cls), 4),
                    "min_confidence": round(float(p[idx].max(1).min()), 4)})
    return out


def threshold_for(p, y, target):
    """Lowest confidence threshold (= most images answered) whose answered accuracy reaches target."""
    conf = p.max(1)
    best = None
    for t in sorted(set(np.round(conf, 4))):
        m = conf >= t
        if m.sum() >= 10 and acc(y[m], p[m].argmax(1)) >= target:
            best = float(t)
            break
    return best


# ------------------------------------------------------------------ report

def pct(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def ci(c):
    d = 1 if c[1] > 0.995 else 0          # 99.6-100.0 instead of "100-100"
    return f" ({100 * c[0]:.{d}f}-{100 * c[1]:.{d}f})"


def main():
    ap = argparse.ArgumentParser(description="Paper statistics from per-image predictions")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default=os.path.join("results", "paper", "stats"))
    ap.add_argument("--variant", choices=["raw", "live"], default="raw",
                    help="raw = model output; live = with the cancer boost where the model has one (as the demo runs)")
    ap.add_argument("--targets", default="0.90,0.95", help="Accuracy targets for the abstention threshold")
    args = ap.parse_args()

    models = discover(args.models)
    if not models:
        raise SystemExit(f"no test_predictions.csv under {args.models}. Run src/mouth/predict_test.py for each model first.")
    os.makedirs(args.out, exist_ok=True)
    live = ""
    if os.path.exists(os.path.join(args.models, "live_disease.txt")):
        with open(os.path.join(args.models, "live_disease.txt")) as f:   # e.g. models\mouth_mod_v9...\best.pt
            live = f.read().strip().replace("\\", "/").rstrip("/").split("/")[-2]
    targets = [float(t) for t in args.targets.split(",") if t.strip()]

    # ---- 1. per model
    results = {}
    for m in models:
        t, n_cls = m["test"], len(m["test"]["classes"])
        pred = t["pred_boost"] if args.variant == "live" and t["pred_boost"] is not None else t["pred"]
        m["used_pred"] = pred
        idx = boot_idx(len(t["y"]), groups=t["groups"])
        n_photos = len(t["y"]) if t["groups"] is None else int(t["groups"].max() + 1)
        accs = [acc(t["y"][i], pred[i]) for i in idx]
        f1s = [macro_f1(t["y"][i], pred[i], n_cls) for i in idx]
        cm = confusion(t["y"], pred, n_cls)
        rec = {c: {"recall": round(float(cm[i, i] / max(cm[i].sum(), 1)), 4), "n": int(cm[i].sum()),
                   "ci95": wilson(int(cm[i, i]), int(cm[i].sum()))} for i, c in enumerate(t["classes"])}
        r = {"n_test": len(t["y"]), "n_photo_groups": n_photos, "classes": t["classes"], "leak_experiment": m["leak"],
             "accuracy": round(acc(t["y"], pred), 4), "accuracy_ci95": q95(accs),
             "macro_f1": round(macro_f1(t["y"], pred, n_cls), 4), "macro_f1_ci95": q95(f1s),
             "ece": round(ece(t["p"], t["y"]), 4), "brier": round(brier(t["p"], t["y"]), 4),
             "recall": rec, "coverage": coverage_curve(t["p"], t["y"], n_cls),
             "boost_used": args.variant == "live" and t["pred_boost"] is not None}
        thr = []
        for tg in targets:
            src = m["oof"] if m["oof"] is not None else None
            tau = threshold_for(src["p"], src["y"], tg) if src is not None else None
            if tau is None:
                thr.append({"target": tg, "threshold": None})
                continue
            ans = t["p"].max(1) >= tau
            thr.append({"target": tg, "threshold": round(tau, 4), "chosen_on": f"out-of-fold ({len(src['y'])} images)",
                        "test_coverage": round(float(ans.mean()), 4),
                        "test_accuracy_answered": round(acc(t["y"][ans], t["p"][ans].argmax(1)), 4) if ans.any() else None,
                        "test_accuracy_skipped": round(acc(t["y"][~ans], t["p"][~ans].argmax(1)), 4) if (~ans).any() else None})
        r["abstention"] = thr
        results[m["name"]] = r

    # ---- 2. pairwise on identical test sets
    groups = {}
    for m in models:
        groups.setdefault((tuple(sorted(m["test"]["paths"])), tuple(m["test"]["classes"])), []).append(m)
    pairs = []
    for gi, (gkey, ms) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        if len(ms) < 2:
            continue
        rows = []
        for a, b in combinations(ms, 2):
            pos_b = {p: i for i, p in enumerate(b["test"]["paths"])}
            ib = np.array([pos_b[p] for p in a["test"]["paths"]])   # align b to a's image order
            y = a["test"]["y"]
            pa, pb = a["used_pred"], b["used_pred"][ib]
            bb, cc, pv = mcnemar_exact(pa == y, pb == y)
            n_cls = len(a["test"]["classes"])
            idx = boot_idx(len(y), seed=1, groups=a["test"]["groups"])
            d = [macro_f1(y[i], pa[i], n_cls) - macro_f1(y[i], pb[i], n_cls) for i in idx]
            rows.append({"group": gi + 1, "a": a["name"], "b": b["name"], "n": len(y),
                         "a_right_b_wrong": bb, "a_wrong_b_right": cc, "p_mcnemar": round(pv, 4),
                         "acc_diff": round(acc(y, pa) - acc(y, pb), 4),
                         "f1_diff": round(macro_f1(y, pa, n_cls) - macro_f1(y, pb, n_cls), 4), "f1_diff_ci95": q95(d)})
        for r, ph in zip(rows, holm([r["p_mcnemar"] for r in rows])):
            r["p_holm"] = round(ph, 4)
        pairs += rows

    # ---- report
    L = ["# Paper statistics (auto-generated by scripts/paper_stats.py)", "",
         f"Predictions compared: **{'with cancer boost (as the live demo runs)' if args.variant == 'live' else 'raw model output (no cancer boost)'}**. "
         f"95% intervals: bootstrap ({BOOT} resamples) for accuracy / macro F1, Wilson for recall. The bootstrap draws "
         "whole photo groups (an original photo with its augmented / near-identical copies), so copies of one photo count "
         "once; 'Photos' = number of such groups among the test images.",
         "ECE = expected calibration error (0 = confidence matches accuracy); Brier = mean squared error of the probabilities.",
         "", "## 1. Each model", "",
         "| Model | Test images | Photos | Classes | Accuracy (95% CI) | Macro F1 (95% CI) | ECE | Brier |",
         "|---|---|---|---|---|---|---|---|"]
    for m in models:
        r = results[m["name"]]
        tag = " **(live)**" if m["name"] == live else (" (leak exp.)" if m["leak"] else "")
        L.append(f"| {m['name']}{tag} | {r['n_test']} | {r['n_photo_groups']} | {len(r['classes'])} | {pct(r['accuracy'])}{ci(r['accuracy_ci95'])} | "
                 f"{r['macro_f1']:.3f} ({r['macro_f1_ci95'][0]:.2f}-{r['macro_f1_ci95'][1]:.2f}) | "
                 f"{r['ece']:.3f} | {r['brier']:.3f} |")
    focus = live if live in results else next((m["name"] for m in models if not m["leak"]), models[0]["name"])
    fr = results[focus]
    L += ["", f"Recall per class, {focus} (95% Wilson interval):", "",
          "| Class | Test images | Recall (95% CI) |", "|---|---|---|"]
    L += [f"| {c} | {v['n']} | {pct(v['recall'])}{ci(v['ci95'])} |" for c, v in fr["recall"].items()]

    L += ["", "## 2. Model vs model (same test images)", "",
          "b = images only the first model gets right, c = only the second. McNemar exact test on b vs c; "
          "Holm-corrected within each group. ΔF1 = first minus second, with a paired bootstrap 95% interval "
          "(an interval that contains 0 means no reliable difference).", ""]
    if pairs:
        L += ["| Group | First | Second | Images | b | c | p (McNemar) | p (Holm) | ΔAccuracy | ΔF1 (95% CI) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in pairs:
            L.append(f"| {r['group']} | {r['a']} | {r['b']} | {r['n']} | {r['a_right_b_wrong']} | {r['a_wrong_b_right']} | "
                     f"{r['p_mcnemar']:.3f} | {r['p_holm']:.3f} | {100 * r['acc_diff']:+.1f} | "
                     f"{r['f1_diff']:+.3f} ({r['f1_diff_ci95'][0]:+.3f} to {r['f1_diff_ci95'][1]:+.3f}) |")
        sig = [r for r in pairs if r["p_holm"] < 0.05]
        L += ["", f"Significant after correction (p < 0.05): {len(sig)} of {len(pairs)} comparisons"
              + (": " + "; ".join(f"{r['a']} vs {r['b']}" for r in sig) if sig else ".")]
    else:
        L.append("No two models share the same test images yet.")

    L += ["", "## 3. Abstention: answer only when confident", "",
          f"Accuracy on the test images the model answers when it skips its least confident ones ({focus}):", "",
          "| Coverage | Answered | Accuracy | Macro F1 | Lowest confidence answered |", "|---|---|---|---|---|"]
    L += [f"| {100 * c['coverage']:.0f}% | {c['answered']} | {pct(c['accuracy'])} | {c['macro_f1']:.3f} | {c['min_confidence']:.2f} |"
          for c in fr["coverage"]]
    L += ["", "Threshold chosen WITHOUT test images (on out-of-fold predictions), then applied to test:", "",
          "| Model | Target accuracy | Threshold | Test coverage | Test accuracy (answered) | Test accuracy (skipped) |",
          "|---|---|---|---|---|---|"]
    for m in models:
        for a in results[m["name"]]["abstention"]:
            if a.get("threshold") is not None:
                L.append(f"| {m['name']} | {pct(a['target'])} | {a['threshold']:.2f} | {pct(a['test_coverage'])} | "
                         f"{pct(a['test_accuracy_answered'])} | {pct(a['test_accuracy_skipped'])} |")
    report = "\n".join(L) + "\n"
    with open(os.path.join(args.out, "stats.md"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump({"variant": args.variant, "live": live, "models": results, "pairs": pairs}, f, indent=2)

    try:   # coverage curves of the models that share the live model's test images
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        same = [m for ms in groups.values() if any(x["name"] == focus for x in ms) for m in ms]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for m in same[-8:]:
            t = m["test"]
            order = np.argsort(-t["p"].max(1), kind="stable")
            ok = (t["p"].argmax(1) == t["y"])[order]
            ks = np.arange(1, len(ok) + 1)
            ax.plot(ks / len(ok), np.cumsum(ok) / ks, label=m["name"], lw=2.2 if m["name"] == focus else 1.2)
        ax.set_xlabel("coverage (fraction of test images answered)")
        ax.set_ylabel("accuracy on answered images")
        ax.set_xlim(1.0, 0.2)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "coverage.png"), dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    print(report)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
