"""
cv_benchmark.py - Standard networks compared by repeated group cross-validation over all 501 MOD photographs
(pre-submission review C2, C3).

The 74-photograph test set cannot separate models that differ by less than about 10 points. This benchmark uses every
photograph as test data once per repeat: the 501 photographs of split v1 (its photo groups, so copies stay together)
are dealt into 5 folds, stratified by class, and the whole thing is repeated with 3 different fold assignments.
For each fold k: test = fold k, validation (early stopping) = fold k+1, training = the other 3 folds.

  networks   mobilenet_v3_large, efficientnet_b0, resnet50, vit_b_16, dinov2_small, dinov2_base (--archs to change)
  recipe     the one recipe of the paper (train_classifier.py: AdamW lr 3e-4, body 0.1x, up to 30 epochs, early stop
             on validation macro F1); 6 classes (MC + OC merged), as the honest benchmark; no ensemble, no TTA
  runs       6 networks x 3 repeats x 5 folds = 90 short runs (~351 training photographs each); about one night
             on an RTX 3080. Finished runs are skipped, so the script can be stopped and restarted.

Statistics (results/paper/cv_benchmark/cv_benchmark.md and .json):
  - per network: macro F1 and accuracy, mean and SD over the 15 folds; and per repeat on the pooled out-of-fold
    predictions of all 501 photographs (mean and range over repeats);
  - pairwise differences in fold macro F1 with the corrected repeated k-fold t-test (Nadeau and Bengio 2003; Bouckaert
    and Frank 2004): t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)), J = 15, df = J - 1; Holm correction.

Model weights are deleted after each run (only predictions and metrics are kept) unless --keep-models.

Usage (repo root):
    python scripts/cv_benchmark.py
    python scripts/cv_benchmark.py --archs resnet50,dinov2_base --repeats 2
    python scripts/cv_benchmark.py --stats-only        # recompute the tables from finished runs
"""

import argparse
import csv
import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ARCHS = ["mobilenet_v3_large", "efficientnet_b0", "resnet50", "vit_b_16", "dinov2_small", "dinov2_base"]
IMG = {"inception_resnet_v2": 299}
CHECKPOINTED = {"dinov2_base", "vit_b_16"}
MERGE = {"MC": "cancer", "OC": "cancer"}
K = 5


# ------------------------------------------------------------------ folds

# GPU memory per run (GB, PyTorch peak at batch 32 with mixed precision; ViT-B and DINOv2-base use gradient
# checkpointing). Starting guesses; replaced by the peaks the finished runs record. The CUDA context comes on top.
NEED_GB = {"mobilenet_v3_large": 1.0, "efficientnet_b0": 1.6, "resnet50": 2.6, "vit_b_16": 1.8,
           "dinov2_small": 1.2, "dinov2_base": 1.8}
CUDA_CONTEXT_GB, MARGIN_GB, WAIT_S, MAX_TRIES = 0.5, 0.3, 300, 3


def gpu_free_gb():
    """(free, total) GB of the GPU from nvidia-smi, or (None, None) if it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        total, used = (float(x) for x in out[0].split(","))
        return (total - used) / 1024, total / 1024
    except Exception:
        return None, None


def learn_need(runs_dir, need):
    """Sets each network's need to 1.1 x the largest peak its finished runs recorded."""
    peaks = defaultdict(float)
    if os.path.isdir(runs_dir):
        for d in os.listdir(runs_dir):
            try:
                with open(os.path.join(runs_dir, d, "metrics.json")) as f:
                    pk = json.load(f).get("gpu_peak_gb")
            except (OSError, ValueError):
                continue
            a = d.rsplit("_r", 1)[0]
            if pk and a in need:
                peaks[a] = max(peaks[a], pk)
    for a, pk in peaks.items():
        need[a] = round(pk * 1.1, 2)


def make_folds(rows, repeat, k=K):
    """Group-level, class-stratified fold of every photograph for one repeat. Deterministic in `repeat`."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    by_cls = defaultdict(list)
    for g, rs in groups.items():
        cls = max(set(MERGE.get(x["class"], x["class"]) for x in rs),
                  key=lambda c: sum(MERGE.get(x["class"], x["class"]) == c for x in rs))
        by_cls[cls].append(g)
    rng = random.Random(1000 + repeat)
    fold_of, offset = {}, 0
    for cls in sorted(by_cls):
        gs = sorted(by_cls[cls])
        rng.shuffle(gs)
        for i, g in enumerate(gs):
            fold_of[g] = (i + offset) % k
        offset += len(gs)          # rotate the start so small classes do not always fill fold 0
    return fold_of


def write_fold_csv(rows, fold_of, k_test, path, k=K):
    k_val = (k_test + 1) % k
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "group", "split"])
        w.writeheader()
        for r in rows:
            fk = fold_of[r["group"]]
            sp = "test" if fk == k_test else "val" if fk == k_val else "train"
            w.writerow({"path": r["path"], "class": r["class"], "group": r["group"], "split": sp})


# ------------------------------------------------------------------ statistics

def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
        de = d * c
        h *= de
        if abs(de - 1) < 1e-12:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_quantile(p, df):
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 1 - t_two_sided_p(mid, df) / 2 < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def corrected_t(d, ratio):
    d = np.asarray(d, float)
    J = len(d)
    v = d.var(ddof=1)
    if v == 0:
        return float(d.mean()), 0.0 if d.mean() != 0 else 1.0, (float(d.mean()), float(d.mean()))
    se = math.sqrt((1 / J + ratio) * v)
    t = d.mean() / se
    q = t_quantile(0.975, J - 1)
    return float(d.mean()), t_two_sided_p(abs(t), J - 1), (float(d.mean() - q * se), float(d.mean() + q * se))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def macro_f1(y, p, classes):
    f = []
    for c in classes:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def read_preds(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [(r["path"].replace("\\", "/"), r["true"], r["pred"]) for r in rows]


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def stats(runs_dir, archs, repeats, ratio, out):
    classes = None
    res, fold_f1 = {}, {}
    for a in archs:
        f1s, accs, pooled = [], [], []
        for rep in range(repeats):
            ys, ps = [], []
            for k in range(K):
                p = os.path.join(runs_dir, f"{a}_r{rep}_f{k}", "test_predictions.csv")
                if not os.path.exists(p):
                    f1s.append(None)
                    accs.append(None)
                    continue
                pr = read_preds(p)
                y, q = [t for _, t, _ in pr], [x for _, _, x in pr]
                classes = classes or sorted(set(y))
                f1s.append(macro_f1(y, q, classes))
                accs.append(float(np.mean([a_ == b_ for a_, b_ in zip(y, q)])))
                ys += y
                ps += q
            if len(ys) and all(os.path.exists(os.path.join(runs_dir, f"{a}_r{rep}_f{k}", "test_predictions.csv"))
                               for k in range(K)):
                pooled.append({"accuracy": float(np.mean([a_ == b_ for a_, b_ in zip(ys, ps)])),
                               "macro_f1": macro_f1(ys, ps, classes), "n": len(ys)})
        ok = [x for x in f1s if x is not None]
        if not ok:
            continue
        fold_f1[a] = f1s
        res[a] = {"folds_done": len(ok), "folds_planned": repeats * K,
                  "fold_macro_f1_mean": float(np.mean(ok)), "fold_macro_f1_sd": float(np.std(ok, ddof=1)) if len(ok) > 1 else 0.0,
                  "fold_accuracy_mean": float(np.mean([x for x in accs if x is not None])),
                  "pooled": pooled}
    pairs = []
    names = [a for a in archs if a in res]
    for a, b in combinations(names, 2):
        d = [x - y for x, y in zip(fold_f1[a], fold_f1[b]) if x is not None and y is not None]
        if len(d) < 3:
            continue
        m, p, ci = corrected_t(d, ratio)
        pairs.append({"a": a, "b": b, "diff_macro_f1": m, "ci95": ci, "p": p, "n_folds": len(d)})
    for pr, ph in zip(pairs, holm([x["p"] for x in pairs])):
        pr["p_holm"] = ph

    L = ["# Repeated group cross-validation over the 501 MOD photographs", "",
         f"{K}-fold, class-stratified by photo group, {repeats} repeats; 6 classes (MC + OC merged). Test = one fold, "
         "validation = the next, training = the other three. Same recipe as the paper.", "",
         "| Network | Folds | Macro F1, fold mean (SD) | Accuracy, fold mean | Pooled out-of-fold macro F1 per repeat | "
         "Pooled accuracy per repeat |", "|---|---|---|---|---|---|"]
    for a in sorted(names, key=lambda x: -res[x]["fold_macro_f1_mean"]):
        r = res[a]
        pf = ", ".join(f"{x['macro_f1']:.3f}" for x in r["pooled"]) or "-"
        pa = ", ".join(f"{100 * x['accuracy']:.1f}%" for x in r["pooled"]) or "-"
        L.append(f"| {a} | {r['folds_done']}/{r['folds_planned']} | {r['fold_macro_f1_mean']:.3f} "
                 f"({r['fold_macro_f1_sd']:.3f}) | {100 * r['fold_accuracy_mean']:.1f}% | {pf} | {pa} |")
    L += ["", f"## Pairwise differences in fold macro F1 (corrected repeated k-fold t-test, test/train ratio "
          f"{ratio:.2f}; Holm over {len(pairs)} pairs)", "",
          "| A | B | A - B (95% CI) | p | p (Holm) |", "|---|---|---|---|---|"]
    for pr in sorted(pairs, key=lambda x: x["p"]):
        L.append(f"| {pr['a']} | {pr['b']} | {pr['diff_macro_f1']:+.3f} ({pr['ci95'][0]:+.3f} to {pr['ci95'][1]:+.3f}) | "
                 f"{fp(pr['p'])} | {fp(pr['p_holm'])} |")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "cv_benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out, "cv_benchmark.json"), "w") as f:
        json.dump({"networks": res, "pairs": pairs, "k": K, "repeats": repeats, "test_train_ratio": ratio}, f, indent=1)
    print("\n".join(L))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--archs", default=",".join(ARCHS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--models", default=os.path.join("models", "cv_benchmark"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "cv_benchmark"))
    ap.add_argument("--work", default=os.path.join("data", "mouth", "cv_benchmark"))
    # Not read from GPU_MEM_FRACTION on purpose: that variable is often left set in the shell, and a fixed cap turns
    # off the per-run scheduling by free memory. Pass it explicitly to force a fixed cap.
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.0)
    ap.add_argument("--train-args", default="", help="extra arguments for train_classifier.py")
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    runs_dir = os.path.join(args.out, "runs")
    with open(args.split, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    ratio = (n / K) / (n * (K - 2) / K)          # test photographs / training photographs per fold

    if not args.stats_only:
        os.makedirs(args.work, exist_ok=True)
        pending = []
        for rep in range(args.repeats):
            fold_of = make_folds(rows, rep)
            for k in range(K):
                csv_path = os.path.join(args.work, f"r{rep}_f{k}.csv")
                write_fold_csv(rows, fold_of, k, csv_path)
                for a in archs:
                    name = f"{a}_r{rep}_f{k}"
                    if not os.path.exists(os.path.join(runs_dir, name, "test_predictions.csv")):
                        pending.append((a, rep, k, name, csv_path))
        total, t_start, n_done, failed = len(pending), time.time(), 0, []
        need = dict(NEED_GB)
        learn_need(runs_dir, need)
        tries = defaultdict(int)
        print(f"[cv_benchmark] {total} runs to do" + ("" if args.gpu_mem_fraction else
              "; each starts when enough GPU memory is free and takes what is free then"), flush=True)
        while pending:
            cap = args.gpu_mem_fraction or None
            pick = 0
            if not args.gpu_mem_fraction:
                free, tot = gpu_free_gb()
                if free is not None:
                    usable = free - CUDA_CONTEXT_GB - MARGIN_GB
                    fits = [i for i, r in enumerate(pending) if need[r[0]] <= usable]
                    if not fits:
                        smallest = min(need[r[0]] for r in pending)
                        print(f"  {time.strftime('%H:%M')} GPU: {free:.1f} of {tot:.1f} GB free; the smallest remaining "
                              f"run needs about {smallest + CUDA_CONTEXT_GB + MARGIN_GB:.1f} GB. Checking again in "
                              f"{WAIT_S // 60} min (Ctrl+C to stop; finished runs are kept).", flush=True)
                        time.sleep(WAIT_S)
                        continue
                    pick = max(fits, key=lambda i: need[pending[i][0]])   # big runs take big windows
                    cap = round(min(0.95, usable / tot), 3)
            a, rep, k, name, csv_path = pending.pop(pick)
            keep, out = os.path.join(runs_dir, name), os.path.join(args.models, name)
            print(f"\n[cv_benchmark] {n_done + 1}/{total} {name}  (elapsed {(time.time() - t_start) / 3600:.1f} h"
                  + (f", GPU cap {cap:.2f}" if cap else "") + ")", flush=True)
            cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"),
                   "--data", args.data, "--split", csv_path, "--out", out, "--arch", a,
                   "--img", str(IMG.get(a, 224)), "--epochs", str(args.epochs), "--seed", str(42 + rep),
                   "--lr", "3e-4", "--backbone-lr-mult", "0.1", "--merge", "MC,OC=cancer",
                   "--note", f"cv benchmark: {a}, repeat {rep}, fold {k}"]
            if a in CHECKPOINTED:
                cmd.append("--grad-checkpoint")
            if cap:
                cmd += ["--gpu-mem-fraction", str(cap)]
            cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
            if subprocess.run(cmd).returncode != 0 or not os.path.exists(os.path.join(out, "test_predictions.csv")):
                tries[name] += 1
                if cap and not args.gpu_mem_fraction:     # most likely out of memory: ask for more next time
                    need[a] = max(need[a], cap * gpu_free_gb()[1] * 1.15 if gpu_free_gb()[1] else need[a] * 1.3)
                if tries[name] < MAX_TRIES:
                    pending.append((a, rep, k, name, csv_path))
                    print(f"[cv_benchmark] FAILED {name} (try {tries[name]} of {MAX_TRIES}); will retry when about "
                          f"{need[a] + CUDA_CONTEXT_GB + MARGIN_GB:.1f} GB is free", flush=True)
                else:
                    failed.append(name)
                    print(f"[cv_benchmark] FAILED {name} {MAX_TRIES} times; skipped (rerun the script later)", flush=True)
                shutil.rmtree(out, ignore_errors=True)
                continue
            n_done += 1
            os.makedirs(keep, exist_ok=True)
            for fn in ("test_predictions.csv", "metrics.json", "test_report.txt"):
                if os.path.exists(os.path.join(out, fn)):
                    shutil.copy2(os.path.join(out, fn), os.path.join(keep, fn))
            if not args.keep_models:
                shutil.rmtree(out, ignore_errors=True)
            learn_need(runs_dir, need)
        if failed:
            print(f"\n[cv_benchmark] {len(failed)} runs failed: {', '.join(failed)}")
    stats(runs_dir, archs, args.repeats, ratio, args.out)
    print(f"\nSaved {args.out}/cv_benchmark.md and cv_benchmark.json")


if __name__ == "__main__":
    main()
