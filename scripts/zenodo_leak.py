"""
zenodo_leak.py - Does patient leakage inflate accuracy on a second, independent oral dataset?

The MOD leak (augmented copies of one photo on both sides of the split) is shown on one dataset only. This replicates
the question on the Sri Lankan oral cavity photos (Piyarathne et al., Oral Oncology 156:106946, 2024; Zenodo
10.5281/zenodo.10664056; CC BY-NC-ND 4.0, access on request: images stay private, never uploaded or redistributed),
where every photo carries a patient ID (image name "<patient>-<n>"; up to 18 photos per patient). Here the leak is
the realistic kind: different photos of the SAME patient (same mouth, same lesion, same phone, same day) in train and
test, not synthetic copies.

Task: the dataset's own 4 categories (Healthy / Benign / OPMD / OCA), image-level classification.
Two splits of the same 3,000 photos, 70 / 15 / 15, stratified by category, made with the run's seed:
  image    every photo assigned at random (what most papers do; a patient's photos land on both sides)
  patient  all photos of one patient in one split (stratified by the patient's most common category)
One recipe for every run, the same as the MOD sweep: DINOv2-base, AdamW, lr 3e-4 / 3e-5, up to 30 epochs, early
stop on val macro F1, 224 px, no TTA. Seeds 42, 43, 44 (seed = split + training seed), so each image-split run has a
patient-split partner with the same seed (paired gap).

Reported: accuracy and macro F1 with 95% intervals from a bootstrap over PATIENTS (both splits, so the intervals are
comparable), accuracy on test photos whose patient also has photos in training vs the rest, and how many test photos
have a near-identical photo (flip/rotation-invariant dHash <= 6) in training.

Writes results/paper/zenodo_leak/: zenodo_leak_table.md, zenodo_leak.json, runs/<name>/ (metrics, predictions with
image names only). Models in models/zenodo_leak/. Finished runs are skipped, so the script can be stopped and
restarted.

Usage (repo root):
    python scripts/zenodo_leak.py
    python scripts/zenodo_leak.py --seeds 42 --epochs 2        # quick check
"""

import argparse
import csv
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import external_eval as ee  # noqa: E402
import leak_experiment as le  # noqa: E402
import make_group_split as mgs  # noqa: E402

PROTO_TEXT = {"image": "Random split by photo (patients on both sides)",
              "patient": "Split by patient (each patient on one side)"}
CAT_FIX = {"healthy": "Healthy", "benign": "Benign", "opmd": "OPMD", "oca": "OCA"}


def done(out):
    return os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "test_predictions.csv"))


def load_rows(root):
    items, missing, n_csv = ee.load_dataset(root)
    rows = []
    for it in items:
        c = CAT_FIX.get(ee.norm(it["category"]))
        if c is None:
            continue
        rows.append({"path": le.rel_or_abs(it["path"], root), "class": c, "patient": it["patient"],
                     "name": it["name"], "abs": it["path"]})
    return rows, missing, n_csv


def split_by_image(rows, seed, ratios=(0.70, 0.15, 0.15)):
    out = [dict(r) for r in rows]
    le.stratified_random(out, seed, ratios)
    return out


def split_by_patient(rows, seed, ratios=(0.70, 0.15, 0.15)):
    by_pat = defaultdict(list)
    for r in rows:
        by_pat[r["patient"]].append(r)
    by_cls = defaultdict(list)
    for p, rs in sorted(by_pat.items()):
        by_cls[Counter(r["class"] for r in rs).most_common(1)[0][0]].append(p)
    rng = random.Random(seed)
    where = {}
    for c in sorted(by_cls):
        ps = by_cls[c]
        rng.shuffle(ps)
        n_tr, n_va = round(ratios[0] * len(ps)), round(ratios[1] * len(ps))
        for i, p in enumerate(ps):
            where[p] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    return [dict(r, split=where[r["patient"]]) for r in rows]


def write_split(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "group", "split", "source"])
        w.writeheader()
        for r in rows:   # group = patient: the bootstrap in le.photo_group_ci resamples patients
            w.writerow({"path": r["path"], "class": r["class"], "group": r["patient"], "split": r["split"],
                        "source": r["path"]})


def image_hashes(rows, cache):
    """Flip/rotation-invariant dHash per photo (cached by image name)."""
    from PIL import Image, ImageOps
    have = {}
    if os.path.exists(cache):
        with open(cache) as f:
            have = {k: [int(x) for x in v] for k, v in json.load(f).items()}
    todo = [r for r in rows if r["name"] not in have]
    for k, r in enumerate(todo, 1):
        with Image.open(r["abs"]) as im:
            have[r["name"]] = [int(h) for h in mgs.dihedral_dhashes(ImageOps.exif_transpose(im).convert("RGB"), 0.8)]
        if k % 500 == 0:
            print(f"  hashed {k}/{len(todo)}", flush=True)
    if todo:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w") as f:
            json.dump({k: [str(x) for x in v] for k, v in have.items()}, f)
    return have


def merge_near_copy_patients(rows, hashes, thr=6):
    """Joins patient IDs that share a near-identical photo (any flip/rotation), so the by-patient split cannot leak
    through a photo filed under two IDs. Returns how many IDs were joined into another."""
    pats = sorted({r["patient"] for r in rows})
    parent = {p: p for p in pats}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p
    H8 = np.array([hashes[r["name"]] for r in rows], dtype=np.uint64)       # n x 8
    h0 = H8[:, 0]
    joined = 0
    for i in range(len(rows)):
        d = mgs.popcount64(h0[i] ^ H8[i + 1:]).min(axis=1) if i + 1 < len(rows) else []
        for j in np.flatnonzero(np.asarray(d) <= thr) + i + 1:
            a, b = find(rows[i]["patient"]), find(rows[j]["patient"])
            if a != b:
                parent[max(a, b)] = min(a, b)
                joined += 1
    for r in rows:
        r["patient_id"] = r["patient"]
        r["patient"] = find(r["patient"])
    return joined


def near_copy_in_train(split_rows, hashes, thr=6):
    """Names of test photos with a near-identical photo (dHash <= thr, any flip/rotation) in training."""
    tr = [r for r in split_rows if r["split"] == "train"]
    if not tr:
        return set()
    H = np.array([hashes[r["name"]] for r in tr], dtype=np.uint64)            # train x 8 orientations
    hit = set()
    for r in split_rows:
        if r["split"] != "test":
            continue
        h = np.uint64(hashes[r["name"]][0])
        if int(mgs.popcount64(h ^ H).min()) <= thr:
            hit.add(r["name"])
    return hit


def patient_breakdown(root, split_rows, model_dir, near):
    """Accuracy on test photos whose patient has photos in training vs the rest, and on near copies."""
    pred_csv = os.path.join(model_dir, "test_predictions.csv")
    train_pat = {r["patient"] for r in split_rows if r["split"] == "train"}
    info = {le.key(root, r["path"]): r for r in split_rows if r["split"] == "test"}
    h = {"seen": [0, 0], "unseen": [0, 0], "near": [0, 0]}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        for p in csv.DictReader(f):
            r = info.get(le.key(root, p["path"]))
            if r is None:
                continue
            ok = p["true"] == p["pred"]
            k = "seen" if r["patient"] in train_pat else "unseen"
            h[k][0] += ok
            h[k][1] += 1
            if r["name"] in near:
                h["near"][0] += ok
                h["near"][1] += 1
    acc = lambda x: round(x[0] / x[1], 4) if x[1] else None  # noqa: E731
    return {"test_patient_in_train": h["seen"][1], "acc_patient_in_train": acc(h["seen"]),
            "test_patient_not_in_train": h["unseen"][1], "acc_patient_not_in_train": acc(h["unseen"]),
            "test_near_copy_in_train": h["near"][1], "acc_near_copy": acc(h["near"])}


def balanced_accuracy(root, split_rows, model_dir, n_boot=2000, seed=0):
    """Mean per-class recall with a bootstrap over test patients. Unlike accuracy and macro F1 it does not depend on
    the class mix of the test set, which differs between the random and the by-patient split."""
    info = {le.key(root, r["path"]): r["patient"] for r in split_rows if r["split"] == "test"}
    by_pat = {}
    with open(os.path.join(model_dir, "test_predictions.csv"), newline="", encoding="utf-8") as f:
        for p in csv.DictReader(f):
            pat = info.get(le.key(root, p["path"]))
            if pat is not None:
                by_pat.setdefault(pat, []).append((p["true"], p["true"] == p["pred"]))

    def score(groups):
        hit, n = Counter(), Counter()
        for g in groups:
            for t, ok in g:
                n[t] += 1
                hit[t] += ok
        return sum(hit[c] / n[c] for c in n) / len(n) if n else None
    groups = list(by_pat.values())
    if not groups:
        return {"test_balanced_accuracy": None, "test_balanced_accuracy_ci95": None}
    rng = random.Random(seed)
    boots = sorted(b for b in (score(rng.choices(groups, k=len(groups))) for _ in range(n_boot)) if b is not None)
    return {"test_balanced_accuracy": round(score(groups), 4),
            "test_balanced_accuracy_ci95": [round(boots[int(0.025 * len(boots))], 4),
                                            round(boots[int(0.975 * len(boots)) - 1], 4)]}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{100 * xs[0]:.1f}%"
    return f"{100 * statistics.mean(xs):.1f} ± {100 * statistics.stdev(xs):.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "external", "zenodo_oral_cancer"))
    ap.add_argument("--work", default=os.path.join("data", "external", "zenodo_leak"), help="split CSVs, hash cache")
    ap.add_argument("--models", default=os.path.join("models", "zenodo_leak"))
    ap.add_argument("--results", default=os.path.join("results", "paper", "zenodo_leak"))
    ap.add_argument("--arch", default="dinov2_base")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--protocols", default="image,patient")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train-args", default="", help="Extra options for train_classifier.py (tests: --no-pretrained ...)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    rows, missing, n_csv = load_rows(root)
    if not rows:
        sys.exit(f"[zenodo_leak] no images found under {root} (Imagewise_Data.csv + extracted Images.zip)")
    n_pat = len({r["patient"] for r in rows})
    print(f"[zenodo_leak] {n_csv} rows in the CSV, {len(rows)} photos used ({missing} missing), {n_pat} patients; "
          "categories: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r['class'] for r in rows).items())))
    per_pat = Counter(r["patient"] for r in rows)
    print(f"[zenodo_leak] photos per patient: median {statistics.median(per_pat.values()):g}, max {max(per_pat.values())}")
    mixed = sum(len({r['class'] for r in rows if r['patient'] == p}) > 1 for p in per_pat)
    print(f"[zenodo_leak] patients with photos in more than one category: {mixed}")

    print("[zenodo_leak] hashing photos for the near-copy count (cached)...", flush=True)
    hashes = image_hashes(rows, os.path.join(args.work, "dhash_cache.json"))

    merged = merge_near_copy_patients(rows, hashes)
    print(f"[zenodo_leak] patients joined because they share a near-identical photo (dHash <= 6): {merged}; "
          f"patient groups used for the split: {len({r['patient'] for r in rows})}")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    os.makedirs(args.work, exist_ok=True)
    plan = []
    for s in seeds:
        for p in protocols:
            sr = split_by_image(rows, s) if p == "image" else split_by_patient(rows, s)
            csv_path = os.path.join(args.work, f"{p}_s{s}.csv")
            write_split(csv_path, sr)
            name = f"{p}_{args.arch}_s{s}"
            plan.append((p, s, name, os.path.join(args.models, name), csv_path, sr))

    todo = [x for x in plan if not done(x[3])]
    print(f"\n[zenodo_leak] {len(plan)} runs ({len(seeds)} seeds x {len(protocols)} splits), {len(plan) - len(todo)} "
          "already done")
    failed = []
    if not args.summary_only:
        t_start = time.time()
        for k, (p, s, name, out, csv_path, sr) in enumerate(todo, 1):
            print(f"\n[zenodo_leak {k}/{len(todo)}] {name}: {PROTO_TEXT[p]}, seed {s} "
                  f"(up to {args.epochs} epochs, early stop)...", flush=True)
            cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", root,
                   "--split", csv_path, "--out", out, "--arch", args.arch, "--img", "224",
                   "--epochs", str(args.epochs), "--seed", str(s), "--lr", "3e-4", "--backbone-lr-mult", "0.1",
                   "--note", f"Zenodo patient-leak replication: {PROTO_TEXT[p]}, seed {s}"]
            if args.arch in ("dinov2_base", "vit_b_16"):
                cmd.append("--grad-checkpoint")
            if args.gpu_mem_fraction > 0:
                cmd += ["--gpu-mem-fraction", str(args.gpu_mem_fraction)]
            cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                failed.append(name)
                print(f"\n[zenodo_leak] {name} FAILED (exit code {rc}); going on, rerun later to retry.", flush=True)
                if len(failed) >= 3 and failed == [x[2] for x in todo[k - len(failed):k]]:
                    print("[zenodo_leak] 3 failures in a row: stopping (setup problem?).")
                    break
                continue
            print(f"[zenodo_leak] {k}/{len(todo)} done, elapsed {(time.time() - t_start) / 3600:.1f} h", flush=True)

    # ---- summary
    runs = []
    for p, s, name, out, csv_path, sr in plan:
        if not done(out):
            continue
        with open(os.path.join(out, "metrics.json")) as f:
            m = json.load(f)
        near = near_copy_in_train(sr, hashes)
        r = {"protocol": p, "seed": s, "name": name, "n_train": m.get("n_train"), "n_test": m.get("n_test"),
             "test_patients": len({x["patient"] for x in sr if x["split"] == "test"}),
             "test_accuracy": m.get("test_accuracy"), "test_macro_f1": m.get("test_macro_f1"),
             "best_epoch": m.get("best_epoch"), "train_minutes": m.get("train_minutes")}
        r.update(le.photo_group_ci(root, csv_path, out, {}))     # group column = patient
        r["ci_method"] = "bootstrap over patients"
        r.update(patient_breakdown(root, sr, out, near))
        r.update(balanced_accuracy(root, sr, out))
        runs.append(r)
        dst = os.path.join(args.results, "runs", name)
        os.makedirs(dst, exist_ok=True)
        for fn in ("metrics.json", "test_report.txt", "test_predictions.csv", "history.csv"):
            src = os.path.join(out, fn)
            if not os.path.exists(src):
                continue
            if fn == "test_predictions.csv":   # keep image names only, not local folder paths
                with open(src, newline="", encoding="utf-8") as f, \
                        open(os.path.join(dst, fn), "w", newline="", encoding="utf-8") as g:
                    rd, w = csv.reader(f), csv.writer(g)
                    w.writerow(next(rd))
                    for row in rd:
                        w.writerow([os.path.basename(row[0].replace("\\", "/"))] + row[1:])
            else:
                shutil.copy2(src, os.path.join(dst, fn))

    by = {(r["protocol"], r["seed"]): r for r in runs}
    L = ["# Patient leakage on a second dataset: Sri Lankan oral photos (Zenodo 10664056)", "",
         f"{len(rows)} photos of {n_pat} patients, 4 categories (Healthy / Benign / OPMD / OCA), 70/15/15 split "
         "stratified by category. Same recipe for every run: DINOv2-base, AdamW, lr 3e-4 / 3e-5, up to "
         f"{args.epochs} epochs, early stop on val macro F1, 224 px, no TTA. Seed = split seed = training seed.",
         "95% intervals: bootstrap over test PATIENTS (all photos of a patient drawn together) for both splits.",
         "\"Near copy\" = a flip/rotation-invariant dHash within 6 bits of a training photo.", "",
         "| Split | Seed | Train / val / test photos | Test patients | Accuracy (95% CI) | Balanced accuracy (95% CI) | Macro F1 (95% CI) | "
         "Test photos whose patient is in training | Accuracy on those | Accuracy on the rest | Near copies in training |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in protocols:
        for s in seeds:
            r = by.get((p, s))
            if r is None:
                L.append(f"| {PROTO_TEXT[p]} | {s} | not run | | | | | | | | |")
                continue
            sr = next(x[5] for x in plan if x[0] == p and x[1] == s)
            n = Counter(x["split"] for x in sr)
            ca, cf = r.get("test_accuracy_ci95") or [None, None], r.get("test_macro_f1_ci95") or [None, None]
            cb = r.get("test_balanced_accuracy_ci95") or [None, None]
            L.append(f"| {PROTO_TEXT[p]} | {s} | {n['train']} / {n['val']} / {n['test']} | {r['test_patients']} | "
                     f"{pct(r['test_accuracy'])} ({pct(ca[0])}-{pct(ca[1])}) | "
                     f"{pct(r.get('test_balanced_accuracy'))} ({pct(cb[0])}-{pct(cb[1])}) | {r['test_macro_f1']:.3f} "
                     f"({cf[0]:.3f}-{cf[1]:.3f}) | {r['test_patient_in_train']} of {r['n_test']} | "
                     f"{pct(r['acc_patient_in_train'])} | {pct(r['acc_patient_not_in_train'])} | "
                     f"{r['test_near_copy_in_train']} |")
    L += ["", "## Gap: random split by photo minus split by patient (same seed)", ""]
    gaps, gaps_f1, gaps_bal = [], [], []
    for s in seeds:
        a, b = by.get(("image", s)), by.get(("patient", s))
        if a and b:
            gaps.append(a["test_accuracy"] - b["test_accuracy"])
            gaps_f1.append(a["test_macro_f1"] - b["test_macro_f1"])
            ba, bb = a.get("test_balanced_accuracy"), b.get("test_balanced_accuracy")
            bal = ""
            if ba is not None and bb is not None:
                gaps_bal.append(ba - bb)
                bal = f", balanced accuracy {pct(ba)} vs {pct(bb)} ({100 * gaps_bal[-1]:+.1f} points)"
            L.append(f"- seed {s}: accuracy {pct(a['test_accuracy'])} vs {pct(b['test_accuracy'])} "
                     f"(**{100 * gaps[-1]:+.1f} points**){bal}, macro F1 {a['test_macro_f1']:.3f} vs {b['test_macro_f1']:.3f}")
    if gaps:
        L.append(f"- mean over {len(gaps)} seed(s): {100 * statistics.mean(gaps):+.1f} points accuracy "
                 f"(range {100 * min(gaps):+.1f} to {100 * max(gaps):+.1f}), "
                 f"{statistics.mean(gaps_f1):+.3f} macro F1"
                 + (f", {100 * statistics.mean(gaps_bal):+.1f} points balanced accuracy" if gaps_bal else ""))
        L.append("- The two splits have different test sets (whole patients cannot meet the category quotas exactly), "
                 "so accuracy and macro F1 also move with the class mix; balanced accuracy (mean recall per class) does not.")
    L += ["", f"Mean accuracy: random by photo {mean_sd([by[('image', s)]['test_accuracy'] for s in seeds if ('image', s) in by])}, "
          f"by patient {mean_sd([by[('patient', s)]['test_accuracy'] for s in seeds if ('patient', s) in by])}."]
    if failed:
        L += ["", f"Failed runs (rerun the script to retry): {', '.join(failed)}"]
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, "zenodo_leak_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.results, "zenodo_leak.json"), "w") as f:
        json.dump({"photos": len(rows), "patients": n_pat, "runs": runs, "gaps_accuracy": gaps,
                   "gaps_macro_f1": gaps_f1, "gaps_balanced_accuracy": gaps_bal, "failed": failed}, f, indent=1)
    print("\n" + "\n".join(L))
    print(f"\nSaved to {args.results}")
    if failed and not runs:
        sys.exit(1)


if __name__ == "__main__":
    main()
