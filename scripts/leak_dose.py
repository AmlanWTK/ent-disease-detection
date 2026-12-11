"""
leak_dose.py - Dose-response of the leak: how much does accuracy inflate per share of leaked test photographs, and
does it matter how the leaked copy was made?

Base data: split v1c of the 501 MOD photographs and our 9 deterministic augmented copies of each (leak_experiment.py,
augment(); the same copies as the "augmented MOD, group split" run on split v1c).

  training     every training photo and its 9 copies        (366 x 10, the same in every run)
  validation   every validation photo and its 9 copies      (73 x 10, never leaked)
  test         the 62 ORIGINAL test photographs             (the same in every run)
  leak         for a share f of the test photos, 4 augmented copies of each are added to training:
                 dihedral    mirror, vertical flip, 90 and 180 degree rotation      (copies a0-a3)
                 distorted   +20 and -20 degree rotation, shear, 84% zoom           (copies a5-a8)
               f = 0, 0.10, 0.25, 0.50, 1.00; the leaked photos are drawn per class with the run's seed and are
               nested (the 10% set lies inside the 25% set, and so on). Copies of the other test photos are unused.

Runs: f = 0 once, and each f > 0 for both copy types, at seeds 42, 43, 44: 27 runs. Recipe as the architecture sweep
(DINOv2-base, AdamW, lr 3e-4 for the new layer and x0.1 for the body, up to 30 epochs, early stop on validation macro
F1, 7 classes, 224 px, gradient checkpointing, no TTA). Each run reports accuracy on all 62 test photos and,
separately, on its leaked and its non-leaked test photos (a within-model comparison).

Writes results/paper/leak_dose/: leak_dose.md, leak_dose.json, runs/<name>/ (metrics, predictions, split CSV; no
images, no weights). Models go to models/paper_leak_dose/<name>/. Finished runs are skipped, so the script can be
stopped and restarted; a run that fails is reported and skipped.

Usage (repo root):
    python scripts/leak_dose.py --dry-run          # write the 27 split CSVs and print their counts, no training
    python scripts/leak_dose.py --smoke            # 1 epoch, 2 runs, small images: check the pipeline end to end
    python scripts/leak_dose.py                    # the full experiment (27 runs, about 7 h on one RTX 3080)
    python scripts/leak_dose.py --summary-only     # rebuild the table from finished runs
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
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import leak_experiment as le  # noqa: E402

DATA = os.path.join(REPO, "data", "mouth", "mod")
SPLIT = os.path.join(DATA, "split_v1c", "split.csv")
AUG_WORK = os.path.join(REPO, "data", "mouth", "leak_experiment_v1c")     # holds aug_x9/ (shared with leak_aug_v1c)
WORK = os.path.join(REPO, "data", "mouth", "leak_dose")
COPY_TYPES = {"dihedral": [0, 1, 2, 3], "distorted": [5, 6, 7, 8]}
COPY_TEXT = {"none": "no leak", "dihedral": "mirror / flip / 90 / 180 degrees",
             "distorted": "+-20 degrees / shear / zoom"}
FRACTIONS = [0.0, 0.10, 0.25, 0.50, 1.00]


def run_name(ctype, f, seed):
    return f"f{int(round(f * 100)):03d}_{ctype}_s{seed}"


def plan(seeds):
    out = []
    for s in seeds:
        out.append(("none", 0.0, s))
        for f in FRACTIONS[1:]:
            for t in COPY_TYPES:
                out.append((t, f, s))
    return out


def leaked_photos(test_rows, f, seed):
    """Nested, class-stratified choice: the first round(f * n_class) photos of each class in a seeded order."""
    by = defaultdict(list)
    for r in sorted(test_rows, key=lambda r: r["path"]):
        by[r["class"]].append(r["path"])
    rng = random.Random(seed)
    chosen = set()
    for c in sorted(by):
        order = by[c][:]
        rng.shuffle(order)
        chosen.update(order[:round(f * len(order))])
    return chosen


def build_split(pool, ctype, f, seed, path):
    """pool: rows from le.prepare_splits' aug_group.csv (originals and copies, v1c side in 'split')."""
    originals = [r for r in pool if r["path"] == r["source"]]
    test_orig = [r for r in originals if r["split"] == "test"]
    leak = leaked_photos(test_orig, f, seed) if ctype != "none" else set()
    keep_k = set(COPY_TYPES.get(ctype, []))
    rows = []
    for r in pool:
        is_orig = r["path"] == r["source"]
        if r["split"] in ("train", "val"):
            rows.append(dict(r))
        elif is_orig:                                    # test: originals only
            rows.append(dict(r, split="test"))
        elif r["source"] in leak and copy_index(r["path"]) in keep_k:
            rows.append(dict(r, split="train", group=r["group"] + "_leak"))
    le.write_csv(path, rows)
    return {"leaked_photos": sorted(leak), "n_train": sum(r["split"] == "train" for r in rows),
            "n_val": sum(r["split"] == "val" for r in rows), "n_test": sum(r["split"] == "test" for r in rows),
            "n_leaked_copies": sum(str(r.get("group", "")).endswith("_leak") for r in rows)}


def copy_index(path):
    stem = os.path.splitext(os.path.basename(path.replace("\\", "/")))[0]
    return int(stem.rsplit("__a", 1)[1]) if "__a" in stem else -1


def norm(p):
    return os.path.normpath(p.replace("\\", "/")).replace("\\", "/")


def score(run_dir, leak):
    """Accuracy on all test photos, on the leaked ones and on the others, from test_predictions.csv."""
    with open(os.path.join(run_dir, "test_predictions.csv"), newline="", encoding="utf-8") as f:
        pred = list(csv.DictReader(f))
    leak_n = {norm(p) for p in leak}
    hit = defaultdict(list)
    for r in pred:
        ok = r["true"] == r["pred"]
        hit["all"].append(ok)
        hit["leaked" if norm(r["path"]) in leak_n else "not_leaked"].append(ok)
    acc = {k: (sum(v) / len(v) if v else None) for k, v in hit.items()}
    return {"acc_all": acc.get("all"), "acc_leaked": acc.get("leaked"), "acc_not_leaked": acc.get("not_leaked"),
            "n_all": len(hit["all"]), "n_leaked": len(hit["leaked"]), "n_not_leaked": len(hit["not_leaked"])}


def summarise(results_dir, runs):
    by = defaultdict(list)
    for r in runs:
        by[(r["copy_type"], r["fraction"])].append(r)
    base = [r["acc_all"] for r in by[("none", 0.0)]]
    lines = ["# Leak dose-response on split v1c", "",
             "DINOv2-base, sweep recipe, 7 classes. Test: the 62 original test photographs of split v1c in every run. "
             "For a share f of them, 4 augmented copies are added to training (dihedral: mirror, flip, 90 and 180 "
             "degrees; distorted: +-20 degrees, shear, zoom). Cells: mean over seeds (min-max); n = seeds.", "",
             "| Leaked share f | Copy type | Accuracy, all 62 | Accuracy, leaked photos | Accuracy, other photos | "
             "Gain over f = 0 (points) | n |", "|---|---|---|---|---|---|---|"]

    def cell(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return "-"
        return f"{100 * statistics.mean(xs):.1f}%" + (f" ({100 * min(xs):.1f}-{100 * max(xs):.1f})" if len(xs) > 1 else "")

    for f in FRACTIONS:
        for t in (["none"] if f == 0 else list(COPY_TYPES)):
            rs = by.get((t, f), [])
            if not rs:
                continue
            gain = (100 * (statistics.mean(r["acc_all"] for r in rs) - statistics.mean(base))) if base else None
            lines.append(f"| {f:.0%} | {COPY_TEXT[t]} | {cell([r['acc_all'] for r in rs])} | "
                         f"{cell([r['acc_leaked'] for r in rs])} | {cell([r['acc_not_leaked'] for r in rs])} | "
                         + (f"{gain:+.1f}" if gain is not None else "-") + f" | {len(rs)} |")
    # within-model contrast: leaked vs not-leaked test photos in the same run (0 < f < 1)
    lines += ["", "## Within the same model: leaked against non-leaked test photographs (0 < f < 1)", "",
              "| Copy type | Leaked share f | Leaked minus other photos, points (per seed) |", "|---|---|---|"]
    for t in COPY_TYPES:
        for f in FRACTIONS[1:-1]:
            rs = by.get((t, f), [])
            d = [100 * (r["acc_leaked"] - r["acc_not_leaked"]) for r in rs
                 if r["acc_leaked"] is not None and r["acc_not_leaked"] is not None]
            if d:
                lines.append(f"| {COPY_TEXT[t]} | {f:.0%} | " + ", ".join(f"{x:+.1f}" for x in d) +
                             f" (mean {statistics.mean(d):+.1f}) |")
    # least-squares slope of accuracy on f, per copy type, all seeds pooled (f = 0 runs shared)
    lines += ["", "## Slope: accuracy points gained per 10% of test photos leaked (least squares, all runs)", ""]
    slopes = {}
    for t in COPY_TYPES:
        pts = [(0.0, r["acc_all"]) for r in by[("none", 0.0)]] + \
              [(f, r["acc_all"]) for f in FRACTIONS[1:] for r in by.get((t, f), [])]
        if len({x for x, _ in pts}) > 1:
            mx, my = statistics.mean(x for x, _ in pts), statistics.mean(y for _, y in pts)
            b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
            slopes[t] = 10 * b       # points per 10% leaked (accuracy is a fraction: x100 / 10)
            lines.append(f"- {COPY_TEXT[t]}: {slopes[t]:+.2f} points per 10% leaked ({len(pts)} runs)")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "leak_dose.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(results_dir, "leak_dose.json"), "w") as f:
        json.dump({"fractions": FRACTIONS, "copy_types": COPY_TYPES, "runs": runs, "slope_points_per_10pct": slopes},
                  f, indent=1)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--models", default=os.path.join(REPO, "models", "paper_leak_dose"))
    ap.add_argument("--results", default=os.path.join(REPO, "results", "paper", "leak_dose"))
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--train-args", default="", help="Extra options for train_classifier.py")
    ap.add_argument("--dry-run", action="store_true", help="Write the split CSVs and print counts; no training")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 2 runs, 96 px, few images: pipeline check")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    todo = plan(seeds)
    if args.smoke:
        todo = [("none", 0.0, seeds[0]), ("dihedral", 0.5, seeds[0])]
        args.models += "_smoke"
        args.results = os.path.join(REPO, "results", "paper", "leak_dose_smoke")

    csvs = le.prepare_splits(DATA, SPLIT, AUG_WORK, 9, 42, {})       # makes aug_x9/ if missing, writes aug_group.csv
    with open(csvs["aug_group"], newline="", encoding="utf-8") as f:
        pool = list(csv.DictReader(f))
    os.makedirs(WORK, exist_ok=True)

    runs, failed = [], []
    t0 = time.time()
    for i, (t, f, s) in enumerate(todo, 1):
        name = run_name(t, f, s)
        split_csv = os.path.join(WORK, name + ".csv")
        info = build_split(pool, t, f, s, split_csv)
        out = os.path.join(args.models, name)
        res = os.path.join(args.results, "runs", name)
        if args.dry_run:
            print(f"[dose] {name}: train {info['n_train']}, val {info['n_val']}, test {info['n_test']}, "
                  f"leaked photos {len(info['leaked_photos'])}, leaked copies in training {info['n_leaked_copies']}")
            continue
        if not args.summary_only and not le_done(out):
            cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", DATA,
                   "--split", split_csv, "--out", out, "--arch", "dinov2_base", "--img", "224",
                   "--epochs", str(args.epochs), "--seed", str(s), "--lr", "3e-4", "--backbone-lr-mult", "0.1",
                   "--grad-checkpoint", "--resume",
                   "--note", f"paper leak dose-response: {f:.0%} of test photos leaked, {t} copies, seed {s}"]
            if args.gpu_mem_fraction:
                cmd += ["--gpu-mem-fraction", str(args.gpu_mem_fraction)]
            if args.smoke:
                cmd = [c for c in cmd if c != "--grad-checkpoint"]
                cmd[cmd.index("--epochs") + 1] = "1"
                cmd[cmd.index("--img") + 1] = "96"
                cmd += ["--limit", "40", "--workers", "0"]
            cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
            print(f"\n[dose] run {i}/{len(todo)}: {name}  ({(time.time() - t0) / 60:.0f} min so far)", flush=True)
            if subprocess.run(cmd).returncode != 0:
                failed.append(name)
                print(f"[dose] {name} FAILED: skipped (rerun the script to retry)")
                continue
        if not le_done(out):
            continue
        os.makedirs(res, exist_ok=True)
        for fn in ("metrics.json", "test_report.txt", "test_predictions.csv", "history.csv"):
            if os.path.exists(os.path.join(out, fn)):
                shutil.copy2(os.path.join(out, fn), os.path.join(res, fn))
        shutil.copy2(split_csv, os.path.join(res, "split.csv"))
        with open(os.path.join(res, "leaked_photos.json"), "w") as fh:
            json.dump(info["leaked_photos"], fh, indent=0)
        sc = score(out, info["leaked_photos"])
        with open(os.path.join(out, "metrics.json")) as fh:
            m = json.load(fh)
        runs.append({"name": name, "copy_type": t, "fraction": f, "seed": s, **sc,
                     "n_leaked_photos": len(info["leaked_photos"]), "n_leaked_copies": info["n_leaked_copies"],
                     "n_train": info["n_train"], "test_macro_f1": m.get("test_macro_f1"),
                     "best_epoch": m.get("best_epoch"), "train_minutes": m.get("train_minutes")})
    if args.dry_run:
        return
    if runs:
        summarise(args.results, runs)
    if failed:
        print(f"\n[dose] {len(failed)} run(s) failed: {', '.join(failed)}")


def le_done(out):
    return os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "test_predictions.csv"))


if __name__ == "__main__":
    main()
