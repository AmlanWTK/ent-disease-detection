"""zenodo_leak_paired.py - Patient-level leakage on the Sri Lankan photos, paired on identical test photographs.

zenodo_leak.py compares a random split by photo with a split by patient, but the two splits have different test sets
(size and category mix), so their gap is not a paired estimate. Here the test photographs are fixed and only the
training set changes:

  1. Patients are split 70 / 15 / 15 by patient (as in zenodo_leak.py, stratified by each patient's most common
     category; patient IDs that share a near-identical photo are joined first).
  2. Test patients with at least 2 photos keep the larger half of their photos as test photos; their other
     photos are "companions". Test patients with a single photo are dropped from both arms.
  3. clean  : train = the training patients' photos. Companions are not used.
     leaky  : the same training set, with every companion added and, to keep the training size and category mix
              equal, the same number of training photos of the same category removed at random.
     Both arms share the validation patients and are scored on the identical test photos.

The gain from leakage is leaky minus clean on the same photos, with a paired bootstrap over test patients (both
arms' predictions for a patient drawn together). Reported: accuracy, balanced accuracy, macro F1 and cancer-vs-rest
AUROC per seed, and the paired differences.

One recipe for every run, the same as zenodo_leak.py: DINOv2-base, AdamW, lr 3e-4 / 3e-5, up to 30 epochs, early stop
on val macro F1, 224 px, no TTA. Seeds 42, 43, 44 (seed = split + training seed); 6 runs.

Images stay on this PC (CC BY-NC-ND 4.0, access on request). Writes results/paper/zenodo_leak_paired/ (table, json,
runs/<name>/ with image names only) and models/zenodo_leak_paired/. Finished runs are skipped, so the script can be
stopped and restarted.

Usage (repo root):
    py -3.11 scripts/zenodo_leak_paired.py
    py -3.11 scripts/zenodo_leak_paired.py --seeds 42 --epochs 2        # quick check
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import leak_experiment as le  # noqa: E402
import zenodo_leak as zl  # noqa: E402

ARMS = {"clean": "Test patients' other photos kept out of training",
        "leaky": "Test patients' other photos in training (size- and category-matched)"}
CLASSES = ["Benign", "Healthy", "OCA", "OPMD"]


def paired_split(rows, seed):
    """Returns (clean_rows, leaky_rows, info). Rows carry split in train/val/test/unused."""
    base = zl.split_by_patient(rows, seed)
    rng = random.Random(1000 + seed)
    by_pat = defaultdict(list)
    for r in base:
        if r["split"] == "test":
            by_pat[r["patient"]].append(r)
    test_names, companions, dropped = set(), [], 0
    for p in sorted(by_pat):
        rs = sorted(by_pat[p], key=lambda r: r["name"])
        if len(rs) < 2:
            dropped += 1
            continue
        rng.shuffle(rs)
        k = (len(rs) + 1) // 2      # the larger half is test
        test_names.update(r["name"] for r in rs[:k])
        companions += rs[k:]
    comp_names = {r["name"] for r in companions}

    clean = []
    for r in base:
        s = r["split"]
        if s == "test":
            s = "test" if r["name"] in test_names else "unused"
        clean.append(dict(r, split=s))

    # leaky: add every companion to training, remove as many training photos of the same category
    need = Counter(r["class"] for r in companions)
    train_by_cls = defaultdict(list)
    for r in clean:
        if r["split"] == "train":
            train_by_cls[r["class"]].append(r["name"])
    removed = set()
    for c, n in sorted(need.items()):
        pool = sorted(train_by_cls[c])
        if n > len(pool):
            sys.exit(f"[paired] seed {seed}: {n} {c} companions but only {len(pool)} {c} training photos")
        removed.update(rng.sample(pool, n))
    leaky = []
    for r in clean:
        s = r["split"]
        if r["name"] in comp_names:
            s = "train"
        elif r["name"] in removed:
            s = "unused"
        leaky.append(dict(r, split=s))

    n_c = Counter(r["split"] for r in clean)
    n_l = Counter(r["split"] for r in leaky)
    assert n_c["train"] == n_l["train"] and n_c["test"] == n_l["test"]
    assert {r["name"] for r in clean if r["split"] == "test"} == {r["name"] for r in leaky if r["split"] == "test"}
    assert Counter(r["class"] for r in clean if r["split"] == "train") == \
        Counter(r["class"] for r in leaky if r["split"] == "train")
    info = {"test_photos": n_c["test"], "test_patients": len(by_pat) - dropped,
            "single_photo_test_patients_dropped": dropped, "companions_added": len(companions),
            "train_photos": n_c["train"], "val_photos": n_c["val"]}
    return clean, leaky, info


def write_split(path, rows):
    zl.write_split(path, [r for r in rows if r["split"] != "unused"])


def load_preds(root, model_dir, rows):
    """name -> (patient, true, pred, p_OCA) for the test photos."""
    info = {le.key(root, r["path"]): r for r in rows if r["split"] == "test"}
    out = {}
    with open(os.path.join(model_dir, "test_predictions.csv"), newline="", encoding="utf-8") as f:
        for p in csv.DictReader(f):
            r = info.get(le.key(root, p["path"]))
            if r is not None:
                out[r["name"]] = (r["patient"], p["true"], p["pred"], float(p.get("p_OCA", "nan")))
    return out


def auroc(pos, neg):
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, s = {}, 0, 0.0
    ranks = [0.0] * len(allv)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    s = sum(rk for rk, (_, y) in zip(ranks, allv) if y == 1)
    return (s - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def scores(items):
    """items: list of (true, pred, p_OCA). Accuracy, balanced accuracy, macro F1, cancer AUROC."""
    n = len(items)
    if not n:
        return {}
    acc = sum(t == p for t, p, _ in items) / n
    rec, f1 = [], []
    for c in sorted({t for t, _, _ in items}):
        tp = sum(t == c and p == c for t, p, _ in items)
        fn = sum(t == c and p != c for t, p, _ in items)
        fp = sum(t != c and p == c for t, p, _ in items)
        rec.append(tp / (tp + fn) if tp + fn else 0.0)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    au = auroc([s for t, _, s in items if t == "OCA"], [s for t, _, s in items if t != "OCA"])
    return {"accuracy": acc, "balanced_accuracy": sum(rec) / len(rec), "macro_f1": sum(f1) / len(f1),
            "cancer_auroc": au}


def paired(pc, pl, n_boot=2000, seed=0):
    """Leaky minus clean on the same photos, with a bootstrap over test patients."""
    names = sorted(set(pc) & set(pl))
    by_pat = defaultdict(list)
    for nm in names:
        by_pat[pc[nm][0]].append(nm)
    pats = sorted(by_pat)

    def diff(sel):
        a = scores([pc[n][1:] for n in sel])
        b = scores([pl[n][1:] for n in sel])
        return {k: (None if a.get(k) is None or b.get(k) is None else b[k] - a[k]) for k in a}
    point = diff(names)
    rng = random.Random(seed)
    boots = defaultdict(list)
    for _ in range(n_boot):
        sel = [n for p in rng.choices(pats, k=len(pats)) for n in by_pat[p]]
        for k, v in diff(sel).items():
            if v is not None:
                boots[k].append(v)
    ci = {}
    for k, v in boots.items():
        v.sort()
        ci[k] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    both = Counter((pc[n][1] == pc[n][2], pl[n][1] == pl[n][2]) for n in names)
    return {"photos": len(names), "patients": len(pats), "diff": point, "ci95": ci,
            "clean_only_correct": both[(True, False)], "leaky_only_correct": both[(False, True)],
            "both_correct": both[(True, True)], "both_wrong": both[(False, False)]}


def pts(x):
    return "-" if x is None else f"{100 * x:+.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "external", "zenodo_oral_cancer"))
    ap.add_argument("--work", default=os.path.join("data", "external", "zenodo_leak_paired"))
    ap.add_argument("--hash-cache", default=os.path.join("data", "external", "zenodo_leak", "dhash_cache.json"))
    ap.add_argument("--models", default=os.path.join("models", "zenodo_leak_paired"))
    ap.add_argument("--results", default=os.path.join("results", "paper", "zenodo_leak_paired"))
    ap.add_argument("--arch", default="dinov2_base")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train-args", default="", help="Extra options for train_classifier.py (tests: --no-pretrained ...)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--splits-only", action="store_true", help="write and check the splits, train nothing")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    rows, missing, n_csv = zl.load_rows(root)
    if not rows:
        sys.exit(f"[paired] no images found under {root} (Imagewise_Data.csv + extracted Images.zip)")
    print(f"[paired] {len(rows)} photos ({missing} missing), {len({r['patient'] for r in rows})} patients", flush=True)
    hashes = zl.image_hashes(rows, args.hash_cache)
    joined = zl.merge_near_copy_patients(rows, hashes)
    print(f"[paired] patient IDs joined through near-identical photos: {joined}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    os.makedirs(args.work, exist_ok=True)
    plan, infos = [], {}
    for s in seeds:
        clean, leaky, info = paired_split(rows, s)
        infos[s] = info
        print(f"[paired] seed {s}: " + ", ".join(f"{k} {v}" for k, v in info.items()), flush=True)
        for arm, sr in (("clean", clean), ("leaky", leaky)):
            csv_path = os.path.join(args.work, f"{arm}_s{s}.csv")
            write_split(csv_path, sr)
            name = f"{arm}_{args.arch}_s{s}"
            plan.append((arm, s, name, os.path.join(args.models, name), csv_path, sr))
    if args.splits_only:
        print("[paired] splits written and checked (same test photos, same training size and category mix).")
        return

    todo = [x for x in plan if not zl.done(x[3])]
    print(f"\n[paired] {len(plan)} runs ({len(seeds)} seeds x 2 arms), {len(plan) - len(todo)} already done", flush=True)
    failed = []
    if not args.summary_only:
        t0 = time.time()
        for k, (arm, s, name, out, csv_path, sr) in enumerate(todo, 1):
            print(f"\n[paired {k}/{len(todo)}] {name}: {ARMS[arm]}, seed {s}...", flush=True)
            cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", root,
                   "--split", csv_path, "--out", out, "--arch", args.arch, "--img", "224",
                   "--epochs", str(args.epochs), "--seed", str(s), "--lr", "3e-4", "--backbone-lr-mult", "0.1",
                   "--note", f"Zenodo paired patient-leak test: {ARMS[arm]}, seed {s}"]
            if args.arch in ("dinov2_base", "vit_b_16"):
                cmd.append("--grad-checkpoint")
            if args.gpu_mem_fraction > 0:
                cmd += ["--gpu-mem-fraction", str(args.gpu_mem_fraction)]
            cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                failed.append(name)
                print(f"[paired] {name} FAILED (exit code {rc}); rerun later to retry.", flush=True)
                if len(failed) >= 3:
                    print("[paired] 3 failures: stopping (setup problem?).")
                    break
                continue
            print(f"[paired] {k}/{len(todo)} done, elapsed {(time.time() - t0) / 3600:.1f} h", flush=True)

    # ---- summary
    preds, res = {}, {"seeds": {}, "failed": failed, "splits": infos}
    for arm, s, name, out, csv_path, sr in plan:
        if not zl.done(out):
            continue
        preds[(arm, s)] = load_preds(root, out, sr)
        dst = os.path.join(args.results, "runs", name)
        os.makedirs(dst, exist_ok=True)
        for fn in ("metrics.json", "test_report.txt", "history.csv"):
            if os.path.exists(os.path.join(out, fn)):
                shutil.copy2(os.path.join(out, fn), os.path.join(dst, fn))
        with open(os.path.join(out, "test_predictions.csv"), newline="", encoding="utf-8") as f, \
                open(os.path.join(dst, "test_predictions.csv"), "w", newline="", encoding="utf-8") as g:
            rd, w = csv.reader(f), csv.writer(g)
            w.writerow(next(rd))
            for row in rd:   # image names only, no local paths
                w.writerow([os.path.basename(row[0].replace("\\", "/"))] + row[1:])

    L = ["# Patient leakage on the Sri Lankan photos, paired on identical test photographs", "",
         "Test patients fixed by a patient-level 70/15/15 split; each keeps about half of its photos as test photos. "
         "clean: those patients' other photos are not used. leaky: they are added to training, and the same number "
         "of training photos of the same category is removed, so training size and category mix are equal. Both arms "
         "share validation patients and test photos. DINOv2-base, one recipe, seed = split seed = training seed. "
         "95% intervals: paired bootstrap over test patients.", "",
         "| Seed | Test photos (patients) | Arm | Accuracy | Balanced accuracy | Macro F1 | Cancer AUROC |",
         "|---|---|---|---|---|---|---|"]
    for s in seeds:
        for arm in ARMS:
            if (arm, s) not in preds:
                L.append(f"| {s} | | {arm} | not run | | | |")
                continue
            sc = scores([v[1:] for v in preds[(arm, s)].values()])
            res["seeds"].setdefault(str(s), {})[arm] = sc
            au = "-" if sc["cancer_auroc"] is None else f"{sc['cancer_auroc']:.3f}"
            L.append(f"| {s} | {infos[s]['test_photos']} ({infos[s]['test_patients']}) | {arm} | "
                     f"{100 * sc['accuracy']:.1f}% | {100 * sc['balanced_accuracy']:.1f}% | {sc['macro_f1']:.3f} | {au} |")
    L += ["", "## Gain from leakage: leaky minus clean, same photos", ""]
    gains = defaultdict(list)
    for s in seeds:
        if ("clean", s) in preds and ("leaky", s) in preds:
            d = paired(preds[("clean", s)], preds[("leaky", s)], seed=s)
            res["seeds"][str(s)]["paired"] = d
            ci = d["ci95"]
            for k in ("accuracy", "balanced_accuracy", "macro_f1", "cancer_auroc"):
                if d["diff"].get(k) is not None:
                    gains[k].append(d["diff"][k])
            f = lambda k: (f"{pts(d['diff'][k])} ({pts(ci[k][0])} to {pts(ci[k][1])})"  # noqa: E731
                           if k in ci else pts(d["diff"].get(k)))
            au = d["diff"].get("cancer_auroc")
            L.append(f"- seed {s}: accuracy **{f('accuracy')} points**, balanced accuracy {f('balanced_accuracy')} "
                     f"points, macro F1 {f('macro_f1')} (x100), cancer AUROC "
                     + ("-" if au is None else f"{au:+.3f} ({ci['cancer_auroc'][0]:+.3f} to {ci['cancer_auroc'][1]:+.3f})")
                     + f"; photos right only when leaky {d['leaky_only_correct']}, only when clean {d['clean_only_correct']}")
    if gains:
        L.append("- mean over seeds: " + ", ".join(
            f"{k.replace('_', ' ')} {statistics.mean(v):+.3f}" if k == "cancer_auroc"
            else f"{k.replace('_', ' ')} {100 * statistics.mean(v):+.1f} points" for k, v in gains.items()))
        res["mean_gain"] = {k: statistics.mean(v) for k, v in gains.items()}
    if failed:
        L += ["", f"Failed runs (rerun to retry): {', '.join(failed)}"]
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, "zenodo_leak_paired_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.results, "zenodo_leak_paired.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
