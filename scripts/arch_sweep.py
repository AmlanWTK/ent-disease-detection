"""
arch_sweep.py - Is the leak gap a property of one network and one seed? (pre-submission review items C1, D5, B3)

Trains every architecture x seed on the splits written by leak_experiment.py, with ONE recipe for all of them
(AdamW, lr 3e-4 for the new last layer and 3e-5 for the pretrained body, up to 30 epochs, early stop on val macro
F1, 7 classes, no TTA, no ensemble):

  architectures  dinov2_base          (self-supervised ViT-B/14, our main model)
                 vit_b_16             (supervised ImageNet ViT-B/16)
                 resnet50             (supervised ImageNet CNN)
                 inception_resnet_v2  (the network of the original MOD paper; 299 px)
  seeds          42, 43, 44           (weights of the new layer, data order, augmentation)
  splits         rel_shipped          the authors' augmented release, its own folders (as published)
                 rel_v1               the same files regrouped by photo (no copies across splits)
                 honest               our group split v1 of the 501 original photos

dinov2_base with seed 42 is the run already in models/paper_leak (same recipe), so it is reused, not retrained.
DINOv2 and ViT-B train with gradient checkpointing (same results, less GPU memory, ~30% slower), so the sweep fits
next to another job on a shared GPU. --gpu-mem-fraction (or the environment variable GPU_MEM_FRACTION) caps each run's
GPU memory. A run that fails (e.g. out of memory under the cap) is reported and skipped; rerun the script to retry.
Accuracy intervals and "copy in training" counts use the same photo-level code as leak_experiment.py.

Writes results/paper/sweep/: sweep_table.md, sweep.json, runs/<name>/ (metrics, predictions, test groups).

Usage (repo root, after leak_experiment.py has written data/mouth/leak_experiment/*.csv):
    python scripts/arch_sweep.py
    python scripts/arch_sweep.py --archs resnet50 --seeds 42 --protocols honest   # a subset
Finished runs are skipped, so the script can be stopped and restarted.
"""

import argparse
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import leak_experiment as le  # noqa: E402

ARCH_TEXT = {"dinov2_base": "DINOv2-base (self-supervised ViT-B/14)", "vit_b_16": "ViT-B/16 (ImageNet)",
             "resnet50": "ResNet-50 (ImageNet)", "inception_resnet_v2": "InceptionResNetV2 (ImageNet, 299 px)"}
IMG = {"inception_resnet_v2": 299}
CHECKPOINTED = {"dinov2_base", "vit_b_16"}      # gradient checkpointing: same results, less memory
PROTO_TEXT = {"rel_v1c": "Released augmented MOD, regrouped by split v1c (copies corrected)",
              "honest_v1c": "Our group split v1c (501 photos, verified copies kept together)",
              "rel_shipped": "Released augmented MOD, its own folders (as published)",
              "rel_v1": "Released augmented MOD, regrouped by photo",
              "honest": "Our group split v1 (501 original photos)"}


def done(out):
    return os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "test_predictions.csv"))


def fmt_pct(xs):
    if not xs:
        return "-"
    m = 100 * statistics.mean(xs)
    if len(xs) == 1:
        return f"{m:.1f}%"
    return f"{m:.1f} ± {100 * statistics.stdev(xs):.1f}% ({100 * min(xs):.1f}-{100 * max(xs):.1f})"


def acc_of(out):
    try:
        with open(os.path.join(out, "metrics.json")) as f:
            return json.load(f).get("test_accuracy")
    except (OSError, ValueError):
        return None


def progress(k, todo, took, plan, t_start):
    """After each run: its accuracy, the leak gap if both splits of that network+seed are done, runs left and a
    finish-time estimate (mean duration so far per split; splits not seen yet use the overall mean)."""
    p, a, s, name, out = todo[k - 1]
    acc = acc_of(out)
    by = {(pp, aa, ss): o for pp, aa, ss, _, o in plan}
    line = f"[sweep] {k}/{len(todo)} done: {name} {100 * acc:.1f}%" if acc is not None else f"[sweep] {k}/{len(todo)} done: {name}"
    try:
        with open(os.path.join(out, "metrics.json")) as f:
            gb = json.load(f).get("gpu_peak_gb")
        line += f" (GPU peak {gb:.1f} GB)" if gb else ""
    except (OSError, ValueError):
        pass
    sh, v1 = acc_of(by.get(("rel_shipped", a, s), "")), acc_of(by.get(("rel_v1", a, s), ""))
    if p in ("rel_shipped", "rel_v1") and sh is not None and v1 is not None:
        line += f"   leak gap for {a} seed {s}: {100 * (sh - v1):+.1f} points"
    allt = [t for ts in took.values() for t in ts]
    left = sum(statistics.mean(took[pp]) if took.get(pp) else statistics.mean(allt) for pp, *_ in todo[k:])
    elapsed = time.time() - t_start
    line += (f"\n[sweep] elapsed {elapsed / 3600:.1f} h, about {left / 3600:.1f} h left"
             f" (finish ~{time.strftime('%H:%M', time.localtime(time.time() + left))})" if k < len(todo)
             else f"\n[sweep] all {len(todo)} runs finished in {elapsed / 3600:.1f} h")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--work", default=os.path.join("data", "mouth", "leak_experiment"),
                    help="Where leak_experiment.py wrote the split CSVs")
    ap.add_argument("--models", default=os.path.join("models", "paper_sweep"))
    ap.add_argument("--reuse", default=os.path.join("models", "paper_leak"),
                    help="leak_experiment models: dinov2_base seed 42 is taken from here")
    ap.add_argument("--results", default=os.path.join("results", "paper", "sweep"))
    ap.add_argument("--archs", default="dinov2_base,vit_b_16,resnet50,inception_resnet_v2")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--protocols", default="rel_shipped,rel_v1,honest")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train-args", default="", help="Extra options for train_classifier.py (tests: --no-pretrained ...)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0),
                    help="Cap each run's GPU memory at this fraction of the card (0.55 = 5.5 of 10 GB). Default: "
                         "environment variable GPU_MEM_FRACTION, else no cap")
    ap.add_argument("--summary-only", action="store_true", help="Only rebuild the table from finished runs")
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    csvs = {p: os.path.join(args.work, f"{p}.csv") for p in protocols}
    missing = [p for p, c in csvs.items() if not os.path.exists(c)]
    if missing:
        print(f"[sweep] no split CSV for {missing} in {args.work} (run scripts/leak_experiment.py first; rel_* need "
              "the augmented release in data/mouth/mod_released): skipping them")
        protocols = [p for p in protocols if p not in missing]
        if not protocols:
            sys.exit("[sweep] nothing to run")

    plan = []
    for p in protocols:
        for a in archs:
            for s in seeds:
                name = f"{p}_{a}_s{s}"
                reuse = os.path.join(args.reuse, f"{p}_7cls")
                out = reuse if (a == "dinov2_base" and s == 42 and done(reuse)) else os.path.join(args.models, name)
                plan.append((p, a, s, name, out))
    todo = [x for x in plan if not done(x[4])]
    print(f"\n[sweep] {len(plan)} runs ({len(archs)} networks x {len(seeds)} seeds x {len(protocols)} splits), "
          f"{len(plan) - len(todo)} already done")

    if not args.summary_only:
        took, t_start, failed, streak = {p: [] for p in protocols}, time.time(), [], 0
        if args.gpu_mem_fraction > 0:
            print(f"[sweep] GPU memory cap per run: {args.gpu_mem_fraction:.2f} of the card")
        for k, (p, a, s, name, out) in enumerate(todo, 1):
            n_done = sum(done(x[4]) for x in plan)
            print(f"\n[sweep {k}/{len(todo)}, overall {n_done}/{len(plan)} = {100 * n_done / len(plan):.0f}% done] "
                  f"{name}: {ARCH_TEXT.get(a, a)}, seed {s}, {PROTO_TEXT.get(p, p)} "
                  f"(epochs: up to {args.epochs}, early stop when val stops improving)...", flush=True)
            cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", root,
                   "--split", csvs[p], "--out", out, "--arch", a, "--img", str(IMG.get(a, 224)),
                   "--epochs", str(args.epochs), "--seed", str(s), "--lr", "3e-4", "--backbone-lr-mult", "0.1",
                   "--note", f"paper architecture sweep: {a}, seed {s}, {PROTO_TEXT.get(p, p)}"]
            if a in CHECKPOINTED:
                cmd.append("--grad-checkpoint")
            if args.gpu_mem_fraction > 0:
                cmd += ["--gpu-mem-fraction", str(args.gpu_mem_fraction)]
            cmd += shlex.split(args.train_args, posix=(os.name != "nt"))
            t0 = time.time()
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                failed.append(name)
                streak += 1
                if streak >= 3:
                    sys.exit(f"\n[sweep] 3 runs in a row failed ({', '.join(failed[-3:])}): stopping, this looks like a "
                             "setup problem, not one bad run. Fix the error above and run again (finished runs are kept).")
                print(f"\n[sweep] {name} FAILED (exit code {rc}; see the error above). Going on with the next run; "
                      "rerun the script later to retry it.", flush=True)
                continue
            streak = 0
            took[p].append(time.time() - t0)
            progress(k, todo, took, plan, t_start)
        if failed:
            print(f"\n[sweep] {len(failed)} run(s) failed: {', '.join(failed)}. If out of memory: close other GPU "
                  "jobs or raise GPU_MEM_FRACTION, then run again (finished runs are skipped).")

    # ---- summary
    _, group, _ = le.copy_groups(root)
    runs = []
    for p, a, s, name, out in plan:
        if not done(out):
            continue
        with open(os.path.join(out, "metrics.json")) as f:
            m = json.load(f)
        r = {"protocol": p, "arch": a, "seed": s, "name": name, "model_dir": out,
             "n_train": m["n_train"], "n_test": m["n_test"], "test_accuracy": m.get("test_accuracy"),
             "test_macro_f1": m.get("test_macro_f1"), "best_epoch": m.get("best_epoch"),
             "train_minutes": m.get("train_minutes"), "gpu_peak_gb": m.get("gpu_peak_gb")}
        r.update(le.leak_breakdown(root, csvs[p], out, group) or {})
        r.update(le.photo_group_ci(root, csvs[p], out, group))
        runs.append(r)
        dst = os.path.join(args.results, "runs", name)
        os.makedirs(dst, exist_ok=True)
        for fn in ("metrics.json", "test_report.txt", "test_predictions.csv", "test_groups.csv", "history.csv"):
            if os.path.exists(os.path.join(out, fn)):
                shutil.copy2(os.path.join(out, fn), os.path.join(dst, fn))

    def cell(p, a):
        return [r for r in runs if r["protocol"] == p and r["arch"] == a]

    L = ["# Architecture x seed sweep: is the leak gap one network's quirk?", "",
         f"One recipe for every run: AdamW, lr 3e-4 (new last layer) / 3e-5 (pretrained body), up to {args.epochs} "
         "epochs, early stop on val macro F1, 7 classes, single network, no TTA. 224 px (InceptionResNetV2: 299 px).",
         "Cells: mean ± SD over seeds (min-max). Per-run 95% intervals (bootstrap over test photos) are in "
         "`sweep.json`.", "", "## Test accuracy", "",
         "| Network | " + " | ".join(PROTO_TEXT.get(p, p) for p in protocols) + " | Seeds |",
         "|---|" + "---|" * len(protocols) + "---|"]
    for a in archs:
        n = max((len(cell(p, a)) for p in protocols), default=0)
        L.append(f"| {ARCH_TEXT.get(a, a)} | " + " | ".join(fmt_pct([r["test_accuracy"] for r in cell(p, a)])
                                                       for p in protocols) + f" | {n} |")
    L += ["", "## Test macro F1", "", "| Network | " + " | ".join(PROTO_TEXT.get(p, p) for p in protocols) + " |",
          "|---|" + "---|" * len(protocols)]
    for a in archs:
        cells = []
        for p in protocols:
            xs = [r["test_macro_f1"] for r in cell(p, a)]
            cells.append("-" if not xs else f"{statistics.mean(xs):.3f}" +
                         (f" ± {statistics.stdev(xs):.3f}" if len(xs) > 1 else ""))
        L.append(f"| {ARCH_TEXT.get(a, a)} | " + " | ".join(cells) + " |")

    gaps = {}
    if "rel_shipped" in protocols and "rel_v1" in protocols:
        L += ["", "## Leak gap: released folders minus regrouped by photo (same network, same seed)", "",
              "| Network | Gap per seed (points) | Mean gap | Smallest gap |", "|---|---|---|---|"]
        for a in archs:
            sh = {r["seed"]: r["test_accuracy"] for r in cell("rel_shipped", a)}
            v1 = {r["seed"]: r["test_accuracy"] for r in cell("rel_v1", a)}
            g = {s: 100 * (sh[s] - v1[s]) for s in seeds if s in sh and s in v1}
            gaps[a] = g
            if g:
                L.append(f"| {ARCH_TEXT.get(a, a)} | " + ", ".join(f"s{s}: {v:+.1f}" for s, v in g.items()) +
                         f" | **{statistics.mean(g.values()):+.1f}** | {min(g.values()):+.1f} |")
        allg = [v for g in gaps.values() for v in g.values()]
        if allg:
            L += ["", f"Over all {len(allg)} network x seed pairs: gap {min(allg):+.1f} to {max(allg):+.1f} points "
                  f"(mean {statistics.mean(allg):+.1f})."]
    if "honest" in protocols:
        hs = [(a, statistics.mean([r["test_accuracy"] for r in cell("honest", a)])) for a in archs if cell("honest", a)]
        sds = [statistics.stdev([r["test_accuracy"] for r in cell("honest", a)]) for a in archs
               if len(cell("honest", a)) > 1]
        if hs:
            L += ["", "## Honest split (74 test photos)", "",
                  "Mean accuracy per network: " + ", ".join(f"{ARCH_TEXT.get(a, a).split(' (')[0]} {100 * v:.1f}%"
                                                            for a, v in hs) + "."]
            if sds:
                L.append(f"Seed-to-seed SD within one network: {100 * min(sds):.1f}-{100 * max(sds):.1f} points, "
                         "which is the noise floor for any comparison of networks on this test set.")
    L += ["", "## Runs", "", "| Run | Train / test images | Test photos | Accuracy (95% CI) | Macro F1 | "
          "Test images with a copy in training | Best epoch | Minutes | GPU peak (GB) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        ci = r.get("test_accuracy_ci95") or [None, None]
        ci_s = f" ({100 * ci[0]:.0f}-{100 * ci[1]:.0f})" if ci[0] is not None else ""
        L.append(f"| {r['name']} | {r['n_train']} / {r['n_test']} | {r.get('test_photo_groups', '-')} | "
                 f"{100 * r['test_accuracy']:.1f}%{ci_s} | {r['test_macro_f1']:.3f} | "
                 f"{r.get('test_with_copy_in_train', '-')} of {r['n_test']} | {r.get('best_epoch', '-')} | "
                 f"{r.get('train_minutes') or '-'} | {r.get('gpu_peak_gb') or '-'} |")
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, "sweep_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.results, "sweep.json"), "w") as f:
        json.dump({"archs": archs, "seeds": seeds, "protocols": protocols, "runs": runs,
                   "gaps": {a: {str(s): round(v, 2) for s, v in g.items()} for a, g in gaps.items()}}, f, indent=2)
    print("\n".join(L))
    print(f"\nSaved {args.results}/sweep_table.md and sweep.json")


if __name__ == "__main__":
    main()
