"""
nn_test.py - Is the near-perfect score on the released folders memorisation of copies? (CBM benchmark item 6)

No training. Every image is embedded once with a frozen, self-supervised network (DINOv2-small by default; it never
saw MOD labels). Each test image then takes the class of its single nearest TRAINING image (cosine, 1-NN). If a
classifier that only looks up the closest training picture scores almost as high as a fine-tuned network on the
released folders, but not on the photo-level split, the released-folder score measures recognition of copies.

For each split CSV (default rel_shipped, rel_v1 and honest, as written by leak_experiment.py):
  - 1-NN accuracy with a 95% interval that resamples photographs (the CSV's group column), as in the sweep;
  - the share of test images whose nearest training image comes from the SAME photograph (its own augmented copy),
    and the 1-NN accuracy on those and on the rest;
  - the median cosine to the nearest training image;
  - the fine-tuned DINOv2-base accuracy from results/paper/sweep/sweep.json (mean of 3 seeds), for comparison.

Writes results/paper/nn_test/nn_test.md and nn_test.json. Embeddings are cached in data/mouth/nn_test/ (local only:
they are derived from MOD images). Runs on the GPU in a few minutes if one is free, else on the CPU (slower, fine).

Usage (repo root):
    python scripts/nn_test.py
    python scripts/nn_test.py --embed dinov2_small --splits rel_shipped,rel_v1
    python scripts/nn_test.py --splits rel_shipped,rel_v1c,honest_v1c --sweep results/paper/sweep_v1c/sweep.json --out results/paper/nn_test_v1c
"""

import argparse
import csv
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SPLIT_TEXT = {"rel_shipped": "Released augmented MOD, its own folders (as published)",
              "rel_v1": "Released augmented MOD, regrouped by photo",
              "honest": "Original photos, our group split v1",
              "rel_v1c": "Released augmented MOD, regrouped by split v1c",
              "honest_v1c": "Original photos, our group split v1c"}


def resolve(root, p):
    p = p.replace("\\", os.sep).replace("/", os.sep)
    if len(p) > 1 and p[1] == ":" and not os.path.exists(p):   # written on the Windows PC: map into this repo
        parts = p.replace("\\", "/").split("/")
        if "data" in parts:
            return os.path.join(REPO, *parts[parts.index("data"):])
    if os.path.isabs(p) or (len(p) > 1 and p[1] == ":"):
        return p
    return os.path.join(root, p)


def load_split(path, root):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["file"] = resolve(root, r["path"])
        r["gid"] = r.get("group") or r.get("source") or r["path"]
    return rows


def embed_all(files, arch, cache, device=None, log=print):
    """Embeddings for every file, cached by path in an .npz next to the other local data."""
    have = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        have = dict(zip(z["files"].tolist(), z["emb"]))
    todo = [f for f in files if f not in have]
    if todo:
        if arch == "fake":                       # tests only: features from the file name, no model
            new = []
            for f in todo:
                rng = np.random.default_rng(abs(hash(os.path.basename(f).split("_")[0])) % 2**32)
                v = rng.normal(size=32) + np.random.default_rng(abs(hash(f)) % 2**32).normal(scale=0.2, size=32)
                new.append(v / np.linalg.norm(v))
            new = np.array(new, np.float32)
        else:
            from released_mod import Embedder, open_rgb
            e = Embedder(arch, device=device)
            log(f"[nn] embedding {len(todo)} images with {arch} on {e.device}")
            new = []
            for i in range(0, len(todo), 256):
                new.append(e([open_rgb(f) for f in todo[i:i + 256]]))
                log(f"[nn]   {min(i + 256, len(todo))}/{len(todo)}")
            new = np.concatenate(new)
        have.update(zip(todo, new))
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        keys = sorted(have)
        np.savez(cache, files=np.array(keys), emb=np.stack([have[k] for k in keys]).astype(np.float32))
    return {f: have[f] for f in files}


def group_boot(correct, groups, n_boot=2000, seed=0):
    """95% interval of accuracy resampling whole photographs (groups) with replacement."""
    ug = sorted(set(groups))
    idx = {g: [] for g in ug}
    for i, g in enumerate(groups):
        idx[g].append(i)
    s = np.array([sum(correct[i] for i in idx[g]) for g in ug], float)
    n = np.array([len(idx[g]) for g in ug], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    acc = s[pick].sum(1) / n[pick].sum(1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def nn_eval(rows, emb):
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not test:
        return None
    Xtr = np.stack([emb[r["file"]] for r in train]).astype(np.float64)
    Xte = np.stack([emb[r["file"]] for r in test]).astype(np.float64)
    out = {"n_train": len(train), "n_test": len(test), "test_photos": len({r["gid"] for r in test})}
    nn, best = [], []
    for i in range(0, len(test), 1024):
        with np.errstate(all="ignore"):          # spurious warnings from numpy 2.0 + Apple Accelerate
            S = Xte[i:i + 1024] @ Xtr.T
        nn.append(S.argmax(1))
        best.append(S.max(1))
    nn, best = np.concatenate(nn), np.concatenate(best)
    correct = np.array([train[j]["class"] == t["class"] for j, t in zip(nn, test)])
    same = np.array([train[j]["gid"] == t["gid"] for j, t in zip(nn, test)])
    groups = [t["gid"] for t in test]
    lo, hi = group_boot(correct.astype(float), groups)
    train_groups = {r["gid"] for r in train}
    copy_in_train = np.array([t["gid"] in train_groups for t in test])
    acc = lambda m: round(float(correct[m].mean()), 4) if m.any() else None  # noqa: E731
    out.update({"acc": round(float(correct.mean()), 4), "ci": [round(lo, 4), round(hi, 4)],
                "with_copy_in_train": int(copy_in_train.sum()),
                "nn_is_own_photo": int(same.sum()), "share_nn_is_own_photo": round(float(same.mean()), 4),
                "acc_when_nn_is_own_photo": acc(same), "acc_when_nn_is_other_photo": acc(~same),
                "median_best_cosine": round(float(np.median(best)), 4)})
    return out


def finetuned(sweep_json, split, arch="dinov2_base"):
    if not os.path.exists(sweep_json):
        return None
    with open(sweep_json, encoding="utf-8") as f:
        runs = json.load(f)
    runs = runs.get("runs", runs) if isinstance(runs, dict) else runs
    accs = [r["test_accuracy"] for r in runs if isinstance(r, dict) and r.get("protocol") == split
            and r.get("arch") == arch and r.get("test_accuracy") is not None]
    return (round(statistics.mean(accs), 4), len(accs)) if accs else None


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"), help="Root for relative paths (honest)")
    ap.add_argument("--work", default=os.path.join("data", "mouth", "leak_experiment"),
                    help="Where leak_experiment.py wrote the split CSVs")
    ap.add_argument("--splits", default="rel_shipped,rel_v1,honest")
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn", "fake"])
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--cache", default=os.path.join("data", "mouth", "nn_test"))
    ap.add_argument("--sweep", default=os.path.join("results", "paper", "sweep", "sweep.json"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "nn_test"))
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    splits = {}
    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        p = os.path.join(args.work, f"{s}.csv")
        if os.path.exists(p):
            splits[s] = load_split(p, root)
        else:
            print(f"[nn] no {p}: skipping {s}")
    if not splits:
        sys.exit("[nn] no split CSVs found (run scripts/leak_experiment.py first)")

    files = sorted({r["file"] for rows in splits.values() for r in rows if r["split"] in ("train", "test")})
    missing = [f for f in files if not os.path.exists(f)]
    if missing and args.embed != "fake":
        sys.exit(f"[nn] {len(missing)} image files not found, e.g. {missing[0]}")
    emb = embed_all(files, args.embed, os.path.join(args.cache, f"emb_{args.embed}.npz"), args.device)

    res = {}
    for s, rows in splits.items():
        r = nn_eval(rows, emb)
        if r is None:
            continue
        ft = finetuned(args.sweep, s)
        r["finetuned_dinov2_base"] = ft[0] if ft else None
        r["finetuned_seeds"] = ft[1] if ft else 0
        res[s] = r
        print(f"[nn] {s}: 1-NN {pct(r['acc'])} (95% CI {pct(r['ci'][0])}-{pct(r['ci'][1])}); nearest training "
              f"image is the same photo for {pct(r['share_nn_is_own_photo'])} of test images")

    L = ["# Nearest-neighbour test: does a lookup of the closest training image explain the score?", "",
         f"Frozen {args.embed} embeddings (no training, no MOD labels used to learn features); each test image takes the "
         "class of its most similar training image (cosine). Intervals resample photographs. 'Own photo' = the nearest "
         "training image is an augmented copy of the same original photograph.", "",
         "| Split | Train / test images | Test photos | 1-NN accuracy (95% CI) | Fine-tuned DINOv2-base (mean of seeds) "
         "| Test images with a copy in training | Nearest is own photo | 1-NN acc. when nearest is own photo / other "
         "| Median best cosine |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s, r in res.items():
        L.append(f"| {SPLIT_TEXT.get(s, s)} | {r['n_train']} / {r['n_test']} | {r['test_photos']} | "
                 f"{pct(r['acc'])} ({100 * r['ci'][0]:.0f}-{100 * r['ci'][1]:.0f}) | "
                 f"{pct(r['finetuned_dinov2_base'])}{' (' + str(r['finetuned_seeds']) + ')' if r['finetuned_seeds'] else ''} | "
                 f"{r['with_copy_in_train']} of {r['n_test']} | {pct(r['share_nn_is_own_photo'])} | "
                 f"{pct(r['acc_when_nn_is_own_photo'])} / {pct(r['acc_when_nn_is_other_photo'])} | "
                 f"{r['median_best_cosine']:.3f} |")
    regrouped = next((k for k in ("rel_v1c", "rel_v1") if k in res), None)
    if "rel_shipped" in res and regrouped:
        a, b = res["rel_shipped"], res[regrouped]
        L += ["", f"Gap (released folders minus regrouped by photo): 1-NN {100 * (a['acc'] - b['acc']):.1f} points"
              + (f"; fine-tuned DINOv2-base {100 * (a['finetuned_dinov2_base'] - b['finetuned_dinov2_base']):.1f} points"
                 if a["finetuned_dinov2_base"] and b["finetuned_dinov2_base"] else "") + "."]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "nn_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.out, "nn_test.json"), "w", encoding="utf-8") as f:
        json.dump({"embed": args.embed, "results": res}, f, indent=2)
    print(f"[nn] wrote {os.path.join(args.out, 'nn_test.md')}")


if __name__ == "__main__":
    main()
