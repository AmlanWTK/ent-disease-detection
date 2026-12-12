"""
kaggle_oral_audit.py - Copy audit of the Kaggle "Oral Diseases" dataset (salmansajid05/oral-diseases, version 3), the
first dataset of paper option 1. Images stay local (licence "Unknown" on Kaggle); only counts, file names and
statistics are written.

The six-class set used in published work (e.g. arXiv 2509.23100: 80/20 split of about 11,650 images) is:
  caries, mouth ulcer, tooth discoloration   the AUGMENTED folders (about ten Keras copies per photograph), and
  gingivitis, calculus, hypodontia           single folders (augmentation status unknown)
The release also ships the ORIGINAL photographs of the first three classes.

  A. Tracing: each augmented image is matched to its original photograph (same class) with the detectors of
     scripts/copy_benchmark.py: flip/rotation-invariant dHash, DINOv2-small top-10 candidates verified by SIFT/RANSAC
     (>= 15 inliers, the MOD operating point).
  B. Grouping: all images of the six-class set are joined into copy groups (union-find) by
       identical files, invariant dHash <= 6, and verified SIFT pairs (>= 15 inliers) among each image's 5 most
       similar images of the same class with cosine >= 0.80,
     and, in A's classes, by a shared traced original.
  C. Consequence: share of test images, in random 80/20 splits stratified by class (5 seeds), that have a member of
     their copy group in training; and the number of independent groups behind the ~11,650 images.

Writes results/paper/kaggle_oral/audit.md, audit.json, groups.csv (file, class, group). No images.
Usage (repo root):  python scripts/kaggle_oral_audit.py [--workers 6]
"""

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import copy_benchmark as cb  # noqa: E402
import make_group_split as mgs  # noqa: E402

ROOT = os.path.join(REPO, "data", "external", "kaggle_oral_diseases", "datasets", "salmansajid05", "oral-diseases",
                    "versions", "3")
OUT = os.path.join(REPO, "results", "paper", "kaggle_oral")
SIX = {  # class: (folder used in published work, folder of originals or None)
    "Caries": ("Data caries/Data caries/caries augmented data set/preview",
               "Data caries/Data caries/caries orignal data set/done"),
    "Mouth Ulcer": ("Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview",
                    "Mouth Ulcer/Mouth Ulcer/ulcer original dataset/ulcer original dataset"),
    "Tooth Discoloration": ("Tooth Discoloration/Tooth Discoloration /Tooth_discoloration_augmented_dataser/preview",
                            "Tooth Discoloration/Tooth Discoloration /tooth discoloration original dataset/"
                            "tooth discoloration original dataset"),
    "Gingivitis": ("Gingivitis/Gingivitis", None),
    "Calculus": ("Calculus/Calculus", None),
    "Hypodontia": ("hypodontia/hypodontia", None),
}
EXT = (".jpg", ".jpeg", ".png")
SIFT_MIN, HASH_MAX, COS_MIN, NN = 15, 6, 0.80, 5


def files(folder):
    d = os.path.join(ROOT, folder)
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(EXT))


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


_FEATS = None


def _init(paths):
    global _FEATS
    _FEATS = {}
    _FEATS["paths"] = paths


def _feat(i):
    f = _FEATS.get(i)
    if f is None:
        im = cb.open_rgb(_FEATS["paths"][i])
        f = (cb._sift_feats(im), cb._sift_feats(cb.ImageOps.mirror(im)))
        if len(_FEATS) < 4000:
            _FEATS[i] = f
    return f


def _pair_job(pairs):
    out = []
    for a, b in pairs:
        fa = _feat(a)[0]
        fb = _feat(b)
        out.append((a, b, max(cb._inliers(fa, fb[0]), cb._inliers(fa, fb[1]))))
    return out


def sift_pairs(paths, pairs, workers):
    pairs = sorted(set((min(a, b), max(a, b)) for a, b in pairs if a != b))
    chunks = [pairs[i:i + 200] for i in range(0, len(pairs), 200)]
    res = []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(paths,)) as ex:
        for r in ex.map(_pair_job, chunks):
            res += r
    return res


def main():
    global SIFT_MIN, HASH_MAX
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit", type=int, default=0, help="Images per folder (quick check)")
    ap.add_argument("--sift-min", type=int, default=SIFT_MIN, help="SIFT inliers for a copy link")
    ap.add_argument("--hash-max", type=int, default=HASH_MAX, help="Invariant dHash distance for a copy link")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    SIFT_MIN, HASH_MAX = args.sift_min, args.hash_max
    t0 = time.time()

    items, origs = [], []      # items: the six-class set; origs: originals of A's classes
    for c, (used, orig) in SIX.items():
        fs = files(used)[:args.limit or None]
        items += [{"path": p, "class": c} for p in fs]
        if orig:
            origs += [{"path": p, "class": c} for p in files(orig)[:args.limit or None]]
    n, m = len(items), len(origs)
    print(f"[kaggle] six-class set: {n} images {dict(Counter(i['class'] for i in items))}; originals: {m}")
    allp = [x["path"] for x in items] + [x["path"] for x in origs]
    cls = np.array([x["class"] for x in items] + [x["class"] for x in origs])

    # hashes, md5, embeddings for everything
    md5 = [mgs.md5_of(p) for p in allp]
    ims_h = []
    for p in allp:
        ims_h.append(mgs.dihedral_dhashes(cb.open_rgb(p), cb.CROP))
    H = np.array(ims_h, dtype=np.uint64)                    # (n+m) x 8
    from released_mod import Embedder
    emb = Embedder("dinov2_small")
    E = np.concatenate([emb([cb.open_rgb(p) for p in allp[i:i + 128]]) for i in range(0, len(allp), 128)])
    print(f"[kaggle] hashes and embeddings done ({emb.device}, {(time.time() - t0) / 60:.1f} min)")

    # ---------------- A. tracing augmented images to originals (same class)
    trace = {}
    pairs_a = []
    oi = np.arange(n, n + m)
    for c, (used, orig) in SIX.items():
        if not orig:
            continue
        q = [i for i in range(n) if cls[i] == c]
        o = oi[cls[oi] == c]
        if not len(q) or not len(o):
            continue
        sim = E[q] @ E[o].T
        top = np.argsort(-sim, axis=1)[:, :10]
        for qi, i in enumerate(q):
            d = mgs.popcount64(np.uint64(H[i, 0]) ^ H[o]).min(axis=1)
            trace[i] = {"hash_best": int(o[d.argmin()]), "hash_dist": int(d.min()),
                        "emb_best": int(o[top[qi, 0]]), "cands": [int(o[j]) for j in top[qi]]}
            pairs_a += [(i, int(o[j])) for j in top[qi]]
    print(f"[kaggle] A: SIFT on {len(pairs_a)} augmented-original pairs...")
    sa = defaultdict(dict)
    for a, b, k in sift_pairs(allp, pairs_a, args.workers):
        sa[a][b] = k
        sa[b][a] = k
    for i, t in trace.items():
        best = max(t["cands"], key=lambda j: sa[i].get(j, 0))
        t["sift_best"], t["sift_inliers"] = best, sa[i].get(best, 0)
    print(f"[kaggle] A done ({(time.time() - t0) / 60:.1f} min)")

    # ---------------- B. copy groups over the six-class set
    uf = UF(n + m)
    by_md5 = defaultdict(list)
    for i in range(n):
        by_md5[md5[i]].append(i)
    n_md5 = sum(len(v) - 1 for v in by_md5.values() if len(v) > 1)
    for v in by_md5.values():
        for j in v[1:]:
            uf.union(v[0], j)
    n_hash = 0
    for c in SIX:
        idx = np.array([i for i in range(n) if cls[i] == c])
        for k, i in enumerate(idx):
            d = mgs.popcount64(np.uint64(H[i, 0]) ^ H[idx[k + 1:]]).min(axis=1) if k + 1 < len(idx) else np.array([])
            for j in idx[k + 1:][d <= HASH_MAX]:
                uf.union(int(i), int(j))
                n_hash += 1
    pairs_b = []
    for c in SIX:
        idx = np.array([i for i in range(n) if cls[i] == c])
        for s in range(0, len(idx), 1024):
            blk = idx[s:s + 1024]
            sim = E[blk] @ E[idx].T
            sim[np.arange(len(blk)), np.arange(s, s + len(blk))] = -1
            nn = np.argsort(-sim, axis=1)[:, :NN]
            for r, i in enumerate(blk):
                pairs_b += [(int(i), int(idx[j])) for j in nn[r] if sim[r, j] >= COS_MIN]
    print(f"[kaggle] B: SIFT on {len(set((min(a, b), max(a, b)) for a, b in pairs_b))} neighbour pairs...")
    n_sift = 0
    for a, b, k in sift_pairs(allp, pairs_b, args.workers):
        if k >= SIFT_MIN:
            uf.union(a, b)
            n_sift += 1
    n_trace = 0
    for i, t in trace.items():                      # join through the traced original
        if t["sift_inliers"] >= SIFT_MIN or t["hash_dist"] <= HASH_MAX:
            j = t["sift_best"] if t["sift_inliers"] >= SIFT_MIN else t["hash_best"]
            uf.union(i, j)
            n_trace += 1
    # cross-class: each image's most similar image of ANOTHER class, verified (counted, never merged)
    pairs_x = []
    for s0 in range(0, n, 1024):
        sim = E[s0:s0 + 1024] @ E[:n].T
        sim[cls[s0:s0 + 1024][:, None] == cls[None, :n]] = -1
        j = sim.argmax(axis=1)
        pairs_x += [(s0 + r, int(j[r])) for r in range(len(j)) if sim[r, j[r]] >= COS_MIN]
    xres = sift_pairs(allp, pairs_x, args.workers)
    xlinks = [(a, b, k) for a, b, k in xres if k >= SIFT_MIN]
    xhash = sum(int(mgs.popcount64(np.uint64(H[a, 0]) ^ H[b]).min()) <= HASH_MAX for a, b in set(
        (min(a, b), max(a, b)) for a, b in pairs_x))
    xclass = Counter(tuple(sorted((cls[a], cls[b]))) for a, b, _ in xlinks)
    x_images = len({i for a, b, _ in xlinks for i in (a, b)})
    grp = np.array([uf.find(i) for i in range(n)])
    print(f"[kaggle] B done ({(time.time() - t0) / 60:.1f} min)")

    # ---------------- C. random 80/20 splits
    leak = []
    for seed in range(5):
        rng = random.Random(seed)
        test = np.zeros(n, bool)
        for c in SIX:
            idx = [i for i in range(n) if cls[i] == c]
            rng.shuffle(idx)
            test[idx[:round(0.2 * len(idx))]] = True
        train_groups = set(grp[~test])
        leak.append(float(np.mean([g in train_groups for g in grp[test]])))

    # ---------------- report
    lines = ["# Copy audit: Kaggle \"Oral Diseases\" (salmansajid05/oral-diseases, version 3)", "",
             f"Six-class set as used in published work: {n} images; originals shipped for three classes: {m}.", "",
             "## A. Augmented images traced to an original photograph (same class)", "",
             "| Class | Augmented images | Originals | Traced by invariant dHash (<= 6) | Traced by embedding + SIFT "
             "(>= 15 inliers) | Traced by either | Augmented images per traced original (median) |",
             "|---|---|---|---|---|---|---|"]
    resA = {}
    for c, (used, orig) in SIX.items():
        if not orig:
            continue
        q = [i for i in trace if cls[i] == c]
        if not q:
            continue
        h = [trace[i]["hash_dist"] <= HASH_MAX for i in q]
        s = [trace[i]["sift_inliers"] >= SIFT_MIN for i in q]
        e = [a or b for a, b in zip(h, s)]
        src = Counter(trace[i]["sift_best"] if trace[i]["sift_inliers"] >= SIFT_MIN else trace[i]["hash_best"]
                      for i, ok in zip(q, e) if ok)
        n_orig = int((cls[n:] == c).sum())
        resA[c] = {"augmented": len(q), "originals": n_orig, "hash": sum(h), "sift": sum(s), "either": sum(e),
                   "originals_used": len(src), "median_per_original": float(np.median(list(src.values()))) if src else 0}
        lines.append(f"| {c} | {len(q)} | {n_orig} | {sum(h)} ({100 * np.mean(h):.0f}%) | {sum(s)} "
                     f"({100 * np.mean(s):.0f}%) | {sum(e)} ({100 * np.mean(e):.0f}%) | "
                     f"{resA[c]['median_per_original']:.0f} (from {len(src)} originals) |")
    sizes = Counter(grp)
    multi = sum(v for v in sizes.values() if v > 1)
    lines += ["", "## B. Copy groups in the six-class set", "",
              f"Links: {n_md5} identical files, {n_hash} invariant-hash pairs (<= {HASH_MAX}), {n_sift} SIFT-verified "
              f"neighbour pairs (cosine >= {COS_MIN}, >= {SIFT_MIN} inliers), {n_trace} links through a traced original.",
              "", "| Class | Images | Copy groups | Images in a group of 2 or more | Largest group |",
              "|---|---|---|---|---|"]
    resB = {}
    for c in SIX:
        idx = [i for i in range(n) if cls[i] == c]
        g = Counter(grp[idx])
        inmulti = sum(sizes[k] > 1 for k in grp[idx])
        resB[c] = {"images": len(idx), "groups": len(g), "in_multi": int(inmulti), "largest": max(g.values())}
        lines.append(f"| {c} | {len(idx)} | {len(g)} | {inmulti} ({100 * inmulti / len(idx):.0f}%) | {max(g.values())} |")
    lines.append(f"| All | {n} | {len(sizes)} | {multi} ({100 * multi / n:.0f}%) | {max(sizes.values())} |")
    lines += ["", "## D. The same photograph under two labels", "",
              f"Each image's most similar image of another class (cosine >= {COS_MIN}), verified: {len(xlinks)} "
              f"distinct pairs with >= {SIFT_MIN} SIFT inliers ({xhash} pairs within invariant dHash {HASH_MAX}), "
              f"involving {x_images} images. These are counted, not merged into groups.", "",
              "| Classes | Verified pairs |", "|---|---|"] + \
             [f"| {a} / {b} | {k} |" for (a, b), k in xclass.most_common()]
    lines += ["", "## C. Random 80/20 split stratified by class (as in published work), 5 seeds", "",
              f"Test images with a member of their copy group in training: {100 * min(leak):.1f}-{100 * max(leak):.1f}% "
              f"(mean {100 * np.mean(leak):.1f}%).", "",
              f"Run time {(time.time() - t0) / 60:.0f} min."]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "audit.json"), "w") as f:
        json.dump({"n": n, "n_originals": m, "tracing": resA, "groups": resB, "n_groups": len(sizes),
                   "links": {"md5": n_md5, "hash": n_hash, "sift": n_sift, "trace": n_trace},
                   "random_split_test_leak": leak, "sift_min": SIFT_MIN, "hash_max": HASH_MAX,
                   "cross_class_pairs": len(xlinks), "cross_class_images": x_images,
                   "cross_class_by_pair": {f"{a} / {b}": k for (a, b), k in xclass.items()}}, f, indent=1)
    with open(os.path.join(args.out, "cross_class_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_a", "class_a", "file_b", "class_b", "sift_inliers"])
        for a, b, k in sorted(xlinks, key=lambda x: -x[2]):
            w.writerow([os.path.relpath(allp[a], ROOT), cls[a], os.path.relpath(allp[b], ROOT), cls[b], k])
    rel = lambda p: os.path.relpath(p, ROOT).replace("\\", "/")  # noqa: E731
    with open(os.path.join(args.out, "groups.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "class", "group", "group_size", "traced_original", "hash_dist", "sift_inliers"])
        for i in range(n):
            t = trace.get(i)
            src = "" if not t else rel(allp[t["sift_best"] if t["sift_inliers"] >= SIFT_MIN else t["hash_best"]]) \
                if (t["sift_inliers"] >= SIFT_MIN or t["hash_dist"] <= HASH_MAX) else ""
            w.writerow([rel(allp[i]), cls[i], int(grp[i]), sizes[grp[i]], src,
                        "" if not t else t["hash_dist"], "" if not t else t["sift_inliers"]])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
