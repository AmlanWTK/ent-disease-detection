"""
copy_benchmark.py - Which copy detector finds which kind of copy? (paper option 3: a benchmark of copy detection)

Queries (each with a known source photograph among the 501 original MOD photographs):
  planted   every original photograph edited with each of the edits in EDITS (the MOD release's own operations, the
            dataset authors' Keras recipe, and common edits the release did not use)
  released  the images of the released augmented MOD whose source is known from the file name: their name stem is
            shared with a released image that was matched to an original (release/released_mod_to_photo.csv)

Detectors, each giving a score for a (query, original photograph) pair:
  md5         identical file bytes (planted copies are re-encoded, so this is the "exact duplicate" check)
  dhash       difference hash of the central 80%, as stored (no flips or rotations)
  dhash_inv   the same, best of the 8 flips and 90-degree rotations of the original (the hash used for split v1)
  phash_inv   DCT perceptual hash, best of 8 orientations
  embed       DINOv2-small cosine, best of 8 orientations of the original
  embed_sift  the embedding's top-K originals re-ranked by SIFT + RANSAC affine inliers (photo and mirror), the
              verification used for split v1c

For each detector: a match threshold set on photographs known to be different (each original against the originals
of OTHER copy groups of split v1c: the threshold that at most 0.5% of them reach), then, per kind of copy,
  found   share of queries whose top-ranked original is the true source (or a photograph of its copy group) AND
          whose score reaches the threshold
  top-1   share whose top-ranked original is the true source, whatever the score (retrieval only)
The operating points used in the paper (hash distance <= 6, 15 SIFT inliers) are reported beside the calibrated ones.

Writes results/paper/copy_benchmark/: copy_benchmark.md, copy_benchmark.json, scores.csv.gz (one row per query).
No images are written. The embedding uses the GPU if there is one; SIFT runs on the CPU (--workers processes).

Usage (repo root):
    python scripts/copy_benchmark.py                      # full run (PC)
    python scripts/copy_benchmark.py --limit 30 --sift-k 5  # quick check on 30 photographs
"""

import argparse
import csv
import gzip
import io
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_group_split as mgs  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter, ImageOps  # noqa: E402

MOD = os.path.join(REPO, "data", "mouth", "mod")
RELEASED = os.path.join(REPO, "data", "mouth", "mod_released")
SPLIT = os.path.join(MOD, "split_v1c", "split.csv")
MAP = os.path.join(REPO, "release", "released_mod_to_photo.csv")
OUT = os.path.join(REPO, "results", "paper", "copy_benchmark")
CROP = 0.8
NULL_Q = 99.5            # threshold: percentile of the best score against photographs of other copy groups
BIC = Image.Resampling.BICUBIC

EDITS = {
    # the MOD release's operations (Keras-style augmentation, one at a time)
    "mirror": ("release", lambda im, r: ImageOps.mirror(im)),
    "vertical flip": ("release", lambda im, r: ImageOps.flip(im)),
    "rotate 90": ("release", lambda im, r: im.transpose(Image.Transpose.ROTATE_90)),
    "rotate 180": ("release", lambda im, r: im.transpose(Image.Transpose.ROTATE_180)),
    "rotate +-20": ("release", lambda im, r: im.rotate(r.choice([-20, 20]), resample=BIC)),
    "shear 0.2": ("release", lambda im, r: affine(im, shear=0.2)),
    "zoom 20%": ("release", lambda im, r: zoom(im, 0.8)),
    "shift 10%": ("release", lambda im, r: affine(im, tx=0.1, ty=0.1)),
    # the dataset authors' training recipe: all of it at once, random within its ranges
    "Keras recipe (random)": ("compound", lambda im, r: keras_random(im, r)),
    "mirror + rotate 20 + shear + zoom": ("compound",
                                          lambda im, r: zoom(affine(ImageOps.mirror(im).rotate(20, resample=BIC),
                                                                    shear=0.2), 0.85)),
    # common edits the release did not use
    "crop 30%": ("other", lambda im, r: crop_keep(im, 0.7)),
    "brightness +30%": ("other", lambda im, r: ImageEnhance.Brightness(im).enhance(1.3)),
    "colour jitter": ("other", lambda im, r: ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(1.25)).enhance(0.7)),
    "blur": ("other", lambda im, r: im.filter(ImageFilter.GaussianBlur(2))),
    "JPEG q30": ("other", lambda im, r: jpeg(im, 30)),
    "half size": ("other", lambda im, r: im.resize((max(1, im.width // 2), max(1, im.height // 2)), BIC)),
    "grayscale": ("other", lambda im, r: ImageOps.grayscale(im).convert("RGB")),
}


def affine(im, shear=0.0, tx=0.0, ty=0.0):
    w, h = im.size
    return im.transform((w, h), Image.Transform.AFFINE, (1, shear, -shear * h / 2 + tx * w, 0, 1, ty * h), resample=BIC)


def zoom(im, keep):
    w, h = im.size
    dx, dy = int((1 - keep) / 2 * w), int((1 - keep) / 2 * h)
    return im.crop((dx, dy, w - dx, h - dy)).resize((w, h), BIC)


def crop_keep(im, keep):
    w, h = im.size
    return im.crop((0, 0, int(keep * w), int(keep * h)))


def jpeg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def keras_random(im, r):
    """rotation 25, shifts 0.1, shear 0.2, zoom 0.2, horizontal flip, brightness 0.5-1.0 (Rashid et al.)."""
    x = ImageOps.mirror(im) if r.random() < 0.5 else im
    x = x.rotate(r.uniform(-25, 25), resample=BIC)
    x = affine(x, shear=r.uniform(-0.2, 0.2), tx=r.uniform(-0.1, 0.1), ty=r.uniform(-0.1, 0.1))
    z = r.uniform(0.8, 1.2)
    x = zoom(x, 1 / z) if z > 1 else x.resize((max(1, int(x.width * z)), max(1, int(x.height * z))), BIC).resize(x.size, BIC)
    return ImageEnhance.Brightness(x).enhance(r.uniform(0.5, 1.0))


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def dihedral(im):
    out = []
    for flip in (False, True):
        b = ImageOps.mirror(im) if flip else im
        out += [b] + [b.transpose(t) for t in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                                               Image.Transpose.ROTATE_270)]
    return out


def phash(im, crop=CROP):
    w, h = im.size
    dx, dy = int((1 - crop) / 2 * w), int((1 - crop) / 2 * h)
    g = np.asarray(im.crop((dx, dy, w - dx, h - dy)).convert("L").resize((32, 32), BIC), dtype=np.float64)
    from scipy.fft import dctn
    d = dctn(g, norm="ortho")[:8, :8].ravel()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount(a):
    return mgs.popcount64(a)


# ------------------------------------------------------------------ SIFT (worker processes)

_SIFT = None


def _sift_feats(im):
    import cv2
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=1500)
    a = np.asarray(im.convert("L"))
    s = 640 / max(a.shape)
    if s < 1:
        a = cv2.resize(a, (int(a.shape[1] * s), int(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    k, d = _SIFT.detectAndCompute(a, None)
    return np.float32([p.pt for p in k]) if k else np.zeros((0, 2), np.float32), d


def _inliers(fa, fb, ratio=0.75):
    import cv2
    (pa_all, da), (pb_all, db) = fa, fb
    if da is None or db is None or len(da) < 3 or len(db) < 3:
        return 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < ratio * x[1].distance]
    if len(good) < 3:
        return 0
    pa = np.float32([pa_all[g.queryIdx] for g in good])
    pb = np.float32([pb_all[g.trainIdx] for g in good])
    _, inl = cv2.estimateAffine2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000, confidence=0.995)
    return 0 if inl is None else int(inl.sum())


_ORIG_FEATS = None
_ORIG_PATHS = None


def _init_worker(orig_paths):
    global _ORIG_FEATS, _ORIG_PATHS
    _ORIG_PATHS = orig_paths
    _ORIG_FEATS = [(_sift_feats(open_rgb(p)), _sift_feats(ImageOps.mirror(open_rgb(p)))) for p in orig_paths]


def _sift_job(args):
    """args: (query description, candidate original indices) -> inliers per candidate (best of photo / mirror)."""
    q, cands = args
    fq = _sift_feats(make_image(q, _ORIG_PATHS))
    return [max(_inliers(fq, _ORIG_FEATS[j][0]), _inliers(fq, _ORIG_FEATS[j][1])) for j in cands]


def make_image(q, orig_paths):
    """The query image: a released file, or the source photograph with its edit (seeded, so it is the same every time)."""
    if q.get("path"):
        return open_rgb(q["path"])
    return EDITS[q["edit"]][1](open_rgb(orig_paths[q["src"]]), random.Random(q["seed"]))


def to_png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N original photographs (quick check)")
    ap.add_argument("--sift-k", type=int, default=10, help="Embedding candidates re-ranked by SIFT")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn"])
    ap.add_argument("--no-released", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()

    with open(SPLIT, newline="", encoding="utf-8") as f:
        orig = list(csv.DictReader(f))
    orig.sort(key=lambda r: r["path"])
    if args.limit:
        orig = orig[:args.limit]
    for r in orig:
        r["path"] = r["path"].replace("\\", "/")
    n = len(orig)
    opath = [os.path.join(MOD, r["path"]) for r in orig]
    oidx = {r["path"]: i for i, r in enumerate(orig)}
    grp = np.array([r["group"] for r in orig])
    same_grp = grp[:, None] == grp[None, :]
    oim = [open_rgb(p) for p in opath]
    omd5 = [mgs.md5_of(p) for p in opath]
    print(f"[bench] {n} original photographs, {len(set(grp))} copy groups (split v1c)")

    # ---- queries
    queries = []      # dict(kind, edit, family, src, image | path)
    for i in range(n):
        for j, (e, (fam, _)) in enumerate(EDITS.items()):
            queries.append({"kind": "planted", "edit": e, "family": fam, "src": i, "seed": 1000 * i + j})
    if not args.no_released and os.path.exists(MAP) and os.path.isdir(RELEASED):
        with open(MAP, newline="", encoding="utf-8") as f:
            rel = list(csv.DictReader(f))
        stem_src = defaultdict(set)
        for r in rel:
            if r["original"]:
                stem_src[(r["class"], r["name_stem"])].add(r["original"].replace("\\", "/"))
        used = 0
        for r in rel:
            srcs = stem_src.get((r["class"], r["name_stem"]), set())
            srcs = {oidx[s] for s in srcs if s in oidx}
            if len(srcs) != 1:
                continue
            p = os.path.join(RELEASED, r["released"])
            if not os.path.exists(p):
                continue
            kind = "released, matched by hash" if r["method"] in ("hash", "embedding") else "released, name stem only"
            queries.append({"kind": "released", "edit": kind, "family": "released", "src": srcs.pop(), "path": p})
            used += 1
        print(f"[bench] released images with a known source: {used}")
    nq = len(queries)
    print(f"[bench] {nq} queries")

    # ---- hashes and md5
    oh_inv = np.array([mgs.dihedral_dhashes(im, CROP) for im in oim], dtype=np.uint64)          # n x 8
    oph_inv = np.array([[phash(v) for v in dihedral(im)] for im in oim], dtype=np.uint64)       # n x 8

    def qimage(q):
        return make_image(q, opath)

    S = {k: np.zeros((nq, n), np.float32) for k in ("md5", "dhash", "dhash_inv", "phash_inv", "embed")}
    for qi, q in enumerate(queries):
        im = qimage(q)
        if q.get("path"):
            md = mgs.md5_of(q["path"])
        else:
            b = io.BytesIO()
            im.save(b, "JPEG", quality=95)
            import hashlib
            md = hashlib.md5(b.getvalue()).hexdigest()
        S["md5"][qi] = [1.0 if md == m else 0.0 for m in omd5]
        h = np.uint64(mgs.dihedral_dhashes(im, CROP)[0])
        S["dhash"][qi] = -popcount(h ^ oh_inv[:, 0]).astype(np.float32)                    # higher = closer
        S["dhash_inv"][qi] = -popcount(h ^ oh_inv).min(axis=1).astype(np.float32)
        S["phash_inv"][qi] = -popcount(np.uint64(phash(im)) ^ oph_inv).min(axis=1).astype(np.float32)
    print(f"[bench] hashes done ({(time.time() - t0) / 60:.1f} min)")

    # ---- embeddings
    from released_mod import Embedder
    emb = Embedder(args.embed)
    oe = emb([v for im in oim for v in dihedral(im)]).reshape(n, 8, -1)
    qe = np.concatenate([emb([qimage(q) for q in queries[i:i + 256]]) for i in range(0, nq, 256)])
    S["embed"] = np.einsum("qd,jkd->qjk", qe, oe).max(axis=2).astype(np.float32)
    # null for every detector: each original (as is) against originals of other copy groups
    null_scores = {}
    o_as_q = {"md5": np.eye(n, dtype=np.float32),
              "dhash": -popcount(oh_inv[:, 0][:, None] ^ oh_inv[None, :, 0]).astype(np.float32),
              "dhash_inv": -popcount(oh_inv[:, 0][:, None, None] ^ oh_inv[None, :, :]).min(axis=2).astype(np.float32),
              "phash_inv": -popcount(oph_inv[:, 0][:, None, None] ^ oph_inv[None, :, :]).min(axis=2).astype(np.float32),
              "embed": np.einsum("id,jkd->ijk", oe[:, 0], oe).max(axis=2)}
    for k, m in o_as_q.items():
        m = m.copy()
        m[same_grp] = -np.inf
        null_scores[k] = m.max(axis=1)
    print(f"[bench] embeddings done ({emb.device}, {(time.time() - t0) / 60:.1f} min)")

    # ---- SIFT re-ranking of the embedding's top-K (queries) and of each original's top-K other-group neighbours (null)
    K = min(args.sift_k, n - 1)
    q_cands = np.argsort(-S["embed"], axis=1)[:, :K]
    o_sim = o_as_q["embed"].copy()
    o_sim[same_grp] = -np.inf
    o_cands = np.argsort(-o_sim, axis=1)[:, :K]
    jobs = [(q, q_cands[qi].tolist()) for qi, q in enumerate(queries)] + \
           [({"path": opath[i]}, o_cands[i].tolist()) for i in range(n)]
    print(f"[bench] SIFT: {len(jobs)} images x {K} candidates on {args.workers} processes...")
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(opath,)) as ex:
        res = list(ex.map(_sift_job, jobs, chunksize=16))
    S["embed_sift"] = np.full((nq, n), -1.0, np.float32)
    for qi in range(nq):
        S["embed_sift"][qi, q_cands[qi]] = res[qi]
    null_scores["embed_sift"] = np.array([max(res[nq + i]) if res[nq + i] else 0 for i in range(n)], np.float32)
    print(f"[bench] SIFT done ({(time.time() - t0) / 60:.1f} min)")

    # ---- evaluate
    det_text = {"md5": "Identical file (MD5)", "dhash": "dHash, as stored", "dhash_inv": "dHash, flip/rotation-invariant",
                "phash_inv": "pHash, flip/rotation-invariant", "embed": "DINOv2-small embedding",
                "embed_sift": f"Embedding top-{K} + SIFT/RANSAC"}
    fixed = {"dhash": -6, "dhash_inv": -6, "phash_inv": -10, "embed_sift": 15, "md5": 1}
    thr = {k: float(np.percentile(v[np.isfinite(v)], NULL_Q)) for k, v in null_scores.items()}
    thr["md5"] = 1.0
    src = np.array([q["src"] for q in queries])
    keyset = defaultdict(list)
    for qi, q in enumerate(queries):
        keyset[(q["family"], q["edit"])].append(qi)
    summary = defaultdict(dict)
    for k in S:
        sc = S[k]
        top = sc.argmax(axis=1)
        topv = sc[np.arange(nq), top]
        wrong_at_top = ((sc == topv[:, None]) & (grp[None, :] != grp[src][:, None])).any(axis=1)
        correct = ~wrong_at_top                      # every original sharing the top score is in the source's group
        if k == "md5":
            correct &= topv >= 1                     # no identical file = no answer
        found_cal = correct & (topv >= thr[k])
        found_fix = (correct & (topv >= fixed[k])) if k in fixed else None
        for key, idx in keyset.items():
            idx = np.array(idx)
            summary[key][k] = {"found": float(found_cal[idx].mean()), "top1": float(correct[idx].mean()),
                               "found_fixed": None if found_fix is None else float(found_fix[idx].mean()),
                               "n": int(len(idx))}
    os.makedirs(args.out, exist_ok=True)
    order = ["md5", "dhash", "dhash_inv", "phash_inv", "embed", "embed_sift"]
    fams = ["release", "compound", "other", "released"]
    lines = ["# Copy-detection benchmark", "",
             f"{n} original MOD photographs (split v1c, {len(set(grp))} copy groups). Cell: share of copies whose "
             f"best-scoring original is the true source (or its copy group) with a score at or above the detector's "
             f"threshold; the threshold is the {NULL_Q}th percentile of each original's best score against "
             f"originals of other copy groups (false-match rate 0.5%). Thresholds: "
             + ", ".join(f"{det_text[k]} {thr[k]:g}" for k in order) + ".", "",
             "| Kind of copy | n | " + " | ".join(det_text[k] for k in order) + " |",
             "|---|---|" + "---|" * len(order)]
    for fam in fams:
        keys = [key for key in summary if key[0] == fam]
        for key in sorted(keys, key=lambda x: list(EDITS).index(x[1]) if x[1] in EDITS else 99):
            s = summary[key]
            lines.append(f"| {key[1]} ({fam}) | {s['md5']['n']} | " +
                         " | ".join(f"{100 * s[k]['found']:.0f}%" for k in order) + " |")
    lines += ["", "## Retrieval only (top-ranked original is the true source, no threshold)", "",
              "| Kind of copy | " + " | ".join(det_text[k] for k in order) + " |", "|---|" + "---|" * len(order)]
    for fam in fams:
        for key in [key for key in summary if key[0] == fam]:
            s = summary[key]
            lines.append(f"| {key[1]} | " + " | ".join(f"{100 * s[k]['top1']:.0f}%" for k in order) + " |")
    lines += ["", "## At the paper's operating points (hash distance <= 6, pHash <= 10, 15 SIFT inliers)", "",
              "| Kind of copy | " + " | ".join(det_text[k] for k in order if k in fixed) + " |",
              "|---|" + "---|" * len([k for k in order if k in fixed])]
    for fam in fams:
        for key in [key for key in summary if key[0] == fam]:
            s = summary[key]
            lines.append(f"| {key[1]} | " + " | ".join(f"{100 * s[k]['found_fixed']:.0f}%" for k in order
                                                      if k in fixed) + " |")
    fp = {k: float((null_scores[k] >= fixed[k]).mean()) for k in fixed if k != "md5"}
    lines += ["", "False-match rate at those operating points (originals of other copy groups reaching the cut-off): "
              + ", ".join(f"{det_text[k]} {100 * v:.1f}%" for k, v in fp.items()) + ".",
              "", f"Run time {(time.time() - t0) / 60:.0f} min."]
    with open(os.path.join(args.out, "copy_benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "copy_benchmark.json"), "w") as f:
        json.dump({"n_originals": n, "n_queries": nq, "thresholds": thr, "fixed": fixed, "false_match_fixed": fp,
                   "sift_k": K, "summary": {f"{a} | {b}": v for (a, b), v in summary.items()}}, f, indent=1)
    with gzip.open(os.path.join(args.out, "scores.csv.gz"), "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "edit", "source"] + [f"{k}_top_is_source" for k in order] + [f"{k}_score" for k in order])
        for qi, q in enumerate(queries):
            tops = [int(S[k][qi].argmax()) for k in order]
            w.writerow([q["kind"], q["edit"], orig[q["src"]]["path"]] +
                       [int(grp[t] == grp[q["src"]]) for t in tops] +
                       [f"{S[k][qi, t]:g}" for k, t in zip(order, tops)])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
