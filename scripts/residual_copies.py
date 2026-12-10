"""
residual_copies.py - Copies among the 501 original MOD photographs that the hash grouping missed.

Why: the authors' eye check of the 24 closest test-vs-training pairs of group split v1 (detector_check.py) marked 13
rows (11 test photographs) as the same photograph. Those pairs were below both thresholds (hash distance 7-9;
DINOv2 cosine 0.93-0.99 against tau 0.984). This script looks for every such pair, checks each one with an
objective geometric test, and measures how much the honest test results depend on them.

  1. candidates   every pair of photographs in different groups with DINOv2-small cosine >= --min-cos (best over the
                  8 flips/rotations), anywhere in the 501 (test-train, test-val, train-train, ...)
  2. verification SIFT keypoints + ratio test, then a RANSAC affine fit (rotation, shift, scale, shear: the edits
                  of the MOD release), on the photo and on its mirror image; the score is the number of inliers.
                  Null: the same score for --null random pairs of photographs of DIFFERENT classes (cannot be
                  copies). A candidate is a verified copy if its score exceeds the null's maximum and >= --min-inliers.
  3. agreement    the 24 eye-checked pairs (--eye) against the verification
  4. effect       accuracy of every model in release/predictions on the 74 test photographs with and without
                  the test photographs that have a verified copy in training or validation

Writes results/paper/detector/residual_copies.md, residual_copies.csv (every candidate: paths, splits, classes,
cosine, inliers, verdict) and, local only (MOD images are not redistributed), a contact sheet of the verified pairs
that were NOT among the 24 eye-checked ones: data/mouth/detector_check/residual_pairs.jpg.

Usage (repo root, on the PC):  python scripts/residual_copies.py
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EYE = {1: "A", 2: "C", 3: "C", 4: "C", 5: "A", 6: "C", 7: "C", 8: "C", 9: "C", 10: "C", 11: "C", 12: "?", 13: "A",
       14: "A", 15: "A", 16: "A", 17: "A", 18: "A", 19: "A", 20: "C", 21: "A", 22: "A", 23: "A", 24: "A"}


def norm(p):
    return p.replace("\\", "/")


def sift_score(cv2, sift, a, b, ratio=0.75):
    """Inliers of a RANSAC affine fit between SIFT matches of a and b (best of b and mirrored b)."""
    ka, da = a
    best = 0
    for kb, db in b:
        if da is None or db is None or len(ka) < 3 or len(kb) < 3:
            continue
        m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < ratio * x[1].distance]
        if len(good) < 3:
            continue
        pa = np.float32([ka[g.queryIdx].pt for g in good])
        pb = np.float32([kb[g.trainIdx].pt for g in good])
        _, inl = cv2.estimateAffine2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000,
                                      confidence=0.995)
        if inl is not None:
            best = max(best, int(inl.sum()))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--eye", default=os.path.join("results", "paper", "detector", "closest_pairs.csv"))
    ap.add_argument("--pred", default=os.path.join("release", "predictions"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "detector"))
    ap.add_argument("--sheet", default=os.path.join("data", "mouth", "detector_check", "residual_pairs.jpg"))
    ap.add_argument("--min-cos", type=float, default=0.85)
    ap.add_argument("--min-inliers", type=int, default=15)
    ap.add_argument("--null", type=int, default=500)
    ap.add_argument("--size", type=int, default=512, help="Longer side for SIFT")
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn"])
    args = ap.parse_args()

    import cv2
    from PIL import Image, ImageDraw, ImageOps
    from released_mod import Embedder, dihedral

    root = os.path.abspath(args.data)
    rows = list(csv.DictReader(open(args.split, newline="", encoding="utf-8")))
    n = len(rows)
    paths = [norm(r["path"]) for r in rows]
    grp = np.array([r["group"] for r in rows])
    cls = np.array([r["class"] for r in rows])
    split = np.array([r["split"] for r in rows])

    def open_rgb(p):
        with Image.open(os.path.join(root, p)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    ims = [open_rgb(p) for p in paths]
    print(f"[residual] {n} photographs, {len(set(grp))} groups; embedding x 8 orientations...", flush=True)
    e = Embedder(args.embed)
    E8 = e([v for im in ims for v in dihedral(im)]).reshape(n, 8, -1)
    S = np.einsum("id,jkd->ijk", E8[:, 0, :], E8).max(axis=2)
    S = np.maximum(S, S.T)

    sift = cv2.SIFT_create(nfeatures=2000)

    def feats(im):
        s = args.size / max(im.size)
        g = cv2.cvtColor(np.asarray(im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))),
                                              Image.BICUBIC)), cv2.COLOR_RGB2GRAY)
        return sift.detectAndCompute(g, None)

    print("[residual] SIFT features...", flush=True)
    F = [feats(im) for im in ims]
    FM = [feats(ImageOps.mirror(im)) for im in ims]

    def score(i, j):
        return sift_score(cv2, sift, F[i], [F[j], FM[j]])

    rng = np.random.default_rng(0)
    null = []
    while len(null) < args.null:
        i, j = rng.integers(0, n, 2)
        if cls[i] != cls[j]:
            null.append(score(i, j))
    null_max = max(null)
    cut = max(null_max + 1, args.min_inliers)
    print(f"[residual] null ({args.null} different-class pairs): median {np.median(null):.0f}, 99th pct "
          f"{np.percentile(null, 99):.0f}, max {null_max} inliers -> copy if >= {cut}", flush=True)

    iu = np.argwhere(np.triu(S >= args.min_cos, 1) & (grp[:, None] != grp[None, :]))
    print(f"[residual] {len(iu)} candidate pairs with cosine >= {args.min_cos}; verifying...", flush=True)
    cands = []
    for i, j in iu:
        sc = score(i, j)
        cands.append({"a": paths[i], "b": paths[j], "split_a": split[i], "split_b": split[j], "class_a": cls[i],
                      "class_b": cls[j], "cosine": round(float(S[i, j]), 4), "inliers": sc, "copy": sc >= cut})
    cands.sort(key=lambda c: (-c["inliers"], -c["cosine"]))

    idx = {p: k for k, p in enumerate(paths)}
    eye = list(csv.DictReader(open(args.eye, newline="", encoding="utf-8"))) if os.path.exists(args.eye) else []
    eye_rows = []
    for k, r in enumerate(eye, 1):
        i, j = idx.get(norm(r["test_photo"])), idx.get(norm(r["train_or_val_photo"]))
        sc = score(i, j) if i is not None and j is not None else None
        eye_rows.append((k, EYE.get(k, "?"), r["test_photo"], r["train_or_val_photo"], sc,
                         None if sc is None else sc >= cut))

    # test photographs with a verified copy in train/val
    tv = {"train", "val"}
    leak_test = set()
    for c in cands:
        if c["copy"] and ((c["split_a"] == "test" and c["split_b"] in tv) or (c["split_b"] == "test" and c["split_a"] in tv)):
            leak_test.add(c["a"] if c["split_a"] == "test" else c["b"])
    for k, a, t, o, sc, ok in eye_rows:
        if ok:
            leak_test.add(norm(t))
    n_test = int((split == "test").sum())

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "residual_copies.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cands[0]) if cands else ["a"])
        w.writeheader()
        w.writerows(cands)

    L = ["# Residual copies in group split v1", "",
         f"{n} original photographs. Candidates: pairs in different groups with DINOv2-small cosine >= {args.min_cos} "
         f"(best of 8 orientations): {len(cands)}. Verification: SIFT + RANSAC affine inliers (photo and mirror); "
         f"null = {args.null} random pairs of different classes: median {np.median(null):.0f}, max {null_max}. "
         f"Copy if inliers >= {cut}.", "",
         f"Verified copies: {sum(c['copy'] for c in cands)} pairs; test photographs (of {n_test}) with a verified "
         f"copy in training or validation: {len(leak_test)}.", "",
         "## The 24 eye-checked pairs", "", "| Row | Eye | Test photo | Train/val photo | Inliers | Verified copy |",
         "|---|---|---|---|---|---|"]
    L += [f"| {k} | {a} | {t} | {o} | {sc} | {'yes' if ok else 'no'} |" for k, a, t, o, sc, ok in eye_rows]
    agree = sum(1 for _, a, *_r, ok in eye_rows if a in "AC" and ok == (a == "A"))
    L += ["", f"Agreement with the eye check on rows marked A or C: {agree} of "
          f"{sum(1 for r in eye_rows if r[1] in 'AC')}.", "",
          "## Test photographs with a verified copy in training or validation", ""]
    L += [f"- {p}" for p in sorted(leak_test)]

    L += ["", f"## Effect on test accuracy ({n_test} test photographs)", "",
          f"| Predictions | All 74 | With a copy ({len(leak_test)}) | Without ({n_test - len(leak_test)}) | Change |",
          "|---|---|---|---|---|"]
    for fp in sorted(glob.glob(os.path.join(args.pred, "*.csv"))):
        pr = list(csv.DictReader(open(fp, newline="", encoding="utf-8")))
        if len(pr) != n_test:
            continue
        acc = lambda rs: sum(r["true"] == r["pred"] for r in rs) / len(rs) if rs else float("nan")  # noqa: E731
        fl = [r for r in pr if norm(r["path"]) in leak_test]
        rest = [r for r in pr if norm(r["path"]) not in leak_test]
        L.append(f"| {os.path.basename(fp)[:-4]} | {acc(pr):.1%} | {acc(fl):.1%} | {acc(rest):.1%} | "
                 f"{100 * (acc(rest) - acc(pr)):+.1f} |")
    L += ["", "## Verified copies, all", "", "| A | B | Splits | Classes | Cosine | Inliers |", "|---|---|---|---|---|---|"]
    L += [f"| {c['a']} | {c['b']} | {c['split_a']}/{c['split_b']} | {c['class_a']}/{c['class_b']} | {c['cosine']} | "
          f"{c['inliers']} |" for c in cands if c["copy"]]
    open(os.path.join(args.out, "residual_copies.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    eye_set = {(norm(r[2]), norm(r[3])) for r in eye_rows} | {(norm(r[3]), norm(r[2])) for r in eye_rows}
    new = [c for c in cands if c["copy"] and (c["a"], c["b"]) not in eye_set]
    if new:
        cell = 200
        sheet = Image.new("RGB", (2 * cell + 20, len(new) * (cell + 22) + 10), "white")
        d = ImageDraw.Draw(sheet)
        for k, c in enumerate(new):
            y = 5 + k * (cell + 22)
            for m, p in enumerate((c["a"], c["b"])):
                im = ims[idx[p]].copy()
                im.thumbnail((cell, cell))
                sheet.paste(im, (5 + m * (cell + 10), y))
            d.text((5, y + cell + 4), f"{k + 1}: {c['a']} ({c['split_a']}) ~ {c['b']} ({c['split_b']}), "
                                      f"{c['inliers']} inl."[:80], fill="black")
        os.makedirs(os.path.dirname(args.sheet), exist_ok=True)
        sheet.save(args.sheet, quality=90)
    print("\n".join(L[:12]))
    print(f"\n[residual] wrote {args.out}/residual_copies.md and .csv"
          + (f"; {len(new)} new verified pairs to look at in {args.sheet}" if new else ""))


if __name__ == "__main__":
    main()
