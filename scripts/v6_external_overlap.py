"""
v6_external_overlap.py - Are any of v6's external training photographs near-duplicates of the Sri Lankan test photos?

v6 (Table 2) added 628 photographs from two public collections (Mendeley "Oral Images Dataset", malignant folder,
and Roboflow PANGIL "Oral Candidiasis" crops) to training. Neither is the Sri Lankan set (Piyarathne et al. 2024),
but different sources can still share images (web re-uploads). v6 was not used further and no model in the external
test was trained with these photos; this check documents that the two sets are also image-independent.

The source images of every folder in data/external/sources.csv are compared (for YOLO sources the full images, not
the crops, so a crop of a Sri Lankan photo is still found) against every Sri Lankan photo, three ways:
  1. identical files (MD5) and a flip/rotation-invariant dHash of the central 80% (distance <= 6, as for MOD copies;
     counts at <= 10 are also reported)
  2. DINOv2-small cosine, best of the 8 flips/rotations of the v6 image (candidates: cosine >= --min-cos)
  3. SIFT keypoints + RANSAC affine inliers (photo and mirror) on every candidate, as in residual_copies.py; a pair is
     a copy at >= max(--min-inliers, 1 + the maximum over --null random pairs)

Writes results/paper/external/v6_overlap/: overlap.md and overlap.json (file names and scores only, no images).

Usage (repo root, on the PC):  python scripts/v6_external_overlap.py
"""

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src", "mouth"))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(folder):
    out = []
    for dp, _, fns in os.walk(folder):
        out += [os.path.join(dp, f) for f in sorted(fns) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    return sorted(out)


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--external", default=os.path.join("data", "external"), help="root of the v6 source folders")
    ap.add_argument("--sources", default=None, help="default: <external>/sources.csv")
    ap.add_argument("--zenodo", default=os.path.join("data", "external", "zenodo_oral_cancer"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "external", "v6_overlap"))
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn"])
    ap.add_argument("--min-cos", type=float, default=0.85)
    ap.add_argument("--min-inliers", type=int, default=15)
    ap.add_argument("--null", type=int, default=500)
    ap.add_argument("--max-cand", type=int, default=5000, help="keypoint-check at most this many candidates, closest first")
    ap.add_argument("--size", type=int, default=512, help="longest side for SIFT")
    ap.add_argument("--max-side", type=int, default=640, help="images are shrunk to this when loaded")
    args = ap.parse_args()

    import cv2
    from PIL import Image, ImageOps

    import external_eval as ee
    import make_group_split as mgs
    from released_mod import Embedder, dihedral
    from residual_copies import sift_score

    # ---- v6 source images
    src_csv = args.sources or os.path.join(args.external, "sources.csv")
    with open(src_csv, newline="", encoding="utf-8-sig") as f:
        sources = [r for r in csv.DictReader(f) if r.get("folder") and not r["folder"].lstrip().startswith("#")]
    v6 = []   # (path, source folder)
    for s in sources:
        full = os.path.join(args.external, s["folder"].strip())
        paths = list_images(full)
        print(f"[v6] {s['folder']:<60} {len(paths):5d} images", flush=True)
        v6 += [(p, s["folder"].strip()) for p in paths]

    # ---- Sri Lankan photos
    items, missing, n_rows = ee.load_dataset(args.zenodo)
    sl = [it["path"] for it in items]
    print(f"[sl] {len(sl)} Sri Lankan photos ({missing} of {n_rows} listed not found)", flush=True)
    if not v6 or not sl:
        sys.exit("nothing to compare: check --external/--sources and --zenodo")

    def load(p):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            s = args.max_side / max(im.size)
            return im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.BICUBIC) if s < 1 else im

    # ---- 1) MD5 and invariant dHash (on the full-resolution files, as for the MOD copy check)
    print("[hash] MD5 + dHash ...", flush=True)
    v6_md5 = [md5_of(p) for p, _ in v6]
    sl_md5 = {md5_of(p): p for p in sl}
    identical = [(v6[i][0], sl_md5[m]) for i, m in enumerate(v6_md5) if m in sl_md5]

    def dh(p):
        with Image.open(p) as im:
            return mgs.dihedral_dhashes(ImageOps.exif_transpose(im).convert("RGB"), 0.8)

    vh = np.array([dh(p) for p, _ in v6], dtype=np.uint64)          # n_v6 x 8
    sh = np.array([dh(p)[0] for p in sl], dtype=np.uint64)          # n_sl
    D = np.stack([mgs.popcount64(vh[:, k:k + 1] ^ sh[None, :]) for k in range(8)]).min(axis=0)   # n_v6 x n_sl
    hash6 = [(v6[i][0], sl[j], int(D[i, j])) for i, j in zip(*np.nonzero(D <= 6))]
    hash10 = int((D.min(axis=1) <= 10).sum())

    # ---- 2) embeddings, best of 8 orientations of the v6 image
    print("[embed] DINOv2 ...", flush=True)
    e = Embedder(args.embed)
    V = []
    for p, _ in v6:
        V.append(e(dihedral(load(p))))
    V = np.stack(V)                                                   # n_v6 x 8 x d
    S_parts = []
    for i in range(0, len(sl), 256):
        S_parts.append(e([load(p) for p in sl[i:i + 256]]))
    Sl = np.concatenate(S_parts)                                      # n_sl x d
    S = np.einsum("ikd,jd->ijk", V, Sl).max(axis=2)                   # n_v6 x n_sl
    ii, jj = np.nonzero((S >= args.min_cos) | (D <= 10))
    order = np.argsort(-S[ii, jj], kind="stable")
    n_cand = len(order)
    cand = [(int(ii[k]), int(jj[k])) for k in order[:args.max_cand]]
    seen = set(cand)
    cand += [(int(i), int(j)) for i, j in zip(*np.nonzero(D <= 6)) if (int(i), int(j)) not in seen]   # always verify hash hits
    print(f"[embed] {n_cand} candidate pairs (cosine >= {args.min_cos} or dHash <= 10); keypoint-checking "
          f"{len(cand)}", flush=True)

    # ---- 3) SIFT + RANSAC on candidates, cut-off from random pairs
    sift = cv2.SIFT_create(nfeatures=2000)

    def feats(im):
        s = args.size / max(im.size)
        g = cv2.cvtColor(np.asarray(im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))),
                                              Image.BICUBIC)), cv2.COLOR_RGB2GRAY)
        return sift.detectAndCompute(g, None)

    fv, fs = {}, {}

    def fv_of(i):
        if i not in fv:
            im = load(v6[i][0])
            fv[i] = [feats(im), feats(ImageOps.mirror(im))]
        return fv[i]

    def fs_of(j):
        if j not in fs:
            fs[j] = feats(load(sl[j]))
        return fs[j]

    rng = np.random.default_rng(0)
    null = [sift_score(cv2, sift, fs_of(int(j)), fv_of(int(i)))
            for i, j in zip(rng.integers(0, len(v6), args.null), rng.integers(0, len(sl), args.null))]
    cut = max(max(null) + 1, args.min_inliers)
    print(f"[sift] null over {args.null} random pairs: max {max(null)} inliers -> copy if >= {cut}", flush=True)
    verified = []
    for i, j in cand:
        sc = sift_score(cv2, sift, fs_of(j), fv_of(i))
        verified.append({"v6": os.path.relpath(v6[i][0], args.external), "source": v6[i][1],
                         "sri_lanka": os.path.basename(sl[j]), "cosine": round(float(S[i, j]), 4),
                         "dhash": int(D[i, j]), "inliers": sc, "copy": sc >= cut})
    verified.sort(key=lambda c: (-c["inliers"], -c["cosine"]))

    # closest pairs overall, for the record
    flat = np.argsort(-S, axis=None)[:20]
    closest = [{"v6": os.path.relpath(v6[i][0], args.external), "sri_lanka": os.path.basename(sl[j]),
                "cosine": round(float(S[i, j]), 4), "dhash": int(D[i, j])}
               for i, j in (np.unravel_index(k, S.shape) for k in flat)]

    copies = [c for c in verified if c["copy"]]

    # ---- 4) file names: Roboflow keeps the original name before "_jpg.rf." / "_png.rf."
    import re
    stem = lambda n: re.split(r"_(?:jpe?g|png)\.rf\.", os.path.basename(n.replace("\\", "/")), flags=re.I)[0].lower()
    sl_stems = {os.path.splitext(os.path.basename(p))[0].lower(): p for p in sl}
    pat = lambda n: n.rsplit("-", 1)[0]
    name_hits = [(p, src, stem(p)) for p, src in v6 if stem(p) in sl_stems]
    by_src = {}
    for p, src in v6:
        by_src.setdefault(src, [0, 0])
        by_src[src][0] += 1
    for _, src, _ in name_hits:
        by_src[src][1] += 1
    # the photos v6 actually trained on: split_v2 rows marked extra (crops are named <folder>__<path parts>)
    used = {"rows": 0, "from_sri_lanka": 0, "sl_photos": set()}
    v2 = os.path.join("data", "mouth", "mod", "split_v2", "split.csv")
    if os.path.exists(v2):
        with open(v2, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("split") != "extra":
                    continue
                used["rows"] += 1
                base = os.path.basename(r["path"].replace("\\", "/")).split("__")[-1]
                st = stem(base)
                if st in sl_stems:
                    used["from_sri_lanka"] += 1
                    used["sl_photos"].add(st)
    copy_sl = {os.path.splitext(c["sri_lanka"])[0].lower() for c in copies}
    all_sl = copy_sl | {h[2] for h in name_hits}
    os.makedirs(args.out, exist_ok=True)
    res = {"n_v6_source_images": len(v6), "n_sri_lanka": len(sl), "identical_md5": len(identical),
           "dhash_le6": len(hash6), "v6_images_with_dhash_le10": hash10, "min_cos": args.min_cos,
           "candidates": n_cand, "candidates_checked": len(cand), "null_max_inliers": int(max(null)), "inlier_cut": int(cut),
           "verified_copies": len(copies), "pairs": verified, "closest": closest,
           "max_cosine": float(S.max()), "min_dhash": int(D.min()),
           "name_matches": len(name_hits), "name_matches_by_source": by_src,
           "sl_photos_in_v6_sources": len(all_sl), "sl_patients_in_v6_sources": len({pat(x) for x in all_sl}),
           "v6_training_rows": used["rows"], "v6_training_rows_from_sri_lanka": used["from_sri_lanka"],
           "v6_training_sl_photos": len(used["sl_photos"]),
           "v6_training_sl_patients": len({pat(x) for x in used["sl_photos"]})}
    with open(os.path.join(args.out, "overlap.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = ["# v6 external training photos against the Sri Lankan test photos", "",
             f"{len(v6)} v6 source images (all images in the source folders, a superset of the 628 used; full images, "
             f"not crops) against {len(sl)} Sri Lankan photos. No images are stored here.", "",
             "| Check | Result |", "|---|---|",
             f"| Identical files (MD5) | {len(identical)} |",
             f"| Flip/rotation-invariant dHash <= 6 (the MOD copy threshold) | {len(hash6)} pairs |",
             f"| v6 images with any Sri Lankan photo at dHash <= 10 | {hash10} |",
             f"| Smallest dHash distance | {int(D.min())} |",
             f"| Highest DINOv2-small cosine (best of 8 orientations) | {S.max():.3f} |",
             f"| Candidate pairs (cosine >= {args.min_cos} or dHash <= 10) | {n_cand} (keypoint-checked: the "
             f"{args.max_cand} closest, plus every pair at dHash <= 6: {len(cand)}) |",
             f"| Keypoint cut-off (max of {args.null} random pairs + 1, at least {args.min_inliers}) | {cut} inliers |",
             f"| Verified copies (SIFT + RANSAC) | **{len(copies)}** |",
             f"| v6 source files carrying a Sri Lankan file name | {len(name_hits)} "
             f"({', '.join(f'{k}: {v[1]} of {v[0]}' for k, v in by_src.items())}) |",
             f"| Sri Lankan photos found in the v6 sources (copies or names) | {len(all_sl)} photos, "
             f"{len({pat(x) for x in all_sl})} patients |",
             f"| v6 training photos (split_v2 'extra') from a Sri Lankan photo | {used['from_sri_lanka']} of "
             f"{used['rows']} ({len(used['sl_photos'])} photos, {len({pat(x) for x in used['sl_photos']})} patients) |",
             ""]
    if verified:
        lines += ["## Candidate pairs", "", "| v6 image | Sri Lankan photo | Cosine | dHash | Inliers | Copy |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {c['v6']} | {c['sri_lanka']} | {c['cosine']:.3f} | {c['dhash']} | {c['inliers']} | "
                  f"{'yes' if c['copy'] else 'no'} |" for c in verified[:40]]
        lines.append("")
    lines += ["## 20 closest pairs by cosine", "", "| v6 image | Sri Lankan photo | Cosine | dHash |", "|---|---|---|---|"]
    lines += [f"| {c['v6']} | {c['sri_lanka']} | {c['cosine']:.3f} | {c['dhash']} |" for c in closest]
    with open(os.path.join(args.out, "overlap.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"done: {len(copies)} verified copies; results in {args.out}", flush=True)


if __name__ == "__main__":
    main()
