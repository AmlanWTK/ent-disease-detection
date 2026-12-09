"""
detector_check.py - How well does the copy detector work? (pre-submission review B1, B2)

The group split rests on a flip/rotation-invariant dHash (distance <= 6, central 80%) that joins copies of one
photograph. This script measures, on the 501 original MOD photographs of split v1:

  1. Planted copies: every photograph is copied with each augmentation of the MOD release style (mirror, flip,
     90/180/270-degree rotation, +-20-degree rotation, shear, 8% zoom) and three edits the release did not use
     (brightness +20%, JPEG quality 50, half size). Recall = share of copies the hash finds at each threshold
     (distance to the source photograph <= t) and whether the source is the nearest photograph. The same for the
     image embedding (DINOv2-small cosine >= tau, tau = 99.5th percentile of the best cosine between different
     groups, as in released_mod.py).
  2. False links: share of photographs whose nearest photograph of ANOTHER group is within t (they would be merged
     at that threshold), and pairs across different classes within t (known to be different photographs, apart from
     label noise).
  3. Split v1 at other thresholds: how many of the 74 test photographs have a training/validation photograph within
     t, and how many have an embedding neighbour above tau. If the answer stays near 0 at stricter settings, the
     split does not depend on the chosen threshold.
  4. For a visual check: the closest test-vs-training pairs by hash and by embedding, written as a contact sheet to
     data/mouth/detector_check/closest_pairs.jpg (local only: MOD images are not redistributed) and as a list of
     file names to results/paper/detector/closest_pairs.csv.

Writes results/paper/detector/detector_check.md and detector_check.json. No GPU needed (the embedding runs on the CPU
in a few minutes if there is no GPU); --embed none skips the embedding.

Usage (repo root):
    python scripts/detector_check.py
    python scripts/detector_check.py --embed none
"""

import argparse
import csv
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_group_split as mgs  # noqa: E402
from PIL import Image, ImageDraw, ImageEnhance, ImageOps  # noqa: E402

CROP = 0.8
THRESHOLDS = list(range(0, 17))
USED_T = 6
TAU_PERCENTILE = 99.5
RELEASE_OPS = ["mirror", "flip", "rotate 90", "rotate 180", "rotate 270", "rotate +20", "rotate -20", "shear",
               "zoom 8%"]
EXTRA_OPS = ["brightness +20%", "JPEG q50", "half size"]


def planted(im, op):
    w, h = im.size
    T, BIC = Image.Transpose, Image.Resampling.BICUBIC
    if op == "mirror":
        return ImageOps.mirror(im)
    if op == "flip":
        return ImageOps.flip(im)
    if op.startswith("rotate ") and op[7:] in ("90", "180", "270"):
        return im.transpose({"90": T.ROTATE_90, "180": T.ROTATE_180, "270": T.ROTATE_270}[op[7:]])
    if op == "rotate +20":
        return im.rotate(20, resample=BIC)
    if op == "rotate -20":
        return im.rotate(-20, resample=BIC)
    if op == "shear":
        return im.transform((w, h), Image.Transform.AFFINE, (1, 0.2, -0.1 * h, 0, 1, 0), resample=BIC)
    if op == "zoom 8%":
        return im.crop((int(0.08 * w), int(0.08 * h), int(0.92 * w), int(0.92 * h))).resize((w, h), BIC)
    if op == "brightness +20%":
        return ImageEnhance.Brightness(im).enhance(1.2)
    if op == "JPEG q50":
        b = io.BytesIO()
        im.save(b, "JPEG", quality=50)
        b.seek(0)
        return Image.open(b).convert("RGB")
    if op == "half size":
        return im.resize((max(1, w // 2), max(1, h // 2)), BIC)
    raise ValueError(op)


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def contact_sheet(pairs, root, path, title_of, cell=180):
    if not pairs:
        return
    rows = len(pairs)
    sheet = Image.new("RGB", (2 * cell + 20, rows * (cell + 22) + 10), "white")
    d = ImageDraw.Draw(sheet)
    for i, (a, b, text) in enumerate(pairs):
        y = 5 + i * (cell + 22)
        for k, p in enumerate((a, b)):
            im = open_rgb(os.path.join(root, p))
            im.thumbnail((cell, cell))
            sheet.paste(im, (5 + k * (cell + 10), y))
        d.text((5, y + cell + 4), title_of(a, b, text)[:70], fill="black")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn", "none"])
    ap.add_argument("--out", default=os.path.join("results", "paper", "detector"))
    ap.add_argument("--sheet", default=os.path.join("data", "mouth", "detector_check", "closest_pairs.jpg"))
    ap.add_argument("--pairs", type=int, default=12, help="closest pairs per method in the contact sheet")
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    with open(args.split, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["path"] = r["path"].replace("\\", os.sep).replace("/", os.sep)
    n = len(rows)
    grp = np.array([r["group"] for r in rows])
    cls = np.array([r["class"] for r in rows])
    split = np.array([r["split"] for r in rows])
    print(f"[detector] {n} photographs, {len(set(grp))} groups; planting {len(RELEASE_OPS) + len(EXTRA_OPS)} copies of each...",
          flush=True)

    ims = [open_rgb(os.path.join(root, r["path"])) for r in rows]
    H = np.array([mgs.dihedral_dhashes(im, CROP) for im in ims], dtype=np.uint64)            # n x 8
    ops = RELEASE_OPS + EXTRA_OPS
    copies = {op: [planted(im, op) for im in ims] for op in ops}
    cH = {op: np.array([mgs.dihedral_dhashes(c, CROP)[0] for c in copies[op]], dtype=np.uint64) for op in ops}

    # 1. planted copies, hash
    res = {"n_photos": n, "n_groups": int(len(set(grp))), "used_threshold": USED_T, "hash": {}, "embedding": None}
    for op in ops:
        D = mgs.popcount64(cH[op][:, None, None] ^ H[None, :, :]).min(axis=2)                       # copy x original
        to_src = D[np.arange(n), np.arange(n)]
        nearest = D.argmin(axis=1)
        same = grp[nearest] == grp
        res["hash"][op] = {"recall": {t: float((to_src <= t).mean()) for t in THRESHOLDS},
                           "nearest_is_source_group": float(same.mean()),
                           "median_distance": float(np.median(to_src))}

    # 2. false links between originals
    D0 = np.full((n, n), 99, dtype=np.int64)
    for i in range(n):
        D0[i] = mgs.popcount64(H[i, 0] ^ H).min(axis=1)
    D0 = np.minimum(D0, D0.T)
    other = grp[:, None] != grp[None, :]
    nn_other = np.where(other, D0, 99).min(axis=1)
    cross = (cls[:, None] != cls[None, :]) & np.triu(np.ones((n, n), bool), 1)
    res["false_links"] = {t: {"photos_with_other_group_within_t": int((nn_other <= t).sum()),
                              "cross_class_pairs_within_t": int((cross & (D0 <= t)).sum())} for t in THRESHOLDS}

    # 3. split v1 at other thresholds
    te = np.flatnonzero(split == "test")
    trv = np.flatnonzero(np.isin(split, ["train", "val"]))
    nn_test = D0[np.ix_(te, trv)].min(axis=1)
    res["split_v1"] = {"test_photos": int(len(te)),
                       "test_with_trainval_within_t": {t: int((nn_test <= t).sum()) for t in THRESHOLDS}}
    order = np.argsort(D0[np.ix_(te, trv)], axis=None)[:args.pairs]
    hash_pairs = [(rows[te[i // len(trv)]]["path"], rows[trv[i % len(trv)]]["path"],
                   f"hash distance {int(D0[te[i // len(trv)], trv[i % len(trv)]])}") for i in order]

    # embedding
    emb_pairs = []
    if args.embed != "none":
        from released_mod import Embedder, dihedral
        e = Embedder(args.embed)
        print(f"[detector] embedding {n} photographs x 8 orientations + {n * len(ops)} copies ({e.arch}, {e.device})...",
              flush=True)
        E8 = e([v for im in ims for v in dihedral(im)]).reshape(n, 8, -1)
        E0 = E8[:, 0, :]
        S = np.einsum("id,jkd->ijk", E0, E8).max(axis=2)
        S = np.maximum(S, S.T)
        null = np.where(other, S, -1).max(axis=1)
        tau = float(np.percentile(null, TAU_PERCENTILE))
        emb = {"arch": e.arch, "tau": tau, "null_median": float(np.median(null)), "planted": {}}
        for op in ops:
            C = e(copies[op])
            Sc = np.einsum("id,jkd->ijk", C, E8).max(axis=2)
            to_src = Sc[np.arange(n), np.arange(n)]
            emb["planted"][op] = {"recall_at_tau": float((to_src >= tau).mean()),
                                  "nearest_is_source_group": float((grp[Sc.argmax(axis=1)] == grp).mean()),
                                  "median_cosine": float(np.median(to_src))}
        st = S[np.ix_(te, trv)]
        emb["test_with_trainval_above_tau"] = int((st.max(axis=1) >= tau).sum())
        emb["photos_with_other_group_above_tau"] = int((null >= tau).sum())
        res["embedding"] = emb
        order = np.argsort(-st, axis=None)[:args.pairs]
        emb_pairs = [(rows[te[i // len(trv)]]["path"], rows[trv[i % len(trv)]]["path"],
                      f"cosine {st[i // len(trv), i % len(trv)]:.3f} (tau {tau:.3f})") for i in order]

    # 4. closest pairs
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "closest_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "test_photo", "train_or_val_photo", "score"])
        for m, ps in (("hash", hash_pairs), ("embedding", emb_pairs)):
            for a, b, s in ps:
                w.writerow([m, a.replace(os.sep, "/"), b.replace(os.sep, "/"), s])
    try:
        contact_sheet(hash_pairs + emb_pairs, root, args.sheet,
                      lambda a, b, s: f"{os.path.basename(a)} | {os.path.basename(b)} | {s}")
        print(f"[detector] contact sheet (local only): {args.sheet}")
    except Exception as ex:  # noqa: BLE001
        print(f"[detector] contact sheet not written: {ex}")

    # report
    pick = [0, 2, 4, 6, 8, 10, 12, 16]
    L = ["# Copy detector check (pre-submission review B1, B2)", "",
         f"{n} original photographs of split v1 ({res['n_groups']} groups). The split joins photographs whose "
         f"flip/rotation-invariant dHash (central {int(CROP * 100)}%) is within {USED_T} bits.", "",
         "## 1. Planted copies: share found by the hash", "",
         "| Copy | " + " | ".join(f"t={t}" for t in pick) + " | Nearest photo is the source |",
         "|---|" + "---|" * (len(pick) + 1)]
    for op in ops:
        h = res["hash"][op]
        tag = "" if op in RELEASE_OPS else " (not in the release)"
        L.append(f"| {op}{tag} | " + " | ".join(f"{100 * h['recall'][t]:.0f}%" for t in pick) +
                 f" | {100 * h['nearest_is_source_group']:.0f}% |")
    if res["embedding"]:
        em = res["embedding"]
        L += ["", f"## 1b. Planted copies: share found by the embedding ({em['arch']}, cosine >= tau = {em['tau']:.3f}; "
              f"median best cosine between different groups {em['null_median']:.3f})", "",
              "| Copy | Found | Nearest photo is the source | Median cosine to the source |", "|---|---|---|---|"]
        for op in ops:
            p = em["planted"][op]
            L.append(f"| {op} | {100 * p['recall_at_tau']:.0f}% | {100 * p['nearest_is_source_group']:.0f}% | "
                     f"{p['median_cosine']:.3f} |")
    L += ["", "## 2. False links between different photographs", "",
          "| Threshold | Photos with another group within t | Pairs of different classes within t |", "|---|---|---|"]
    for t in pick:
        fl = res["false_links"][t]
        L.append(f"| {t}{' (used)' if t == USED_T else ''} | {fl['photos_with_other_group_within_t']} | "
                 f"{fl['cross_class_pairs_within_t']} |")
    L += ["", "## 3. Split v1 at other thresholds", "",
          f"Test photographs (of {len(te)}) with a training or validation photograph within t:", "",
          "| " + " | ".join(f"t={t}" for t in pick) + " |", "|" + "---|" * len(pick),
          "| " + " | ".join(str(res["split_v1"]["test_with_trainval_within_t"][t]) for t in pick) + " |"]
    if res["embedding"]:
        L += ["", f"With the embedding: {res['embedding']['test_with_trainval_above_tau']} of {len(te)} test photographs "
              f"have a training or validation photograph above tau."]
    L += ["", "## 4. Visual check", "",
          f"The {args.pairs} closest test-vs-training pairs by hash and by embedding: `closest_pairs.csv` (names) and "
          f"`{args.sheet}` (images, local only). Look at each pair: same photograph, same lesion photographed twice, "
          "or different?"]
    with open(os.path.join(args.out, "detector_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.out, "detector_check.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))
    print(f"\nSaved {args.out}/detector_check.md and detector_check.json")


if __name__ == "__main__":
    main()
