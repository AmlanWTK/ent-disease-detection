"""
released_mod.py - The augmented MOD release (~5,143 images, Training / Validation / Testing) traced back to the
original photos, for the paper (pre-submission review item A1). Called by leak_experiment.py --released DIR.

The published MOD papers trained and tested on the RELEASED augmented images, not on copies we make ourselves.
This module:

  1. MATCHES every released image to the original MOD photo it was made from:
       - hash:      identical file, or flip/rotation-invariant dHash distance <= 6 (as split v1)
       - embedding: otherwise the nearest original by DINOv2 image similarity (cosine, max over the 8 flips /
                    rotations of the original), accepted only above a threshold tau. tau = the 99.5th percentile
                    of the similarity between DIFFERENT original photos (nearest original of another group), so
                    at most ~0.5% of genuinely different photos would pass. Catches sheared / zoomed / rotated
                    copies that the hash misses.
       - unmatched: neither (reported; may be photos that are not in our 516-file copy of MOD)
  2. AUDITS the release: released TEST images whose original photo also has a copy in released Training or
     Validation (a lower bound if some images stay unmatched).
  3. WRITES two split CSVs over the same released files:
       rel_shipped  the release's own Training / Validation / Testing folders (what the papers used)
       rel_v1       each released image goes to the split of its original photo in our split v1 (so the test
                    photos are the same 74 as our honest split); unmatched images are grouped by hash and
                    split 70/15/15 by group
     Both CSVs carry `source` = the matched original photo, so leak_experiment.py can count leaked test images and
     resample whole photos for the intervals.
"""

import csv
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

import make_group_split as mgs

THRESHOLD, CROP = 6, 0.8
TAU_PERCENTILE = 99.5


def split_of_folder(rel):
    """Split from the first folder named like Training / Validation / Testing (an extra top folder from the zip,
    e.g. Teeth_Dataset/Training/CaS/x.jpg, is fine)."""
    for part in rel.replace("\\", "/").split("/")[:-1]:
        p = part.lower()
        if p.startswith("test"):
            return "test"
        if p.startswith("val"):
            return "val"
        if p.startswith("train"):
            return "train"
    return "?"


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def dihedral(im):
    out = []
    for flip in (False, True):
        base = ImageOps.mirror(im) if flip else im
        for k in range(4):
            out.append(base.rotate(90 * k, expand=True) if k else base)
    return out


# ------------------------------------------------------------------ embeddings

class Embedder:
    """L2-normalised image embeddings. dinov2_small (default; downloads once from Hugging Face) or random_cnn
    (an untrained ResNet-18: meaningless features, only for testing the code without downloads)."""

    def __init__(self, arch="dinov2_small", device=None):
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.arch = arch
        if arch == "dinov2_small":
            from transformers import Dinov2Model
            self.model = Dinov2Model.from_pretrained("facebook/dinov2-small")
        elif arch == "random_cnn":
            import torchvision
            torch.manual_seed(0)
            self.model = torchvision.models.resnet18(weights=None)
            self.model.fc = torch.nn.Identity()
        else:
            raise ValueError(f"unknown embedder {arch}")
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, images, bs=64):
        torch = self.torch
        out = []
        for i in range(0, len(images), bs):
            x = np.stack([np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
                          for im in images[i:i + bs]])
            x = (torch.from_numpy(x).permute(0, 3, 1, 2) - self.mean) / self.std
            with torch.no_grad():
                x = x.to(self.device)
                f = self.model(pixel_values=x).pooler_output if self.arch.startswith("dinov2") else self.model(x)
            out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


# ------------------------------------------------------------------ matching

def load_originals(mod_root, split_csv):
    with open(split_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["path"] = r["path"].replace("\\", os.sep).replace("/", os.sep)
        im = open_rgb(os.path.join(mod_root, r["path"]))
        r["hashes"] = mgs.dihedral_dhashes(im, CROP)
        r["md5"] = mgs.md5_of(os.path.join(mod_root, r["path"]))
    return rows


def match(mod_root, split_csv, rel_root, embed="dinov2_small", device=None, log=print):
    orig = load_originals(mod_root, split_csv)
    rel = mgs.load_images(rel_root, invariant=True, crop=CROP)
    for r in rel:
        r["folder_split"] = split_of_folder(r["path"])
    rel = [r for r in rel if r["folder_split"] != "?"]
    log(f"  released images: {len(rel)} ({dict(Counter(r['folder_split'] for r in rel))}); originals: {len(orig)}")

    oh = np.array([o["hashes"] for o in orig], dtype=np.uint64)          # (n_orig, 8)
    md5_to_orig = {o["md5"]: i for i, o in enumerate(orig)}
    hash_best, hash_dist = [], []
    for r in rel:
        if r["md5"] in md5_to_orig:
            hash_best.append(md5_to_orig[r["md5"]])
            hash_dist.append(-1)
            continue
        d = mgs.popcount64(np.uint64(r["hashes"][0]) ^ oh).min(axis=1)  # distance to every original, any orientation
        j = int(d.argmin())
        hash_best.append(j)
        hash_dist.append(int(d[j]))

    emb_best, emb_cos, tau, null = [None] * len(rel), [None] * len(rel), None, None
    if embed != "none":
        e = Embedder(embed, device)
        log(f"  embedding {len(orig)} originals x 8 orientations + {len(rel)} released images ({e.arch}, {e.device})...")
        oe = e([v for o in orig for v in dihedral(open_rgb(os.path.join(mod_root, o["path"])))])
        oe = oe.reshape(len(orig), 8, -1)
        re_ = e([open_rgb(os.path.join(rel_root, r["path"])) for r in rel])
        # null: each original (as is) vs the other originals of a DIFFERENT group, best orientation
        o0 = oe[:, 0, :]
        sim_oo = np.einsum("id,jkd->ijk", o0, oe).max(axis=2)
        grp = np.array([o["group"] for o in orig])
        sim_oo[grp[:, None] == grp[None, :]] = -1
        null = sim_oo.max(axis=1)
        tau = float(np.percentile(null, TAU_PERCENTILE))
        sim = np.einsum("id,jkd->ijk", re_, oe).max(axis=2)              # (n_rel, n_orig)
        for i in range(len(rel)):
            j = int(sim[i].argmax())
            emb_best[i], emb_cos[i] = j, float(sim[i, j])

    out = []
    for i, r in enumerate(rel):
        if hash_dist[i] <= THRESHOLD:
            j, method = hash_best[i], ("same file" if hash_dist[i] < 0 else "hash")
        elif emb_best[i] is not None and emb_cos[i] >= tau:
            j, method = emb_best[i], "embedding"
        else:
            j, method = None, "unmatched"
        o = orig[j] if j is not None else None
        out.append({"path": os.path.abspath(os.path.join(rel_root, r["path"])), "rel": r["path"],
                    "class": r["class"], "folder_split": r["folder_split"], "md5": r["md5"], "hashes": r["hashes"],
                    "orig_path": o["path"] if o else "", "orig_class": o["class"] if o else "",
                    "orig_group": o["group"] if o else "", "orig_split": o["split"] if o else "",
                    "method": method, "hash_dist": hash_dist[i],
                    "cos": None if emb_cos[i] is None else round(emb_cos[i], 4),
                    "hash_vs_emb_agree": (None if emb_best[i] is None or hash_dist[i] > THRESHOLD
                                          else emb_best[i] == hash_best[i])})
    info = {"tau": None if tau is None else round(tau, 4), "embed": embed,
            "null_median": None if null is None else round(float(np.median(null)), 4)}
    return out, info


# ------------------------------------------------------------------ audit + split CSVs

def audit_text(matches, info, rel_root):
    n = len(matches)
    by_m = Counter(m["method"] for m in matches)
    split_n = Counter(m["folder_split"] for m in matches)
    photos = defaultdict(set)                       # original photo -> folder splits its released copies are in
    for m in matches:
        if m["orig_path"]:
            photos[m["orig_group"]].add(m["folder_split"])
    test = [m for m in matches if m["folder_split"] == "test"]
    leaked = [m for m in test if m["orig_path"] and photos[m["orig_group"]] & {"train", "val"}]
    val = [m for m in matches if m["folder_split"] == "val"]
    val_leaked = [m for m in val if m["orig_path"] and "train" in photos[m["orig_group"]]]
    conflicts = [m for m in matches if m["orig_path"] and m["class"] != m["orig_class"]]
    test_photos = {m["orig_group"] for m in test if m["orig_path"]}
    agree = [m["hash_vs_emb_agree"] for m in matches if m["hash_vs_emb_agree"] is not None]
    L = ["LEAK AUDIT: the augmented MOD release", "=" * 78, f"Folder: {rel_root}",
         f"Images: {n}  (" + ", ".join(f"{s} {split_n[s]}" for s in ("train", "val", "test")) + ")",
         "", "Each released image was traced to the original photo it was made from:",
         f"  identical file          {by_m['same file']}",
         f"  hash (flip/rotation)    {by_m['hash']}   (dHash distance <= {THRESHOLD})",
         f"  embedding               {by_m['embedding']}   ({info['embed']} cosine >= tau = {info['tau']}; different photos: "
         f"median {info['null_median']}, tau = their {TAU_PERCENTILE}th percentile)"
         if info["tau"] is not None else "  embedding               not used (--embed none)",
         f"  unmatched               {by_m['unmatched']}"]
    if agree:
        L.append(f"  check: where both methods apply, the embedding picks the same original as the hash in "
                 f"{sum(agree)} of {len(agree)} images ({100 * sum(agree) / len(agree):.1f}%)")
    if by_m["unmatched"] > 0.05 * n:
        L += ["", f"WARNING: {by_m['unmatched']} images ({100 * by_m['unmatched'] / n:.0f}%) are unmatched. Copies of one "
              "photo among them may still cross splits in rel_v1; check the list below by eye."]
    L += ["", f"Released test images whose original photo also has a copy in released Training/Validation: "
          f"{len(leaked)} of {len(test)} ({100 * len(leaked) / max(len(test), 1):.1f}%)"
          + ("  [lower bound: unmatched images are not counted]" if by_m["unmatched"] else ""),
          f"  the {len(test)} test images come from {len(test_photos)} different original photos",
          f"Released validation images with a copy in Training: {len(val_leaked)} of {len(val)} "
          f"({100 * len(val_leaked) / max(len(val), 1):.1f}%)",
          f"Released label differs from the label of the matched original: {len(conflicts)}"]
    L += [f"  {m['rel']} [{m['class']}] <- {m['orig_path']} [{m['orig_class']}] ({m['method']})" for m in conflicts[:15]]
    unmatched = [m for m in matches if m["method"] == "unmatched"]
    if unmatched:
        L += ["", "Unmatched (first 15; check by eye whether they are in our MOD copy):"]
        L += [f"  {m['rel']}  hash distance {m['hash_dist']}, best cosine {m['cos']}" for m in unmatched[:15]]
    summary = {"images": n, "per_split": dict(split_n), "match_methods": dict(by_m), "tau": info["tau"],
               "test": len(test), "test_leaked": len(leaked), "test_photos": len(test_photos), "val": len(val),
               "val_leaked": len(val_leaked), "label_conflicts": len(conflicts),
               "hash_embedding_agreement": round(sum(agree) / len(agree), 4) if agree else None}
    return "\n".join(L), summary


def write_split_csvs(matches, work, seed=0):
    os.makedirs(work, exist_ok=True)
    fields = ["path", "class", "group", "split", "source", "match"]

    def rows_with(split_of):
        out = []
        for m in matches:
            src = m["orig_path"] or m["path"]
            out.append({"path": m["path"], "class": m["class"], "group": m["orig_group"] or f"u:{m['md5']}",
                        "split": split_of(m), "source": src, "match": m["method"]})
        return out

    # unmatched images: group them by hash among themselves, then a stratified 70/15/15 group split
    un = [m for m in matches if not m["orig_path"]]
    un_split = {}
    if un:
        uf = mgs.UnionFind(len(un))
        h = np.array([m["hashes"] for m in un], dtype=np.uint64)
        for a, b, _ in mgs.near_duplicate_pairs(h, THRESHOLD):
            uf.union(a, b)
        groups = defaultdict(list)
        for i, m in enumerate(un):
            groups[uf.find(i)].append(m)
        glist = list(groups.values())
        assign = mgs.assign_splits(glist, {"train": 0.70, "val": 0.15, "test": 0.15}, seed)
        for gi, g in enumerate(glist):
            for m in g:
                un_split[m["path"]] = assign[gi]
                m["orig_group"] = m["orig_group"] or f"u{gi}"

    csvs = {}
    for name, split_of in (("rel_shipped", lambda m: m["folder_split"]),
                           ("rel_v1", lambda m: m["orig_split"] or un_split[m["path"]])):
        p = os.path.join(work, f"{name}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_with(split_of))
        csvs[name] = p
    with open(os.path.join(work, "released_match.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["released", "class", "folder_split", "original", "original_class", "original_split", "method",
                    "hash_distance", "cosine"])
        for m in matches:
            w.writerow([m["rel"], m["class"], m["folder_split"], m["orig_path"], m["orig_class"], m["orig_split"],
                        m["method"], m["hash_dist"], m["cos"]])
    return csvs
