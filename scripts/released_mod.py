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
     and GROUPS released images by FILE NAME: the release was made with Keras ImageDataGenerator, which saves each
     copy as <prefix>_<index>_<random>.jpg with the original's name as prefix (a_101_0_1635.jpg, a_101_0_4911.jpg
     -> original a_101). Name groups and matched originals are joined with union-find; the audit reports how often
     the name grouping agrees with the hash matches (a check of the assumption). --no-names turns it off.
  2. AUDITS the release: released TEST images whose original photo also has a copy in released Training or
     Validation, using the joined groups.
  3. WRITES two split CSVs over the same released files:
       rel_shipped  the release's own Training / Validation / Testing folders (what the papers used)
       rel_v1       each released image goes to the split of its original photo in our split v1 (so the test
                    photos are the same 74 as our honest split); groups with no matched original are split
                    70/15/15 by group, stratified by class
     Both CSVs carry `source` = one key per joined group (its original photo if one matched), so
     leak_experiment.py can count leaked test images and resample whole photos for the intervals.

Runs as its own process (leak_experiment.py calls it), so the embedding network leaves the GPU before training:
  python scripts/released_mod.py --data data/mouth/mod --split data/mouth/mod/split_v1/split.csv \
      --released data/mouth/mod_released --work data/mouth/leak_experiment
writes rel_shipped.csv, rel_v1.csv, released_match.csv, released_audit.txt, released_audit.json to --work.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_group_split as mgs  # noqa: E402

THRESHOLD, CROP = 6, 0.8
TAU_PERCENTILE = 99.5
KERAS_NAME = re.compile(r"^(.+)_\d+_\d+$")     # <prefix>_<index>_<random>  (Keras save_to_dir)


def name_stem(rel):
    """Original-photo key from a released file name: a_101_0_1635.jpg -> a_101; oc_1244.jpg -> oc_1244."""
    stem = os.path.splitext(os.path.basename(rel.replace("\\", "/")))[0]
    m = KERAS_NAME.match(stem)
    return (m.group(1) if m else stem).lower()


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
                    "stem": name_stem(r["path"]),
                    "orig_path": o["path"] if o else "", "orig_class": o["class"] if o else "",
                    "orig_group": o["group"] if o else "", "orig_split": o["split"] if o else "",
                    "method": method, "hash_dist": hash_dist[i],
                    "cos": None if emb_cos[i] is None else round(emb_cos[i], 4),
                    "hash_vs_emb_agree": (None if emb_best[i] is None or hash_dist[i] > THRESHOLD
                                          else emb_best[i] == hash_best[i])})
    info = {"tau": None if tau is None else round(tau, 4), "embed": embed,
            "null_median": None if null is None else round(float(np.median(null)), 4)}
    if embed != "none":
        del e
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out, info


def build_groups(matches, names=True):
    """Join released images into groups (one group = one original photo as far as we can tell): same matched
    original group, or (names=True) the same file-name stem. Sets m['rgroup'] (int) and m['rsource'] (one key per
    group: its most common matched original, else 'name:<stem>'). Returns stats for the audit."""
    uf = mgs.UnionFind(len(matches))
    first = {}
    for i, m in enumerate(matches):
        keys = ([("o", m["orig_group"])] if m["orig_path"] else []) + ([("n", m["stem"])] if names else [])
        for k in keys:
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i
    comp = defaultdict(list)
    for i, m in enumerate(matches):
        comp[uf.find(i)].append(m)
    for gi, (_, ms) in enumerate(sorted(comp.items(), key=lambda kv: kv[1][0]["rel"])):
        origs = Counter(m["orig_path"] for m in ms if m["orig_path"])
        src = origs.most_common(1)[0][0] if origs else f"name:{ms[0]['stem'] if names else ms[0]['md5']}"
        for m in ms:
            m["rgroup"], m["rsource"] = gi, src
    # check of the name assumption: within a name stem, do the matched images point to one original group?
    by_stem = defaultdict(list)
    for m in matches:
        by_stem[m["stem"]].append(m)
    checked = agree = 0
    disagree = []
    for st, ms in by_stem.items():
        og = Counter(m["orig_group"] for m in ms if m["orig_path"])
        if sum(og.values()) >= 2:
            checked += 1
            if len(og) == 1:
                agree += 1
            else:
                disagree.append((st, dict(og)))
    stems_of_orig = defaultdict(set)
    for m in matches:
        if m["orig_path"]:
            stems_of_orig[m["orig_group"]].add(m["stem"])
    sizes = [len(ms) for ms in by_stem.values()]
    return {"names": names, "n_stems": len(by_stem), "stem_size_median": float(np.median(sizes)) if sizes else 0,
            "stem_size_max": max(sizes) if sizes else 0,
            "stems_in_several_splits": sum(len({m["folder_split"] for m in ms}) > 1 for ms in by_stem.values()),
            "stems_in_several_classes": sum(len({m["class"] for m in ms}) > 1 for ms in by_stem.values()),
            "origs_in_several_stems": sum(len(v) > 1 for v in stems_of_orig.values()),
            "origs_matched": len(stems_of_orig), "stems_checked": checked, "stems_agree": agree, "stem_disagreements": disagree[:15],
            "n_groups": len(comp), "examples": [(st, sorted(m["rel"] for m in ms)[:4]) for st, ms in
                                                 sorted(by_stem.items(), key=lambda kv: -len(kv[1]))[:3]]}


# ------------------------------------------------------------------ audit + split CSVs

def audit_text(matches, info, rel_root, gstats):
    n = len(matches)
    by_m = Counter(m["method"] for m in matches)
    split_n = Counter(m["folder_split"] for m in matches)

    def leaks(key):
        where = defaultdict(set)
        for m in matches:
            if key(m) is not None:
                where[key(m)].add(m["folder_split"])
        test = [m for m in matches if m["folder_split"] == "test"]
        val = [m for m in matches if m["folder_split"] == "val"]
        t = [m for m in test if key(m) is not None and where[key(m)] & {"train", "val"}]
        v = [m for m in val if key(m) is not None and "train" in where[key(m)]]
        return test, t, val, v, {key(m) for m in test if key(m) is not None}

    test, leaked, val, val_leaked, test_groups = leaks(lambda m: m["rgroup"])
    _, leaked_h, _, _, _ = leaks(lambda m: m["orig_group"] if m["orig_path"] else None)
    conflicts = [m for m in matches if m["orig_path"] and m["class"] != m["orig_class"]]
    agree = [m["hash_vs_emb_agree"] for m in matches if m["hash_vs_emb_agree"] is not None]
    g = gstats
    L = ["LEAK AUDIT: the augmented MOD release", "=" * 78, f"Folder: {rel_root}",
         f"Images: {n}  (" + ", ".join(f"{s} {split_n[s]}" for s in ("train", "val", "test")) + ")",
         "", "1. Each released image traced to the original photo it was made from:",
         f"  identical file          {by_m['same file']}",
         f"  hash (flip/rotation)    {by_m['hash']}   (dHash distance <= {THRESHOLD})",
         f"  embedding               {by_m['embedding']}   ({info['embed']} cosine >= tau = {info['tau']}; different photos: "
         f"median {info['null_median']}, tau = their {TAU_PERCENTILE}th percentile)"
         if info["tau"] is not None else "  embedding               not used (--embed none)",
         f"  unmatched               {by_m['unmatched']}"]
    if agree:
        L.append(f"  check: where both methods apply, the embedding picks the same original as the hash in "
                 f"{sum(agree)} of {len(agree)} images ({100 * sum(agree) / len(agree):.1f}%)")
    L += ["", "2. File names (Keras <prefix>_<index>_<random>.jpg, prefix = the original):"
          + ("" if g["names"] else "  NOT USED (--no-names)"),
          f"  {g['n_stems']} name stems, images per stem: median {g['stem_size_median']:.0f}, max {g['stem_size_max']}; "
          f"stems in more than one split folder: {g['stems_in_several_splits']}; in more than one class: "
          f"{g['stems_in_several_classes']}",
          f"  check: of {g['stems_checked']} stems with 2+ matched images, {g['stems_agree']} point to a single "
          f"original photo" + (f" ({100 * g['stems_agree'] / g['stems_checked']:.1f}%)" if g["stems_checked"] else ""),
          f"  of {g['origs_matched']} matched originals, {g['origs_in_several_stems']} are matched by images of more than "
          f"one stem (the authors augmented that photo under several names, or a stem is not one photo)"]
    L += [f"    disagrees: {st} -> {og}" for st, og in g["stem_disagreements"][:5]]
    L += [f"  example stem {st}: " + ", ".join(os.path.basename(r) for r in rs) for st, rs in g["examples"]]
    L += [f"  joined groups (names + matched originals): {g['n_groups']}"]
    L += ["", f"3. Released test images whose group also has images in released Training/Validation: "
          f"{len(leaked)} of {len(test)} ({100 * len(leaked) / max(len(test), 1):.1f}%)",
          f"  (hash/embedding matches alone find {len(leaked_h)}; that count misses the unmatched images)",
          f"  the {len(test)} test images come from {len(test_groups)} groups (= original photos)",
          f"Released validation images whose group also has images in Training: {len(val_leaked)} of {len(val)} "
          f"({100 * len(val_leaked) / max(len(val), 1):.1f}%)",
          f"Released label differs from the label of the matched original: {len(conflicts)}"]
    L += [f"  {m['rel']} [{m['class']}] <- {m['orig_path']} [{m['orig_class']}] ({m['method']})" for m in conflicts[:15]]
    if by_m["unmatched"] > 0.05 * n:
        nm = sum(1 for m in matches if m["rsource"].startswith("name:"))
        L += ["", f"NOTE: {by_m['unmatched']} images ({100 * by_m['unmatched'] / n:.0f}%) are not matched to one of our "
              f"originals by hash/embedding; {nm} of them are in groups with no matched original at all (grouped by "
              f"name only). In rel_v1 those groups are split 70/15/15 by group."]
    unmatched = [m for m in matches if m["method"] == "unmatched"]
    if unmatched:
        L += ["", "Unmatched (first 10):"]
        L += [f"  {m['rel']}  hash distance {m['hash_dist']}, best cosine {m['cos']}" for m in unmatched[:10]]
    summary = {"images": n, "per_split": dict(split_n), "match_methods": dict(by_m), "tau": info["tau"],
               "test": len(test), "test_leaked": len(leaked), "test_leaked_hash_only": len(leaked_h),
               "test_photos": len(test_groups), "val": len(val), "val_leaked": len(val_leaked),
               "label_conflicts": len(conflicts), "names": g["names"], "name_stems": g["n_stems"],
               "name_check": [g["stems_agree"], g["stems_checked"]], "groups": g["n_groups"],
               "hash_embedding_agreement": round(sum(agree) / len(agree), 4) if agree else None}
    return "\n".join(L), summary


def write_split_csvs(matches, work, seed=0):
    os.makedirs(work, exist_ok=True)
    fields = ["path", "class", "group", "split", "source", "match"]
    groups = defaultdict(list)
    for m in matches:
        groups[m["rgroup"]].append(m)
    # rel_v1: a group with matched originals goes to their (majority) split in v1; the rest 70/15/15 by group
    v1, free = {}, []
    mixed = 0
    for gi, ms in groups.items():
        sp = Counter(m["orig_split"] for m in ms if m["orig_split"])
        if sp:
            v1[gi] = sp.most_common(1)[0][0]
            mixed += len(sp) > 1
        else:
            free.append(gi)
    assign = mgs.assign_splits([groups[gi] for gi in free], {"train": 0.70, "val": 0.15, "test": 0.15}, seed)
    for k, gi in enumerate(free):
        v1[gi] = assign[k]

    csvs = {}
    for name, split_of in (("rel_shipped", lambda m: m["folder_split"]), ("rel_v1", lambda m: v1[m["rgroup"]])):
        p = os.path.join(work, f"{name}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows({"path": m["path"], "class": m["class"], "group": f"r{m['rgroup']}", "split": split_of(m),
                         "source": m["rsource"], "match": m["method"]} for m in matches)
        csvs[name] = p
    with open(os.path.join(work, "released_match.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["released", "class", "folder_split", "name_stem", "group", "original", "original_class",
                    "original_split", "method", "hash_distance", "cosine", "rel_v1_split"])
        for m in matches:
            w.writerow([m["rel"], m["class"], m["folder_split"], m["stem"], m["rgroup"], m["orig_path"],
                        m["orig_class"], m["orig_split"], m["method"], m["hash_dist"], m["cos"], v1[m["rgroup"]]])
    return csvs, {"groups_with_mixed_v1_splits": mixed, "groups_without_original": len(free)}


def main():
    ap = argparse.ArgumentParser(description="Trace the augmented MOD release to the original photos and write "
                                             "the rel_shipped / rel_v1 split CSVs")
    ap.add_argument("--data", required=True, help="Original MOD folder (the files listed in --split)")
    ap.add_argument("--split", required=True, help="Our split v1 CSV")
    ap.add_argument("--released", required=True, help="Folder with the augmented release")
    ap.add_argument("--work", required=True, help="Output folder for the CSVs and the audit")
    ap.add_argument("--embed", default="dinov2_small", choices=["dinov2_small", "random_cnn", "none"])
    ap.add_argument("--no-names", action="store_true", help="Do not group released images by file name")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rel_root = os.path.abspath(args.released)
    matches, info = match(os.path.abspath(args.data), args.split, rel_root, embed=args.embed)
    gstats = build_groups(matches, names=not args.no_names)
    text, summary = audit_text(matches, info, args.released, gstats)
    _, extra = write_split_csvs(matches, args.work, args.seed)
    summary.update(extra)
    text += (f"\n\nrel_v1: {extra['groups_without_original']} groups without a matched original split 70/15/15; "
             f"{extra['groups_with_mixed_v1_splits']} groups join originals from different v1 splits (majority used)")
    with open(os.path.join(args.work, "released_audit.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(args.work, "released_audit.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  wrote rel_shipped.csv, rel_v1.csv, released_match.csv, released_audit.txt/.json to {args.work}")


if __name__ == "__main__":
    main()
