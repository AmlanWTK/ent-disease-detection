"""
make_release.py - Build the paper's data release in release/ (file names, hashes, predictions; NO images).

What the paper promises ("the group split, image hashes, predictions and code are released"):

  release/
    README.md                      what each file is, licences, how to use the split
    REPRODUCE.md                   every number in the paper -> the script that makes it and the file it lands in
    mod_split_v1.csv               the 501 original MOD photographs (Kaggle download): path, class, photo group, split
    mod_hashes.csv                 their flip/rotation-invariant dHash (8 orientations, central 80%) and MD5
    released_mod_to_photo.csv      every image of the authors' augmented release -> its original photograph, how it
                                   was matched, and its side in the regrouped split (from released_mod.py)
    predictions/<model>.csv        per-image test predictions of the models in the paper (path, true, pred, p_*)
    MANIFEST.json                  file list with SHA-256, sizes and the git commit the release was built from

Checks before writing (the build stops if one fails): no image or model files, no absolute home paths, no e-mail
addresses, and every CSV path is relative.

Needs the MOD photos (for the hashes) and the trained models' predictions, so run it on the training PC:
    python scripts/make_release.py
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# models whose test predictions are reported in the paper: (source folder pattern, release name)
PRED_SOURCES = [
    ("models/mouth_mod_v*/test_predictions.csv", None),                       # honest benchmark v1-v9
    ("models/paper_leak/*/test_predictions.csv", "paper_leak_{}"),            # leak experiment protocols
    ("results/paper/sweep/runs/*/test_predictions.csv", "sweep_{}"),          # architecture x seed sweep
    ("results/paper/cv_benchmark/runs/*/test_predictions.csv", "cv_{}"),      # repeated group CV
    ("results/paper/sweep_v1c/runs/*/test_predictions.csv", "sweep_v1c_{}"),  # sweep on split v1c (primary)
    ("results/paper/leak_v1c/runs/*/test_predictions.csv", "leak_v1c_{}"),    # our augmentation, group split v1c
    ("results/paper/rashid_repro_v1c/runs/*/test_predictions.csv", "authors_recipe_v1c_{}"),
    ("results/paper/v9c/test_predictions.csv", "mouth_mod_v9c"),             # final model on split v1c
    ("results/paper/external/zenodo/predictions_*.csv", "external_{}"),      # Sri Lankan photos (IDs only)
    ("results/paper/external/zenodo_v1c/predictions_*.csv", "external_{}"),  # split-v1c models, Sri Lankan photos
    ("results/paper/leak_v1c_6cls/runs/*/test_predictions.csv", "leak_v1c_{}"),  # 6-class split-v1c checks (S18)
    ("results/paper/cv_benchmark_v1c/runs/*/test_predictions.csv", "cv_v1c_{}"),  # CV with split-v1c groups
]
FORBIDDEN_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".pt", ".pth", ".onnx", ".zip"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HOME_PATH = re.compile(r"([A-Za-z]:\\Users\\|/Users/|/home/)[^\s,\"]+")


TEXT_EXT = (".csv", ".md", ".json", ".txt")


def sha256(path):
    """SHA-256 of the file; text files with line endings normalised to LF, so the manifest verifies on Windows and
    Unix checkouts alike (git may convert line endings on checkout)."""
    with open(path, "rb") as f:
        data = f.read()
    if path.lower().endswith(TEXT_EXT):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def rel_path(p):
    return p.replace("\\", "/")


def copy_csv(src, dst, drop_cols=()):
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0
    cols = [c for c in rows[0] if c not in drop_cols]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            for c in ("path", "released", "original"):
                if r.get(c):
                    r[c] = rel_path(r[c])
                    if os.path.isabs(r[c]) or re.match(r"^[A-Za-z]:/", r[c]):
                        r[c] = os.path.basename(r[c])
            w.writerow(r)
    return len(rows)


def check(release):
    problems = []
    for dirpath, _, files in os.walk(release):
        for fn in files:
            p = os.path.join(dirpath, fn)
            if os.path.splitext(fn)[1].lower() in FORBIDDEN_EXT:
                problems.append(f"forbidden file type: {p}")
                continue
            with open(p, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            if HOME_PATH.search(text):
                problems.append(f"absolute home path in {p}: {HOME_PATH.search(text).group(0)[:60]}")
            for m in EMAIL.finditer(text):
                if not m.group(0).endswith(("example.com", "anthropic.com")):
                    problems.append(f"e-mail address in {p}: {m.group(0)}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--out", default="release")
    ap.add_argument("--no-hashes", action="store_true", help="skip hashing (no MOD photos on this machine)")
    ap.add_argument("--update", action="store_true",
                    help="start from the existing release/ and replace only what can be rebuilt on this machine "
                         "(keeps the hashes and predictions made elsewhere)")
    args = ap.parse_args()

    out = args.out
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    if args.update and os.path.isdir(out):
        shutil.copytree(out, tmp)
        for fn in ("MANIFEST.json", "VERIFY.md"):      # rebuilt below / written by verify_release.py
            if os.path.exists(os.path.join(tmp, fn)):
                os.remove(os.path.join(tmp, fn))
    os.makedirs(os.path.join(tmp, "predictions"), exist_ok=True)

    n_split = copy_csv(args.split, os.path.join(tmp, "mod_split_v1.csv"))
    print(f"[release] split: {n_split} photographs")

    # split v1c (primary), the copy links that define it and the photos it moved
    v1c = os.path.join(os.path.dirname(args.split), "..", "split_v1c", "split.csv")
    if os.path.exists(v1c):
        print(f"[release] split v1c: {copy_csv(v1c, os.path.join(tmp, 'mod_split_v1c.csv'))} photographs")
    for src, dst in (("results/paper/split_v1c/copy_links.csv", "mod_copy_links.csv"),
                     ("results/paper/split_v1c/moves.csv", "mod_split_v1c_moves.csv")):
        if os.path.exists(src):
            print(f"[release] {dst}: {copy_csv(src, os.path.join(tmp, dst))} rows")

    # Sri Lankan patient-leak splits (photo IDs and patient groups only), made on the training PC
    zl = sorted(glob.glob(os.path.join("data", "external", "zenodo_leak", "*_s*.csv")))
    if zl:
        os.makedirs(os.path.join(tmp, "sri_lanka_splits"), exist_ok=True)
        for src in zl:
            with open(src, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            with open(os.path.join(tmp, "sri_lanka_splits", os.path.basename(src)), "w", newline="",
                      encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["photo", "class", "patient_group", "split"])
                for r in rows:
                    w.writerow([os.path.splitext(os.path.basename(rel_path(r["path"])))[0], r["class"], r["group"],
                                r["split"]])
        print(f"[release] Sri Lankan splits: {len(zl)} files")

    # Sri Lankan photos re-uploaded in the Roboflow collection, and those that reached v6 (IDs only)
    ov = os.path.join("results", "paper", "external", "v6_overlap", "overlap.json")
    if os.path.exists(ov):
        with open(ov) as f:
            d = json.load(f)
        hits = {}
        for p in d["pairs"]:
            if p["copy"]:
                k = os.path.splitext(p["sri_lanka"])[0]
                hits[k] = hits.get(k, 0) + 1
        v6 = os.path.join(os.path.dirname(ov), "v6_training_photos.json")
        in_v6 = set(json.load(open(v6))["photos"]) if os.path.exists(v6) else set()
        with open(os.path.join(tmp, "sri_lanka_roboflow_overlap.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["photo", "patient", "verified_copies_in_roboflow", "in_v6_training"])
            for k in sorted(hits):
                w.writerow([k, "-".join(k.split("-")[:2]), hits[k], k in in_v6])
            for k in sorted(in_v6 - set(hits)):
                w.writerow([k, "-".join(k.split("-")[:2]), 0, True])
        print(f"[release] Roboflow overlap: {len(set(hits) | in_v6)} Sri Lankan photos")

    # Kaggle "Oral Diseases" audit: copy groups and cross-label pairs (file names only; licence "Unknown", no images)
    ko = os.path.join("results", "paper", "kaggle_oral")
    if os.path.exists(os.path.join(ko, "groups.csv")):
        os.makedirs(os.path.join(tmp, "kaggle_oral_diseases"), exist_ok=True)
        for fn in ("groups.csv", "cross_class_pairs.csv"):
            if os.path.exists(os.path.join(ko, fn)):
                n_k = copy_csv(os.path.join(ko, fn), os.path.join(tmp, "kaggle_oral_diseases", fn))
                print(f"[release] Kaggle Oral Diseases {fn}: {n_k} rows")

    rt = os.path.join("results", "paper", "results_table.csv")
    if os.path.exists(rt):
        shutil.copy2(rt, os.path.join(tmp, "results_table.csv"))

    if not args.no_hashes:
        import make_group_split as mgs
        from PIL import Image, ImageOps
        with open(args.split, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(tmp, "mod_hashes.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["path", "md5"] + [f"dhash_{i}" for i in range(8)])
            for r in rows:
                p = os.path.join(args.data, r["path"].replace("\\", os.sep).replace("/", os.sep))
                with Image.open(p) as im:
                    hs = mgs.dihedral_dhashes(ImageOps.exif_transpose(im).convert("RGB"), 0.8)
                w.writerow([rel_path(r["path"]), mgs.md5_of(p)] + [f"{int(h):016x}" for h in hs])
        print(f"[release] hashes: {len(rows)} photographs")

    rm = os.path.join("results", "paper", "leak", "released_match.csv")
    if os.path.exists(rm):
        print(f"[release] released-MOD matches: {copy_csv(rm, os.path.join(tmp, 'released_mod_to_photo.csv'))} images")
    # add each released image's side in the release regrouped by split v1c (the paper's primary comparison), from the
    # split file the sweep trained on (make_split_v1c.py: images follow their source photo's v1c partition; images
    # matched to no original keep their v1 side)
    rp = os.path.join(tmp, "released_mod_to_photo.csv")
    rv = os.path.join("data", "mouth", "leak_experiment", "rel_v1c.csv")
    if os.path.exists(rp) and os.path.exists(rv):
        def tail(p):
            p = rel_path(p)
            return p[p.index("Teeth_Dataset/"):] if "Teeth_Dataset/" in p else p
        with open(rv, newline="", encoding="utf-8") as f:
            side = {tail(r["path"]): r["split"] for r in csv.DictReader(f)}
        with open(rp, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cols = [c for c in rows[0] if c != "rel_v1c_split"] + ["rel_v1c_split"]
        for r in rows:
            r["rel_v1c_split"] = side.get(tail(r["released"]), "")
        with open(rp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"[release] regrouped by v1c: {sum(1 for r in rows if r['rel_v1c_split'])} of {len(rows)} images")

    n_pred = 0
    for pattern, name in PRED_SOURCES:
        for src in sorted(glob.glob(pattern)):
            model = os.path.basename(os.path.dirname(src))
            if os.path.basename(src).startswith("predictions_"):          # external: one file per model and view
                model = os.path.splitext(os.path.basename(src))[0][len("predictions_"):]
            out_name = name.format(model) if name and "{}" in name else (name or model)
            dst = os.path.join(tmp, "predictions", out_name + ".csv")
            copy_csv(src, dst)
            n_pred += 1
    print(f"[release] predictions: {n_pred} models")

    for doc in ("README.md", "REPRODUCE.md"):
        src = os.path.join(REPO, "docs", "release", doc)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(tmp, doc))

    problems = check(tmp)
    if problems:
        print("[release] NOT written, fix these first:")
        for p in problems[:30]:
            print("   ", p)
        sys.exit(1)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    manifest = {"commit": commit, "files": {}}
    for dirpath, _, files in os.walk(tmp):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            manifest["files"][rel_path(os.path.relpath(p, tmp))] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    with open(os.path.join(tmp, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    print(f"[release] written to {out}/ ({len(manifest['files'])} files); checks passed")


if __name__ == "__main__":
    main()
