"""verify_release.py - Check the released split manifests and counts, using only the files in release/.

Anyone can run this without the images. It checks that:
  1. every file matches the SHA-256 in MANIFEST.json (text files compared with LF line endings);
  2. split v1 and split v1c each list the same 501 photographs once, with one partition per photograph and every
     photo group inside one partition; v1c only merges v1 groups, and moves.csv lists exactly the photos it moved;
  3. no two photographs in different partitions of split v1c are within the copy threshold of the flip/rotation-
     invariant hash (dHash of the central 80%, Hamming distance <= 6 over the 8 orientations);
  4. every verified copy link joins two photographs of the same class, in the same v1c group and partition, and the
     links reduce to the stated number of distinct pairs;
  5. in the authors' augmented release, every test-folder image has a training-folder image derived from the same
     photograph, and the regrouped split puts all images of one photograph in one partition;
  6. in the Sri Lankan patient-level splits (if present), no patient group is in more than one partition;
  7. every external prediction file covers the same photographs, and the patient counts match;
  8. the counts stated in the paper match the files (EXPECTED below).
Exit code 0 when every check passes. Writes the report to stdout and, with --out, to a Markdown file.

Usage:  python scripts/verify_release.py [--release release] [--out release/VERIFY.md]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

# numbers stated in the paper (manuscript and supplement)
EXPECTED = {
    "photographs": 501, "v1 groups": 469, "v1c groups": 433,
    "v1 train/val/test": (351, 76, 74), "v1c train/val/test": (366, 73, 62), "v1c moved photos": 18,
    "copy links": 63, "eye-check links": 13, "eye-check distinct pairs": 12, "keypoint pairs": 50,
    "pairs found both ways": 10, "distinct copy pairs": 52, "v1 groups merged": 66, "merged groups": 30,
    "released images": 5143, "released test images": 1028, "released test images with a training sibling": 1028,
    "external photographs": 2986, "external patients": 714, "Sri Lankan patient groups": 651,
    "Roboflow overlap photos": 71, "Roboflow overlap patients": 53, "v6 photos": 7, "v6 patients": 4,
}
HASH_COPY = 6


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def patient(photo):
    return "-".join(photo.split("-")[:2])


class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def check(self, ok, what, detail=""):
        self.lines.append(f"| {'pass' if ok else '**FAIL**'} | {what} | {detail} |")
        self.failed += not ok

    def expect(self, name, got):
        want = EXPECTED[name]
        self.check(got == want, f"{name}: paper says {want}", f"files give {got}")


def groups_ok(rows):
    where = defaultdict(set)
    for r in rows:
        where[r["group"]].add(r["split"])
    return sum(len(v) > 1 for v in where.values()), len(where)


def counts(rows):
    return tuple(sum(r["split"] == s for r in rows) for s in ("train", "val", "test"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--release", default="release")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    R = args.release
    rep = Report()

    # 1. manifest
    man = json.load(open(os.path.join(R, "MANIFEST.json")))
    bad = []
    for name, info in man["files"].items():
        p = os.path.join(R, name)
        if not os.path.exists(p):
            bad.append(f"missing {name}")
            continue
        data = open(p, "rb").read()
        if p.lower().endswith((".csv", ".md", ".json", ".txt")):      # as make_release.py: LF-normalised text
            data = data.replace(b"\r\n", b"\n")
        h = hashlib.sha256(data).hexdigest()
        if h != info["sha256"]:
            bad.append(f"changed {name}")
    extra = [os.path.relpath(p, R).replace(os.sep, "/") for p in glob.glob(os.path.join(R, "**", "*"), recursive=True)
             if os.path.isfile(p)]
    extra = [p for p in extra if p not in man["files"] and p not in ("MANIFEST.json", "VERIFY.md")]
    rep.check(not bad and not extra, "every file matches MANIFEST.json (SHA-256)",
              "; ".join(bad + [f"unlisted {e}" for e in extra])[:300] or f"{len(man['files'])} files, commit "
              f"{man.get('commit', '')[:10]}")

    # 2. splits
    v1, v1c = read(os.path.join(R, "mod_split_v1.csv")), read(os.path.join(R, "mod_split_v1c.csv"))
    for name, rows in (("v1", v1), ("v1c", v1c)):
        paths = [r["path"] for r in rows]
        rep.check(len(paths) == len(set(paths)), f"split {name}: each photograph listed once", f"{len(paths)} rows")
        crossing, n = groups_ok(rows)
        rep.check(crossing == 0, f"split {name}: every photo group in one partition", f"{crossing} of {n} groups cross")
    rep.expect("photographs", len(v1))
    rep.check({r["path"]: r["class"] for r in v1} == {r["path"]: r["class"] for r in v1c},
              "splits v1 and v1c list the same photographs with the same classes")
    rep.expect("v1 groups", groups_ok(v1)[1])
    rep.expect("v1c groups", groups_ok(v1c)[1])
    rep.expect("v1 train/val/test", counts(v1))
    rep.expect("v1c train/val/test", counts(v1c))
    g1, g1c = {r["path"]: r["group"] for r in v1}, {r["path"]: r["group"] for r in v1c}
    into = defaultdict(set)
    for p in g1:
        into[g1[p]].add(g1c[p])
    rep.check(all(len(v) == 1 for v in into.values()), "split v1c only merges v1 groups (never splits one)")
    s1, s1c = {r["path"]: r["split"] for r in v1}, {r["path"]: r["split"] for r in v1c}
    moved = {p for p in s1 if s1[p] != s1c[p]}
    mv = read(os.path.join(R, "mod_split_v1c_moves.csv"))
    rep.check(moved == {r["path"] for r in mv} and all(s1[r["path"]] == r["from"] and s1c[r["path"]] == r["to"]
                                                        for r in mv),
              "mod_split_v1c_moves.csv lists exactly the photographs whose partition changed")
    rep.expect("v1c moved photos", len(moved))

    # 3. hashes across v1c partitions
    hs = {r["path"]: [int(r[f"dhash_{i}"], 16) for i in range(8)] for r in read(os.path.join(R, "mod_hashes.csv"))}
    rep.check(set(hs) == set(s1c), "mod_hashes.csv covers every photograph of the split")
    paths = sorted(hs)
    close = []
    for i, a in enumerate(paths):
        ha = hs[a][0]
        for b in paths[i + 1:]:
            if s1c[a] == s1c[b]:
                continue
            d = min(bin(ha ^ hb).count("1") for hb in hs[b])
            if d <= HASH_COPY:
                close.append((a, b, d))
    rep.check(not close, f"no two photographs in different v1c partitions within hash distance {HASH_COPY}",
              ", ".join(f"{a}~{b} ({d})" for a, b, d in close[:5]) or f"{len(paths) * (len(paths) - 1) // 2} pairs")

    # 4. copy links
    links = read(os.path.join(R, "mod_copy_links.csv"))
    rep.expect("copy links", len(links))
    eye = [frozenset((l["a"], l["b"])) for l in links if l["found_by"] == "eye check"]
    kp = [frozenset((l["a"], l["b"])) for l in links if l["found_by"] != "eye check"]
    rep.expect("eye-check links", len(eye))
    rep.expect("eye-check distinct pairs", len(set(eye)))
    rep.expect("keypoint pairs", len(set(kp)))
    rep.expect("pairs found both ways", len(set(eye) & set(kp)))
    rep.expect("distinct copy pairs", len(set(eye) | set(kp)))
    bad = [l for l in links if not (g1c[l["a"]] == g1c[l["b"]] and s1c[l["a"]] == s1c[l["b"]])]
    rep.check(not bad, "every copy link lies inside one v1c group and partition", f"{len(bad)} links fail")
    cls = {r["path"]: r["class"] for r in v1}
    rep.check(all(cls[l["a"]] == cls[l["b"]] for l in links), "every copy link joins photographs of the same class")
    merged = defaultdict(set)
    for p in g1:
        merged[g1c[p]].add(g1[p])
    m = [v for v in merged.values() if len(v) > 1]
    rep.expect("v1 groups merged", sum(len(v) for v in m))
    rep.expect("merged groups", len(m))

    # 5. the authors' augmented release
    rel = read(os.path.join(R, "released_mod_to_photo.csv"))
    rep.expect("released images", len(rel))
    test = [r for r in rel if r["folder_split"] == "test"]
    rep.expect("released test images", len(test))
    train_by_group = {r["group"] for r in rel if r["folder_split"] == "train" and r["group"] not in ("", "-1")}
    rep.expect("released test images with a training sibling",
               sum(r["group"] in train_by_group for r in test if r["group"] not in ("", "-1")))
    where = defaultdict(set)
    for r in rel:
        if r.get("rel_v1_split") and r["group"] not in ("", "-1"):
            where[r["group"]].add(r["rel_v1_split"])
    rep.check(all(len(v) == 1 for v in where.values()),
              "release regrouped by split v1: all images of one photograph in one partition",
              f"{sum(len(v) > 1 for v in where.values())} of {len(where)} photographs cross")
    if "rel_v1c_split" in rel[0]:
        # images of one photograph (same release group) and of one v1c copy group must share a partition
        where = defaultdict(set)
        for r in rel:
            key = g1c.get(r["original"]) if r["original"] in g1c else "r" + r["group"]
            where[key].add(r["rel_v1c_split"])
            where["r" + r["group"]].add(r["rel_v1c_split"])
        rep.check(all(r["rel_v1c_split"] for r in rel) and all(len(v) == 1 for v in where.values()),
                  "release regrouped by split v1c: every image placed, and all images of one photograph or copy "
                  "group in one partition",
                  f"{sum(len(v) > 1 for v in where.values())} of {len(where)} groups cross; "
                  f"train/val/test {tuple(sum(r['rel_v1c_split'] == s for r in rel) for s in ('train', 'val', 'test'))}")

    # 6. Sri Lankan patient-level splits
    zl = sorted(glob.glob(os.path.join(R, "sri_lanka_splits", "*.csv")))
    if zl:
        for p in zl:
            rows = read(p)
            pg = defaultdict(set)
            for r in rows:
                pg[r["patient_group"]].add(r["split"])
            cross = sum(len(v) > 1 for v in pg.values())
            name = os.path.basename(p)
            if name == os.path.basename(zl[0]):
                rep.expect("Sri Lankan patient groups", len(pg))
            if name.startswith("patient"):
                rep.check(cross == 0, f"Sri Lankan {name}: no patient group in more than one partition",
                          f"{len(rows)} photos, {len(pg)} patient groups")
            else:
                rep.check(cross > 0, f"Sri Lankan {name} (split by photo, the leaky protocol): patients do cross",
                          f"{cross} of {len(pg)} patient groups on more than one side")
    else:
        rep.check(True, "Sri Lankan patient-level splits", "not in this release yet (built on the training PC)")

    # 7. external predictions
    ext = sorted(glob.glob(os.path.join(R, "predictions", "external_*.csv")))
    names = [tuple(sorted(r["name"] for r in read(p))) for p in ext]
    rep.check(len(ext) > 0 and len(set(names)) == 1, "every external prediction file covers the same photographs",
              f"{len(ext)} files")
    if ext:
        rep.expect("external photographs", len(names[0]))
        rep.expect("external patients", len({patient(n) for n in names[0]}))

    # 8. Roboflow overlap
    ov = os.path.join(R, "sri_lanka_roboflow_overlap.csv")
    if os.path.exists(ov):
        rows = read(ov)
        rep.expect("Roboflow overlap photos", len(rows))
        rep.expect("Roboflow overlap patients", len({r["patient"] for r in rows}))
        v6 = [r for r in rows if r["in_v6_training"] == "True"]
        rep.expect("v6 photos", len(v6))
        rep.expect("v6 patients", len({r["patient"] for r in v6}))
        if ext:
            gone = {r["photo"] for r in rows} - set(names[0])
            rep.check(True, "overlap photos among the 2,986 evaluated",
                      f"{len(rows) - len(gone)} of {len(rows)}" + (f" (not evaluated: {', '.join(sorted(gone))})"
                                                                  if gone else ""))

    head = ["# Release verification", "", f"Release: `{R}/`. {rep.failed} check(s) failed.", "",
            "| Result | Check | Detail |", "|---|---|---|"]
    text = "\n".join(head + rep.lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
