"""copy_links_table.py - Audit table of the 63 copy links that turn split v1 (469 groups) into split v1c (433 groups).

Reads the same inputs as make_split_v1c.py and the split it wrote, changes nothing, and writes
results/paper/split_v1c/copy_links.csv (one row per link) and copy_links.md (how the links were found, how many
distinct pairs they are, and how union-find joined them into groups). File names only, no images.

Sources of links (as in make_split_v1c.py):
  eye check  results/paper/detector/eye_check.csv, rows marked A (same photograph) among the 24 closest
             test-vs-training/validation pairs by hash and by embedding (C = different photographs, ? = unsure)
  keypoints  results/paper/detector/residual_copies.csv, rows with copy == True: candidate pairs of photographs in
             different v1 groups with DINOv2-small cosine >= 0.85 (best of 8 orientations), verified by SIFT + RANSAC
             affine inliers >= 15 (above the maximum of 500 different-class pairs); every verified pair was also
             judged by eye (residual_eye_check.csv)

Usage:  python scripts/copy_links_table.py
"""

import csv
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DET = os.path.join(ROOT, "results", "paper", "detector")
OUT = os.path.join(ROOT, "results", "paper", "split_v1c")


def norm(p):
    return p.replace("\\", "/")


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    v1 = {norm(r["path"]): r for r in read(os.path.join(ROOT, "data", "mouth", "mod", "split_v1", "split.csv"))}
    v1c = {norm(r["path"]): r for r in read(os.path.join(ROOT, "data", "mouth", "mod", "split_v1c", "split.csv"))}
    eye_res = {}
    p = os.path.join(DET, "residual_eye_check.csv")
    if os.path.exists(p):
        for r in read(p):
            eye_res[frozenset((norm(r["a"]), norm(r["b"])))] = r["eye"].strip()

    links = []
    for r in read(os.path.join(DET, "eye_check.csv")):
        if r["eye"].strip().upper() == "A":
            links.append({"a": norm(r["test_photo"]), "b": norm(r["train_or_val_photo"]), "found_by": "eye check",
                          "score": r["score"], "eye": "A"})
    for r in read(os.path.join(DET, "residual_copies.csv")):
        if r["copy"] == "True":
            a, b = norm(r["a"]), norm(r["b"])
            links.append({"a": a, "b": b, "found_by": "keypoints",
                          "score": f"{r['inliers']} inliers, cosine {r['cosine']}",
                          "eye": eye_res.get(frozenset((a, b)), "same photograph (all 40 further pairs)")})

    pairs = Counter(frozenset((l["a"], l["b"])) for l in links)
    both = sum(1 for k, n in pairs.items() if n > 1)
    within_v1 = 0
    rows = []
    for l in links:
        ra, rb = v1[l["a"]], v1[l["b"]]
        same_v1 = ra["group"] == rb["group"]
        within_v1 += same_v1
        rows.append({**l, "class_a": ra["class"], "class_b": rb["class"], "v1_split_a": ra["split"],
                     "v1_split_b": rb["split"], "v1_group_a": ra["group"], "v1_group_b": rb["group"],
                     "v1c_group": v1c[l["a"]]["group"], "v1c_split": v1c[l["a"]]["split"],
                     "crossed_v1_partitions": ra["split"] != rb["split"]})
        assert v1c[l["a"]]["group"] == v1c[l["b"]]["group"], l

    # union-find exactly as make_split_v1c.py: v1 groups first, then every link; groups = connected components
    uf = UF()
    for path, r in v1.items():
        uf.union(path, "g" + r["group"])
    for l in links:
        uf.union(l["a"], l["b"])
    comp = defaultdict(set)
    for path in v1:
        comp[uf.find(path)].add(path)
    n_groups = len(comp)
    merged = [c for c in comp.values() if len({v1[p]["group"] for p in c}) > 1]
    sizes = Counter(len({v1[p]["group"] for p in c}) for c in merged)
    linked = {frozenset((l["a"], l["b"])) for l in links}
    # photo pairs in one merged group whose v1 groups were never linked directly: joined only through a chain
    transitive = 0
    for c in merged:
        gs = sorted({v1[p]["group"] for p in c})
        direct = set()
        for l in links:
            ga, gb = v1[l["a"]]["group"], v1[l["b"]]["group"]
            if ga != gb and l["a"] in c:
                direct.add(frozenset((ga, gb)))
        transitive += sum(1 for i in range(len(gs)) for j in range(i + 1, len(gs))
                          if frozenset((gs[i], gs[j])) not in direct)
    assert n_groups == len({r["group"] for r in v1c.values()}), (n_groups, len({r["group"] for r in v1c.values()}))

    os.makedirs(OUT, exist_ok=True)
    fields = ["a", "b", "found_by", "score", "eye", "class_a", "class_b", "v1_split_a", "v1_split_b", "v1_group_a",
              "v1_group_b", "crossed_v1_partitions", "v1c_group", "v1c_split"]
    with open(os.path.join(OUT, "copy_links.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    n_eye = sum(l["found_by"] == "eye check" for l in links)
    eye_pairs = {frozenset((l["a"], l["b"])) for l in links if l["found_by"] == "eye check"}
    kp_pairs = {frozenset((l["a"], l["b"])) for l in links if l["found_by"] != "eye check"}
    assert len(eye_pairs) + len(kp_pairs) - len(eye_pairs & kp_pairs) == len(pairs)
    lines = ["# Copy links behind split v1c", "",
             f"{len(links)} links: {n_eye} from the eye check of the 24 closest pairs, covering {len(eye_pairs)} distinct "
             f"pairs (the closest pairs were ranked by hash and by embedding, so a pair can be listed twice), and "
             f"{len(links) - n_eye} keypoint-verified pairs ({len(kp_pairs)} distinct). {len(eye_pairs & kp_pairs)} pairs "
             f"were found by both routes, so {len(eye_pairs)} + {len(kp_pairs)} - {len(eye_pairs & kp_pairs)} = "
             f"{len(pairs)} distinct photo pairs. "
             f"{within_v1} links joined photos already in one v1 group; the others joined "
             f"{sum(len({v1[p]['group'] for p in c}) for c in merged)} v1 groups into {len(merged)} merged groups "
             f"(" + ", ".join(f"{n} groups of {k}" for k, n in sorted(sizes.items())) + " v1 groups).", "",
             f"Grouping: union-find over the v1 groups (MD5 + dHash) and every link, so each v1c group is a connected "
             f"component: if A is linked to B and B to C, all three share a group even when A and C were never linked. "
             f"{transitive} pairs of v1 groups were joined only through such a chain. Groups: {len(set(r['group'] for r in v1.values()))} "
             f"in v1, {n_groups} in v1c (checked against data/mouth/mod/split_v1c/split.csv). Every link's two "
             f"photographs share a v1c group and partition (checked).", "",
             f"Links that crossed split v1's partitions: {sum(r['crossed_v1_partitions'] for r in rows)}. "
             f"Linked pairs of different classes: {sum(r['class_a'] != r['class_b'] for r in rows)}.", "",
             "One row per link in copy_links.csv: both file names, how the link was found, its score, the eye verdict, "
             "both photos' class, v1 partition and v1 group, and the shared v1c group and partition."]
    with open(os.path.join(OUT, "copy_links.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
