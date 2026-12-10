"""make_split_v1c.py - Split v1c: split v1 with every verified copy group kept inside one partition.

Split v1 (data/mouth/mod/split_v1/split.csv) grouped photos by MD5 and dHash. A later keypoint search
(scripts/residual_copies.py) and two eye checks found further edited copies (crops, colour changes) that crossed
partitions: 12 of the 74 test photos have a copy in training or validation. Split v1c merges those links into the
groups and moves each group that spans partitions into one partition, changing nothing else:

  - a group that touches training goes wholly to training;
  - otherwise a group that touches validation goes wholly to validation.

So no test photo has a verified copy outside the test set, and the test set is split v1's test set minus its copied
photos. Copy links = eye_check.csv rows marked A + residual_copies.csv rows with copy == True (the same union used by
sensitivity_clean.py).

Writes data/mouth/mod/split_v1c/split.csv (same columns as v1; group = merged group id) and split_summary.txt, and
results/paper/split_v1c/moves.csv + summary.md (paths and counts only, no images).

Usage:  python scripts/make_split_v1c.py
"""
import argparse
import csv
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORDER = ("train", "val", "test")


def norm(p):
    return p.replace("\\", "/")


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
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--split", default=os.path.join(ROOT, "data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--eye", default=os.path.join(ROOT, "results", "paper", "detector", "eye_check.csv"))
    ap.add_argument("--residual", default=os.path.join(ROOT, "results", "paper", "detector", "residual_copies.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "mouth", "mod", "split_v1c"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "paper", "split_v1c"))
    ap.add_argument("--rel-v1", nargs="*", default=[os.path.join(ROOT, "data", "mouth", "leak_experiment", "rel_v1.csv"),
                                                    os.path.join(ROOT, "data", "mouth", "leak_experiment_mac", "rel_v1.csv")],
                    help="Regrouped-release CSVs to convert; rel_v1c.csv is written beside each")
    args = ap.parse_args()

    with open(args.split, newline="") as f:
        rows = list(csv.DictReader(f))
    by_path = {norm(r["path"]): r for r in rows}
    uf = UF()
    for r in rows:                                   # v1 groups (MD5 + dHash)
        uf.union(norm(r["path"]), "g" + r["group"])
    links = []
    with open(args.eye, newline="") as f:
        links += [(r["test_photo"], r["train_or_val_photo"], "eye check") for r in csv.DictReader(f)
                  if r["eye"].strip().upper() == "A"]
    with open(args.residual, newline="") as f:
        links += [(r["a"], r["b"], "keypoints") for r in csv.DictReader(f) if r["copy"] == "True"]
    missing = set()
    for a, b, _ in links:
        a, b = norm(a), norm(b)
        for p in (a, b):
            if p not in by_path:
                missing.add(p)
        if a in by_path and b in by_path:
            uf.union(a, b)
    if missing:
        print(f"[warn] {len(missing)} linked photos not in split v1 (dropped duplicates?): {sorted(missing)[:5]}")

    members = defaultdict(list)
    for r in rows:
        members[uf.find(norm(r["path"]))].append(r)
    gid = {root: i for i, root in enumerate(sorted(members, key=lambda k: min(norm(r["path"]) for r in members[k])))}

    moves, out_rows = [], []
    for root, rs in members.items():
        parts = {r["split"] for r in rs}
        target = next(s for s in ORDER if s in parts)
        for r in rs:
            new = target
            if new != r["split"]:
                moves.append({"path": norm(r["path"]), "class": r["class"], "from": r["split"], "to": new})
            out_rows.append({"path": r["path"], "class": r["class"], "group": gid[root], "split": new})
    out_rows.sort(key=lambda r: (ORDER.index(r["split"]), r["path"]))

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.out, "split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "group", "split"])
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(args.results, "moves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "from", "to"])
        w.writeheader()
        w.writerows(sorted(moves, key=lambda m: m["path"]))

    # checks: every group in one partition; no test photo linked outside test
    part_of = {norm(r["path"]): r["split"] for r in out_rows}
    gparts = defaultdict(set)
    for r in out_rows:
        gparts[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in gparts.values()), "a group spans partitions"
    cross = [(a, b) for a, b, _ in links if norm(a) in part_of and norm(b) in part_of
             and part_of[norm(a)] != part_of[norm(b)]]
    assert not cross, cross

    classes = sorted({r["class"] for r in rows})
    v1 = Counter((r["split"], r["class"]) for r in rows)
    vc = Counter((r["split"], r["class"]) for r in out_rows)
    lines = ["# Split v1c: split v1 with verified copy groups kept in one partition", "",
             f"Photos: {len(out_rows)}. Copy links used: {len(links)} "
             f"({sum(1 for l in links if l[2] == 'eye check')} eye check, "
             f"{sum(1 for l in links if l[2] == 'keypoints')} keypoint-verified; overlapping pairs counted twice). "
             f"Groups: {len(set(r['group'] for r in rows))} in v1, {len(gparts)} in v1c. "
             f"Photos moved: {len(moves)} ({', '.join(f'{k} {v}' for k, v in sorted(Counter(m['from'] + ' -> ' + m['to'] for m in moves).items()))}).",
             "", "| Partition | " + " | ".join(classes) + " | Total v1 | Total v1c |",
             "|---|" + "---|" * (len(classes) + 2)]
    for s in ORDER:
        cells = [f"{v1[(s, c)]} → {vc[(s, c)]}" if v1[(s, c)] != vc[(s, c)] else str(vc[(s, c)]) for c in classes]
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {sum(v1[(s, c)] for c in classes)} | "
                     f"{sum(vc[(s, c)] for c in classes)} |")
    lines += ["", "Checks passed: every group lies in one partition; no verified copy link crosses partitions.",
              "Moved photos are listed in moves.csv."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.results, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(args.out, "split_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)

    # our photo-level split as a leak_experiment-style CSV (honest_v1c.csv beside each rel_v1 CSV)
    for rel in args.rel_v1:
        d = os.path.dirname(rel)
        if os.path.isdir(d):
            with open(os.path.join(d, "honest_v1c.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "class", "group", "split", "source"])
                for r in out_rows:
                    w.writerow([r["path"], r["class"], r["group"], r["split"], r["path"]])

    # regrouped release on split v1c: each released image follows its source photo's v1c partition
    vc_of = {norm(r["path"]): r["split"] for r in out_rows}
    for rel in args.rel_v1:
        if not os.path.exists(rel):
            print(f"[rel_v1c] {rel} not found: skipped")
            continue
        with open(rel, newline="") as f:
            rr = list(csv.DictReader(f))
            fields = list(rr[0].keys())
        changed = 0
        for r in rr:
            new = vc_of.get(norm(r["source"]), r["split"])     # unmatched name groups keep their rel_v1 split
            changed += new != r["split"]
            r["split"] = new
        dst = os.path.join(os.path.dirname(rel), "rel_v1c.csv")
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rr)
        c = Counter(r["split"] for r in rr)
        msg = (f"rel_v1c ({os.path.relpath(dst, ROOT)}): {len(rr)} released images, {changed} change partition; "
               f"train {c['train']} / val {c['val']} / test {c['test']}")
        print("[rel_v1c] " + msg)
        with open(os.path.join(args.results, "summary.md"), "a", encoding="utf-8") as f:
            f.write("\n" + msg + "\n")


if __name__ == "__main__":
    main()
