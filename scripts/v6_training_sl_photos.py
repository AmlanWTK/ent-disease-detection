"""List the Sri Lankan photographs whose Roboflow re-uploads were in v6's training rows (names only, no images).

Reads data/mouth/mod/split_v2/split.csv (rows with split == 'extra' are v6's 628 external training images; crops are
named <folder>__<path parts>) and keeps those whose Roboflow name stem (before "_jpg.rf.") is a Sri Lankan photo
name, taken from the saved external predictions. Writes results/paper/external/v6_overlap/v6_training_photos.json,
which scripts/external_exclusion.py uses for the four-patient sensitivity check.
"""
import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "data/mouth/mod/split_v2/split.csv"
NAMES = ROOT / "results/paper/external/zenodo/predictions_honest_6cls_whole.csv"
OUT = ROOT / "results/paper/external/v6_overlap/v6_training_photos.json"


def stem(n):
    return re.split(r"_(?:jpe?g|png)\.rf\.", os.path.basename(n.replace("\\", "/")), flags=re.I)[0].lower()


def main():
    sl = {r["name"].lower(): r["name"] for r in csv.DictReader(open(NAMES))}
    rows, hits = 0, {}
    with open(V2, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("split") != "extra":
                continue
            rows += 1
            st = stem(os.path.basename(r["path"].replace("\\", "/")).split("__")[-1])
            if st in sl:
                hits.setdefault(sl[st], 0)
                hits[sl[st]] += 1
    photos = sorted(hits)
    patients = sorted({"-".join(p.split("-")[:2]) for p in photos})
    res = {"v6_extra_rows": rows, "rows_from_sri_lanka": sum(hits.values()), "photos": photos,
           "rows_per_photo": hits, "patients": patients}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
