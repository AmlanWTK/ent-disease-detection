"""Sampling list and labelling sheets for an independent specialist review of the Sri Lankan photographs.

Design (docs/specialist_review/PROTOCOL.md):
  - every oral-cancer photograph (category OCA) among the 2,986 evaluated photographs, and
  - a random sample of the other three categories (healthy, benign, OPMD), --per-category each, at most one photograph
    per patient where the category has enough patients,
  - drawn with a fixed seed, so the list can be re-created exactly.
Each photograph gets a neutral review ID (SR-0001 ...) in random order. Reviewers see only the ID and the image:
the original file name is hidden because its prefix gives the category away (e.g. "C-" photographs are almost all
healthy). The key linking IDs to file names and categories stays with the coordinator until all labels are in.

Run on the computer that holds the dataset (the PC):
  python scripts/specialist_sample.py                      # writes the list, key and sheets
  python scripts/specialist_sample.py --copy-images        # also copies the sampled photos, renamed to their IDs
  python scripts/specialist_sample.py --make-tool          # one folder + zip per reviewer: browser tool and photos
  python scripts/specialist_sample.py --stand-in           # code check without the label file (not for use)

Writes (git-ignored, under data/specialist_review/):
  key_PRIVATE.csv          review_id, image name, patient, category, stratum   -- do NOT give to reviewers
  sheet_reviewer_A.csv     review_id + empty answer columns (also .xlsx with drop-down lists if openpyxl is present)
  sheet_reviewer_B.csv     the same IDs in a different order
  images/SR-0001.jpg ...   (--copy-images) only for reviewers whose own access to the dataset has been approved
  reviewer_A/, reviewer_A.zip, reviewer_B/ ...  (--make-tool) open_me.html (scripts/specialist_tool_template.html with
                           that reviewer's IDs and order), images/ and a short read-me; the reviewer opens open_me.html
                           in a browser, answers are saved in the browser and downloaded as review_answers_<A|B>.csv
and the counts only to results/paper/specialist_review/sample_summary.md (safe to commit).
"""
import argparse
import csv
import glob
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from external_extra import CATS, load_labels, patient, stand_in  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "results/paper/external/zenodo/predictions_mouth_mod_v9_dinov2_base_x10_whole.csv"
OUT = ROOT / "data/specialist_review"
SUMMARY = ROOT / "results/paper/specialist_review/sample_summary.md"
ANSWER_COLS = ["category", "specific_diagnosis", "confidence_1to5", "image_adequate", "comments"]
CHOICES = {"category": ["Healthy", "Benign", "OPMD", "Oral cancer", "Cannot assess"],
           "confidence_1to5": ["1", "2", "3", "4", "5"], "image_adequate": ["Yes", "No"]}


def sample(names, cat_of, per_cat, seed):
    rng = random.Random(seed)
    chosen = [(n, "all oral cancer") for n in sorted(names) if cat_of[n] == "OCA"]
    for c in ("Healthy", "Benign", "OPMD"):
        by_pat = defaultdict(list)
        for n in sorted(names):
            if cat_of[n] == c:
                by_pat[patient(n)].append(n)
        pats = sorted(by_pat)
        rng.shuffle(pats)
        if len(pats) >= per_cat:                       # one photo per patient
            picked = [rng.choice(sorted(by_pat[p])) for p in pats[:per_cat]]
            stratum = f"{c}: random, one photo per patient"
        else:                                          # not enough patients: one each, then fill at random
            picked = [rng.choice(sorted(by_pat[p])) for p in pats]
            rest = sorted(set(n for p in pats for n in by_pat[p]) - set(picked))
            rng.shuffle(rest)
            picked += rest[:per_cat - len(picked)]
            stratum = f"{c}: random, all {len(pats)} patients then extra photos"
        chosen += [(n, stratum) for n in picked]
    order = list(range(len(chosen)))
    rng.shuffle(order)
    return [(f"SR-{i + 1:04d}", *chosen[j]) for i, j in enumerate(order)]


def write_sheet(path, ids):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id"] + ANSWER_COLS)
        for i in ids:
            w.writerow([i] + [""] * len(ANSWER_COLS))
    try:
        from openpyxl import Workbook
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        return False
    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    ws.append(["review_id"] + ANSWER_COLS)
    for i in ids:
        ws.append([i] + [""] * len(ANSWER_COLS))
    for k, opts in CHOICES.items():
        col = chr(ord("A") + 1 + ANSWER_COLS.index(k))
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(ids) + 1}")
    ws.freeze_panes = "B2"
    for col, wdt in zip("ABCDEF", (11, 16, 30, 16, 16, 40)):
        ws.column_dimensions[col].width = wdt
    wb.save(str(path).replace(".csv", ".xlsx"))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="Imagewise_Data.csv (searched under data/external if omitted)")
    ap.add_argument("--images", help="folder holding the Sri Lankan photographs (searched under data/external)")
    ap.add_argument("--per-category", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--copy-images", action="store_true")
    ap.add_argument("--make-tool", action="store_true", help="build a browser labelling tool per reviewer")
    ap.add_argument("--reviewers", default="A,B", help="reviewer letters for --make-tool")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--stand-in", action="store_true", help="code check: categories guessed from saved targets")
    ap.add_argument("--dummy-images", action="store_true", help="with --stand-in: grey placeholder photos for testing")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(PRED, newline="", encoding="utf-8")))
    names = [r["name"] for r in rows]
    if args.stand_in:
        cat_of, out = stand_in(rows), OUT / "stand_in"
    else:
        lab = args.labels or next(iter(glob.glob(str(ROOT / "data/external/**/Imagewise_Data.csv"), recursive=True)), None)
        if not lab:
            sys.exit("Imagewise_Data.csv not found; pass --labels")
        cat_of, out = load_labels(lab), OUT
    missing = [n for n in names if not cat_of.get(n)]
    if missing:
        sys.exit(f"{len(missing)} photos without a category, e.g. {missing[:3]}")

    s = sample(names, cat_of, args.per_category, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "key_PRIVATE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "image_name", "patient", "category", "stratum"])
        for rid, n, st in s:
            w.writerow([rid, n, patient(n), cat_of[n], st])
    ids = [rid for rid, _, _ in s]
    xa = write_sheet(out / "sheet_reviewer_A.csv", ids)
    ids_b = ids[:]
    random.Random(args.seed + 1).shuffle(ids_b)
    write_sheet(out / "sheet_reviewer_B.csv", ids_b)

    files = {}
    if (args.copy_images or args.make_tool) and not args.dummy_images:
        root = Path(args.images) if args.images else ROOT / "data/external"
        for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG"):
            for p in root.rglob(f"*.{ext}"):
                if "specialist_review" not in p.parts:
                    files.setdefault(p.stem, p)
        miss = [n for _, n, _ in s if n not in files]
        if miss:
            sys.exit(f"{len(miss)} sampled photos not found under {root}, e.g. {miss[:3]}; pass --images")

    def put_images(folder):
        folder.mkdir(parents=True, exist_ok=True)
        ext = {}
        for rid, n, _ in s:
            if args.dummy_images:
                from PIL import Image, ImageDraw
                im = Image.new("RGB", (1200, 900), (120 + int(rid[-2:]) % 60, 90, 90))
                ImageDraw.Draw(im).text((40, 40), f"{rid} (dummy)", fill=(255, 255, 255))
                im.save(folder / f"{rid}.jpg"); ext[rid] = ".jpg"
            else:
                suf = files[n].suffix.lower()
                shutil.copyfile(files[n], folder / f"{rid}{suf}")   # bytes only: no file name or dates
                ext[rid] = suf
        return ext

    if args.copy_images:
        put_images(out / "images")
        print(f"[sample] copied {len(s)} photos to {out / 'images'}")

    if args.make_tool:
        import json
        tpl = (Path(__file__).parent / "specialist_tool_template.html").read_text(encoding="utf-8")
        a, b = tpl.index("/*CONFIG*/") + len("/*CONFIG*/"), tpl.index("/*END*/")
        orders = {"A": ids, "B": ids_b}
        for k, letter in enumerate([x.strip() for x in args.reviewers.split(",") if x.strip()]):
            order = orders.get(letter)
            if order is None:
                order = ids[:]
                random.Random(args.seed + 1 + k).shuffle(order)
            d = out / f"reviewer_{letter}"
            if d.exists():
                shutil.rmtree(d)
            ext = put_images(d / "images")
            cfg = json.dumps({"reviewer": letter, "ids": order, "ext": {i: e for i, e in ext.items() if e != ".jpg"}})
            (d / "open_me.html").write_text(tpl[:a] + cfg + tpl[b:], encoding="utf-8")
            (d / "READ_ME_FIRST.txt").write_text(
                "1. Unzip this folder (do not open the files inside the zip directly).\r\n"
                "2. Double-click open_me.html. It opens in your web browser (Chrome, Edge, Firefox or Safari).\r\n"
                "3. Read the first page, click Start, and label each photograph.\r\n"
                "   Your answers are saved in that browser: close it any time and reopen open_me.html to continue.\r\n"
                "4. At the end click 'Download my answers' and email the file review_answers_" + letter + ".csv\r\n"
                "   to the coordinator. Then please delete this folder.\r\n"
                "No internet connection is needed; nothing is sent anywhere.\r\n", encoding="utf-8")
            if not args.no_zip:
                shutil.make_archive(str(d), "zip", root_dir=out, base_dir=d.name)
            print(f"[sample] reviewer {letter}: {d}" + ("" if args.no_zip else f" and {d}.zip"))

    n_pat = len({patient(n) for _, n, _ in s})
    counts = defaultdict(int)
    for _, n, st in s:
        counts[st] += 1
    L = ["# Specialist review: sample", "",
         f"{len(s)} photographs of {n_pat} patients, drawn from the 2,986 evaluated photographs with seed {args.seed} "
         f"(scripts/specialist_sample.py; {args.per_category} per non-cancer category)."
         + (" **STAND-IN categories: code check only.**" if args.stand_in else ""), "",
         "| Stratum | Photographs |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(counts.items())] + [
         "", "Reviewers see neutral IDs (SR-0001 ...) in random order, a different order for each reviewer; the key "
         "linking IDs to photographs stays with the coordinator until all labels are in."]
    summ = SUMMARY if not args.stand_in else out / "sample_summary.md"
    summ.parent.mkdir(parents=True, exist_ok=True)
    summ.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:-2]))
    print(f"[sample] wrote {out}/key_PRIVATE.csv, sheet_reviewer_A/B.csv" + (" and .xlsx" if xa else
          " (install openpyxl for .xlsx sheets with drop-down lists)") + f"; summary {summ}")


if __name__ == "__main__":
    main()
