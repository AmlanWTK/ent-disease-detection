"""
smart_om_leak.py - Does a split by photo instead of by patient inflate results on SMART-OM (331 people, up to 8 photos)?

Follows docs/smart_om_plan.md, which was written before any result. Data: SMART-OM.zip (Figshare 31341790) extracted
anywhere under data/external/smart_om. Images stay local; only counts and statistics go to results/.

Part A (no training): file and patient counts, copies filed under two IDs, and how many test photos share their patient
with training when the dataset authors' split procedure (80:20 by image) is repeated 1,000 times.
Part B (training): 5-fold cross-validation by photo and by patient, so both score every photo; DINOv2-base, the same
recipe as the other experiments; AUROC gap with a paired bootstrap over patients.

Finished runs are skipped, so it can be stopped and restarted. Each model's weights are deleted once its predictions
are saved (30 x 350 MB); --keep-models keeps them.

Usage (repo root):
    python scripts/smart_om_leak.py --audit-only       # part A, minutes, no GPU
    python scripts/smart_om_leak.py                    # part B, 30 runs
    python scripts/smart_om_leak.py --summary-only     # rebuild the table from finished runs
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_group_split as mgs  # noqa: E402

NATURES = {"01. normal": "normal", "02. variation from normal": "variation", "03. opmd": "opmd",
           "04. oral cancer": "cancer"}
SEVERITY = {"normal": 0, "variation": 1, "opmd": 2, "cancer": 3}
PUBLISHED = {"normal": 2145, "variation": 179, "opmd": 125, "cancer": 20}
PUBLISHED_PATIENTS = 331
EXTS = (".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff", ".bmp")
FOLDS, PROTOCOLS = 5, ("photo", "patient")
TAG = "[smart_om]"
SMITA = re.compile(r"^SMITA\s*(\d+)(?:-(\d+))?[\s_-]+([RW])(?=[\s_-]|$)", re.I)   # SMITA00024-1_R_VT, SMITA00127-R_UL
PLAIN = re.compile(r"^(\d{1,2})\s*-\s*[A-Z]{2}\d*$", re.I)                       # "5 - DT"


# ---------------------------------------------------------------- data

def find_root(base):
    for d, subs, _ in os.walk(base):
        subs[:] = [s for s in subs if s != "__MACOSX"]
        if sum(s.lower() in NATURES for s in subs) == len(NATURES):
            return d
    return None


def person_of(stem):
    """(person, group) of a file name, or None. person = number + suffix + location. group = the number alone, so two
    people who share a number are kept together: that can only make the split by patient stricter."""
    m = SMITA.match(stem)
    if m:
        n = int(m.group(1))
        return f"{n}{'-' + m.group(2) if m.group(2) else ''}_{m.group(3).upper()}", f"G{n:04d}"
    m = PLAIN.match(stem)
    return (f"{int(m.group(1))}_plain", f"G{int(m.group(1)):04d}") if m else None


def load_rows(root):
    """One row per unannotated photo: <category>/01. Unannotated/<region>/<name>. person is None without an ID."""
    rows = []
    for nat_dir in sorted(os.listdir(root)):
        nature = NATURES.get(nat_dir.lower())
        base = os.path.join(root, nat_dir, "01. Unannotated")
        if nature is None:
            continue
        if not os.path.isdir(base):
            sys.exit(f"{TAG} folder not found: {base}")
        for d, subs, files in os.walk(base):
            subs.sort()
            for fn in sorted(files):
                if fn.startswith("._") or not fn.lower().endswith(EXTS):
                    continue
                stem, ext = os.path.splitext(fn)
                who = person_of(stem) or (None, None)
                region = os.path.relpath(d, base).replace("\\", "/").split("/")[0]
                copy = stem if who[0] else f"{stem}_{ext[1:].lower()}"      # "Ca 2.jpg" and "Ca 2.png" both exist
                rows.append({"abs": os.path.join(d, fn), "name": fn, "nature": nature, "region": region,
                             "person": who[0], "patient": who[1],
                             "class": "normal" if nature == "normal" else "abnormal",
                             "path": f"{nature}/{region}/{copy}.jpg"})
    return rows


def metadata_ids(base):
    """Number of subjects in the dataset's own metadata sheet. Reads the SMITA IDs only, nothing else."""
    for d, _, files in os.walk(base):
        for fn in files:
            if "metadata" in fn.lower() and fn.lower().endswith(".xlsx") and not fn.startswith(("~", ".")):
                with zipfile.ZipFile(os.path.join(d, fn)) as z:
                    text = "".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist()
                                   if n == "xl/sharedStrings.xml" or n.startswith("xl/worksheets/sheet"))
                return sorted({t.strip() for t in re.findall(r">\s*(SMITA[^<]*\d[^<]*)<", text, re.I)})
    return []


class Joiner:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return 0
        self.p[max(a, b)] = min(a, b)
        return 1


def make_small_copies(rows, cache, short=512):
    """Upright copies, short side 512 px, for speed. Returns sha256 of each original and the dHash of each copy."""
    from PIL import Image, ImageOps
    dup = [p for p, k in Counter(r["path"].lower() for r in rows).items() if k > 1]
    if dup:
        sys.exit(f"{TAG} {len(dup)} photos share category, region and name, e.g. {dup[0]}")
    index = os.path.join(cache, "index.json")
    have = {}
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            have = json.load(f)

    def one(r):
        dst = os.path.join(cache, *r["path"].split("/"))
        size = os.path.getsize(r["abs"])
        if have.get(r["path"], {}).get("size") == size and os.path.exists(dst):
            return
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(r["abs"], "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        with Image.open(r["abs"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        s = short / min(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        im.save(dst + ".tmp", "JPEG", quality=95)
        os.replace(dst + ".tmp", dst)
        have[r["path"]] = {"size": size, "sha": sha, "dhash": str(mgs.dihedral_dhashes(im, 0.8)[0])}

    os.makedirs(cache, exist_ok=True)
    try:
        with ThreadPoolExecutor(4) as ex:
            for k, _ in enumerate(ex.map(one, rows), 1):
                if k % 500 == 0:
                    print(f"  prepared {k}/{len(rows)}", flush=True)
    finally:
        with open(index, "w", encoding="utf-8") as f:
            json.dump(dict(have), f)
    return have


def one_per_photo(rows, info):
    """Byte-identical files are kept once, under their most serious category."""
    best = {}
    for r in rows:
        k = info[r["path"]]["sha"]
        if k not in best or SEVERITY[r["nature"]] > SEVERITY[best[k]["nature"]]:
            best[k] = r
    keep = {id(r) for r in best.values()}
    return [r for r in rows if id(r) in keep]


def join_copies(files, rows, info, cache, work, thr=6):
    """files = every file with an ID, rows = one per photo. Joins groups that share a byte-identical file or a pair
    confirmed in <work>/same_photo_pairs.csv (columns a, b). Near-identical photos of two groups go to a page for a
    person to look at; the hash alone joins nobody."""
    from PIL import Image
    J = Joiner({r["patient"] for r in files})
    by_sha = defaultdict(list)
    for r in files:
        by_sha[info[r["path"]]["sha"]].append(r)
    same = [g for g in by_sha.values() if len(g) > 1]
    joined = sum(J.join(g[0]["patient"], r["patient"]) for g in same for r in g[1:])

    def gray(path):
        with Image.open(os.path.join(cache, *path.split("/"))) as im:
            return np.asarray(im.convert("L").resize((48, 48)), float).ravel()
    H = np.array([int(info[r["path"]]["dhash"]) for r in rows], dtype=np.uint64)
    pairs = []
    for i in range(len(rows) - 1):
        d = np.asarray(mgs.popcount64(H[i] ^ H[i + 1:]))
        for j in np.flatnonzero(d <= thr):
            a, b = rows[i], rows[i + 1 + int(j)]
            if J.find(a["patient"]) != J.find(b["patient"]):
                c = float(np.corrcoef(gray(a["path"]), gray(b["path"]))[0, 1])
                pairs.append((round(c, 3), int(d[j]), a["path"], b["path"]))
    pairs.sort(reverse=True)
    with open(os.path.join(work, "near_pairs.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("pixel_correlation", "hash_distance", "a", "b")] + pairs)
    with open(os.path.join(work, "near_pairs.html"), "w", encoding="utf-8") as f:
        f.write("<meta charset=utf-8><title>Same photo?</title><style>body{font:15px sans-serif;margin:20px}"
                "img{height:300px;margin-right:8px}</style><h1>Is it the same photo?</h1><p>Local use only. Two mouths "
                "that only look alike do not count.</p>")
        for n, (c, h, a, b) in enumerate(pairs, 1):
            f.write(f"<h3>Pair {n}</h3><p>{a}<br>{b}<br>pixel correlation {c}, hash distance {h}</p>"
                    + "".join(f'<img loading=lazy src="img512/{quote(p)}">' for p in (a, b)))
    confirmed = os.path.join(work, "same_photo_pairs.csv")
    n_conf = 0
    if os.path.exists(confirmed):
        pat = {r["path"]: r["patient"] for r in files}
        with open(confirmed, newline="", encoding="utf-8-sig") as f:
            for p in csv.DictReader(f):
                n_conf += 1
                joined += J.join(pat[p["a"]], pat[p["b"]])
    for r in files:
        r["patient"] = J.find(r["patient"])
    kinds = Counter(" + ".join(sorted({r["nature"] for r in g}, key=SEVERITY.get)) for g in same)
    return {"identical_file_groups": len(same), "identical_files_by_labels": dict(kinds),
            "near_pairs_two_groups": len(pairs), "confirmed_pairs": n_conf, "groups_joined": joined}


# ---------------------------------------------------------------- folds

def deal(units, stratum, k, rng):
    """Deals units into k parts, evenly within each stratum."""
    by = defaultdict(list)
    for u in units:
        by[stratum[u]].append(u)
    part, n = {}, rng.randrange(k)
    for s in sorted(by):
        us = sorted(by[s])
        rng.shuffle(us)
        for u in us:
            part[u] = n % k
            n += 1
    return part


def make_folds(rows, protocol, seed):
    """Per fold, {path: train / val / test}. Validation = 1/8 of the non-test part, made like the test fold."""
    if protocol == "photo":
        unit = {r["path"]: r["path"] for r in rows}
        stratum = {r["path"]: f"{r['nature']}|{r['region']}" for r in rows}
    else:
        unit = {r["path"]: r["patient"] for r in rows}
        worst = defaultdict(int)
        for r in rows:
            worst[r["patient"]] = max(worst[r["patient"]], SEVERITY[r["nature"]])
        stratum = {p: str(w) for p, w in worst.items()}
    rng = random.Random(seed)
    fold = deal(list(stratum), stratum, FOLDS, rng)
    out = []
    for k in range(FOLDS):
        val = deal([u for u in stratum if fold[u] != k], stratum, 8, rng)
        out.append({p: "test" if fold[u] == k else "val" if val[u] == 0 else "train" for p, u in unit.items()})
    return out


def overlap(rows, info, n_seeds=1000):
    """The authors' procedure: 80:20 by image, stratified by category and region (single-image strata go to
    training), repeated with many seeds. All files are used, as in their code; shares are of photos with a patient ID."""
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[(r["nature"], r["region"])].append(i)
    ids = {p: i for i, p in enumerate(sorted({r["person"] for r in rows if r["person"]}))}
    pat = np.array([ids.get(r["person"], len(ids)) for r in rows])           # last number = no ID
    known = pat < len(ids)
    shas = {}
    sha = np.array([shas.setdefault(info[r["path"]]["sha"], len(shas)) for r in rows])
    abn = np.array([r["class"] == "abnormal" for r in rows])
    res = defaultdict(list)
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        test = np.zeros(len(rows), bool)
        for g in by.values():
            if len(g) > 1:
                x = 0.2 * len(g)
                n = int(x) + (rng.random() < x - int(x))
                test[rng.permutation(g)[:n]] = True
        any_tr = np.bincount(pat[~test], minlength=len(ids) + 1) > 0
        abn_tr = np.bincount(pat[~test & abn], minlength=len(ids) + 1) > 0
        ta = test & abn & known
        res["test_photos"].append(int(test.sum()))
        res["test_photos_patient_in_training_pct"].append(100 * float(any_tr[pat[test & known]].mean()))
        res["identical_file_in_training_and_test"].append(int(np.isin(sha[test], sha[~test]).sum()))
        if ta.any():
            res["abnormal_test_photos"].append(int(ta.sum()))
            res["abnormal_test_photos_with_abnormal_photo_of_same_patient_in_training_pct"].append(
                100 * float(abn_tr[pat[ta]].mean()))
    return {k: {"median": round(float(np.median(v)), 1), "min": round(min(v), 1), "max": round(max(v), 1)}
            for k, v in res.items()}


# ---------------------------------------------------------------- training

def done(out):
    return all(os.path.exists(os.path.join(out, f)) for f in ("metrics.json", "test_predictions.csv"))


def run_all(rows, plan, args, cache):
    todo = [x for x in plan if not done(x["out"])]
    print(f"\n{TAG} {len(plan)} runs, {len(plan) - len(todo)} already done", flush=True)
    t0, in_row = time.time(), 0
    for n, x in enumerate(todo, 1):
        print(f"\n{TAG} {n}/{len(todo)}: {x['name']}", flush=True)
        with open(x["csv"], "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "class", "group", "split"])
            w.writerows([r["path"], r["class"], r["patient"], x["where"][r["path"]]] for r in rows)
        cmd = [sys.executable, os.path.join(REPO, "src", "mouth", "train_classifier.py"), "--data", cache,
               "--split", x["csv"], "--out", x["out"], "--arch", "dinov2_base", "--img", "224", "--epochs", "30",
               "--seed", str(x["seed"]), "--lr", "3e-4", "--backbone-lr-mult", "0.1", "--grad-checkpoint",
               "--note", f"SMART-OM leakage: folds by {x['protocol']}, seed {x['seed']}, fold {x['fold'] + 1}"]
        if args.gpu_mem_fraction > 0:
            cmd += ["--gpu-mem-fraction", str(args.gpu_mem_fraction)]
        rc = subprocess.run(cmd + shlex.split(args.train_args)).returncode
        if rc != 0 or not done(x["out"]):
            in_row += 1
            print(f"{TAG} {x['name']} FAILED (exit code {rc}); run the script again to retry", flush=True)
            if in_row == 3:
                print(f"{TAG} 3 failures in a row: stopping")
                return
            continue
        in_row = 0
        if not args.keep_models:
            for fn in os.listdir(x["out"]):
                if fn.endswith((".pt", ".onnx", ".onnx.data")):
                    os.remove(os.path.join(x["out"], fn))
        el = (time.time() - t0) / 3600
        print(f"{TAG} {n}/{len(todo)} done, {el:.1f} h so far, about {el / n * (len(todo) - n):.1f} h left", flush=True)


# ---------------------------------------------------------------- statistics

def read_preds(x, idx):
    """Row number, P(abnormal) and predicted-abnormal of every test photo of one run; checked against the fold."""
    I, S, P = [], [], []
    with open(os.path.join(x["out"], "test_predictions.csv"), newline="", encoding="utf-8") as f:
        for p in csv.DictReader(f):
            I.append(idx[p["path"].replace("\\", "/")])
            S.append(float(p["p_abnormal"]))
            P.append(p["pred"] == "abnormal")
    want = {idx[p] for p, s in x["where"].items() if s == "test"}
    if set(I) != want or len(I) != len(want):
        sys.exit(f"{TAG} {x['name']}: predictions do not match the fold (data changed?). Move that folder and rerun.")
    return np.array(I), np.array(S), np.array(P)


def summarize(rows, plan, seeds, boot=2000):
    idx = {r["path"]: i for i, r in enumerate(rows)}
    y = np.array([r["class"] == "abnormal" for r in rows])
    ids = {p: i for i, p in enumerate(sorted({r["patient"] for r in rows}))}
    pat = np.array([ids[r["patient"]] for r in rows])
    rng = np.random.default_rng(0)
    # row 0 = the data as they are; the others are bootstrap draws of patients. Same draws for everything.
    W = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=boot)])[:, pat]
    full = [s for s in seeds if all(done(x["out"]) for x in plan if x["seed"] == s)]
    if not full:
        return None
    per, pred = {}, {}
    for s in full:
        for proto in PROTOCOLS:
            aucs, hit = [], np.zeros(len(rows), bool)
            for x in (x for x in plan if x["seed"] == s and x["protocol"] == proto):
                I, S, P = read_preds(x, idx)
                hit[I] = P
                pos, neg = I[y[I]], I[~y[I]]
                sp, sn = S[y[I]][:, None], S[~y[I]][None, :]
                M = (sp > sn) + 0.5 * (sp == sn)
                wp, wn = W[:, pos], W[:, neg]
                with np.errstate(invalid="ignore", divide="ignore"):
                    aucs.append(((wp @ M) * wn).sum(1) / (wp.sum(1) * wn.sum(1)))
            tp, fn = W[:, y & hit].sum(1), W[:, y & ~hit].sum(1)
            fp, tn = W[:, ~y & hit].sum(1), W[:, ~y & ~hit].sum(1)
            sens, spec = tp / (tp + fn), tn / (tn + fp)
            per[proto, s] = {"auroc": np.nanmean(aucs, 0), "balanced_accuracy": (sens + spec) / 2,
                             "macro_f1": tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
                             "accuracy": (tp + tn) / (tp + tn + fp + fn), "sensitivity_abnormal": sens}
            pred[proto, s] = hit

    def ci(v):
        return {"value": round(float(v[0]), 4), "ci95": [round(float(q), 4) for q in np.nanpercentile(v[1:], [2.5, 97.5])]}
    out = {"seeds": full, "bootstrap": boot, "metrics": {}, "auroc_gap_per_repeat": {}}
    for m in ("auroc", "balanced_accuracy", "macro_f1", "accuracy", "sensitivity_abnormal"):
        a, b = (np.mean([per[p, s][m] for s in full], 0) for p in PROTOCOLS)
        out["metrics"][m] = {"photo": ci(a), "patient": ci(b), "gap": ci(a - b)}
    for s in full:
        out["auroc_gap_per_repeat"][s] = round(float(per["photo", s]["auroc"][0] - per["patient", s]["auroc"][0]), 4)
    # exploratory: abnormal photos with / without another abnormal photo of the same patient in training (photo folds)
    ex = {"with": [], "without": []}
    for s in full:
        for x in (x for x in plan if x["seed"] == s and x["protocol"] == "photo"):
            tr = {rows[idx[p]]["person"] for p, k in x["where"].items() if k == "train" and y[idx[p]]}
            for p, k in x["where"].items():
                i = idx[p]
                if k == "test" and y[i]:
                    ex["with" if rows[i]["person"] in tr else "without"].append((pred["photo", s][i], pred["patient", s][i]))
    out["exploratory_sensitivity"] = {
        k: {"photo_scores": len(v), "photo": round(float(np.mean([a for a, _ in v])), 4),
            "patient": round(float(np.mean([b for _, b in v])), 4)} for k, v in ex.items() if v}
    return out


# ---------------------------------------------------------------- reports

def save(folder, name, data, lines):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    with open(os.path.join(folder, name + ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n\nSaved to {os.path.join(folder, name)}.md / .json")


def audit_report(a):
    o = a["overlap_1000_seeds"]
    L = ["# SMART-OM: data check and patient overlap (part A, no training)", "",
         "| Category | Photos found | Published |", "|---|---|---|"]
    L += [f"| {k} | {a['photos'].get(k, 0)} | {v} |" for k, v in PUBLISHED.items()]
    L += [f"| all | {sum(a['photos'].values())} | {sum(PUBLISHED.values())} |", "",
          f"- Files without a patient ID: {a['files_without_id']} ({a['files_without_id_by_category']}). Left out of the "
          "patient shares below and of part B.",
          f"- Patients found from the file names: {a['persons']} (number + suffix + location); IDs in the dataset's "
          f"metadata sheet: {a['metadata_ids']}; published {PUBLISHED_PATIENTS}.",
          f"- Groups used for the split by patient: {a['patient_groups']} (people who share a number are kept together).",
          f"- Byte-identical files filed twice: {a['copies']['identical_file_groups']} photos "
          f"({a['copies']['identical_files_by_labels']}).",
          f"- Near-identical photos of two groups, to look at: {a['copies']['near_pairs_two_groups']}; confirmed: "
          f"{a['copies']['confirmed_pairs']}; groups joined: {a['copies']['groups_joined']}.", "",
          f"Part B uses {a['part_b']['photos']} different photos: {a['part_b']['normal']} normal, "
          f"{a['part_b']['abnormal']} abnormal ({a['part_b']['variation']} variation, {a['part_b']['opmd']} OPMD). Photos per "
          f"person: median {a['photos_per_person']['median']:g}, max {a['photos_per_person']['max']}. People with an "
          f"abnormal photo: {a['persons_with_abnormal']}; with two or more: {a['persons_with_2_abnormal']}.", "",
          "## The dataset authors' split procedure, repeated with 1,000 seeds", "",
          "80:20 by image, stratified by category and region. Not the authors' exact split, which cannot be rebuilt.", "",
          "| In the test part | Median | Range |", "|---|---|---|"]
    L += [f"| {k.replace('_pct', ' (%)').replace('_', ' ')} | {v['median']} | {v['min']} to {v['max']} |" for k, v in o.items()]
    return L


def result_report(r, n_seeds):
    names = {"auroc": "AUROC (primary)", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro F1",
             "accuracy": "Accuracy", "sensitivity_abnormal": "Sensitivity, abnormal"}
    c = lambda v: f"{v['value']:.3f} ({v['ci95'][0]:.3f} to {v['ci95'][1]:.3f})"  # noqa: E731
    L = ["# SMART-OM: split by photo vs split by patient (part B)", ""]
    if len(r["seeds"]) < n_seeds:
        L += [f"**INCOMPLETE: {len(r['seeds'])} of {n_seeds} repeats. Do not interpret yet (docs/smart_om_plan.md, "
              "Section 6).**", ""]
    L += [f"Normal vs abnormal, DINOv2-base, 5-fold cross-validation, repeats {', '.join(map(str, r['seeds']))}. Both "
          f"splits score every photo. 95% intervals: {r['bootstrap']} paired bootstrap draws of patients.", "",
          "| Measure | By photo | By patient | Gap |", "|---|---|---|---|"]
    L += [f"| {names[k]} | {c(v['photo'])} | {c(v['patient'])} | {c(v['gap'])} |" for k, v in r["metrics"].items()]
    L += ["", "AUROC gap in each repeat: " + ", ".join(f"seed {s} {g:+.3f}" for s, g in r["auroc_gap_per_repeat"].items()),
          "", "Exploratory: sensitivity on abnormal photos, by whether the same patient has another abnormal photo in "
          "training under the split by photo:", "",
          "| Another abnormal photo in training | Photo scores (all repeats) | Models split by photo | Models split by patient |",
          "|---|---|---|---|"]
    L += [f"| {'yes' if k == 'with' else 'no'} | {v['photo_scores']} | {v['photo']:.3f} | {v['patient']:.3f} |"
          for k, v in r["exploratory_sensitivity"].items()]
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "external", "smart_om"))
    ap.add_argument("--work", default=os.path.join("data", "external", "smart_om_work"), help="small copies, folds")
    ap.add_argument("--models", default=os.path.join("models", "smart_om_leak"))
    ap.add_argument("--results", default=os.path.join("results", "paper", "smart_om"))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--pairs-checked", action="store_true", help="the pairs in near_pairs.html were looked at")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--train-args", default="", help="extra options for train_classifier.py (tests only)")
    args = ap.parse_args()

    root = find_root(args.data)
    if root is None:
        sys.exit(f"{TAG} no folder with the four categories (01. Normal ... 04. Oral Cancer) under {args.data}")
    files = load_rows(root)
    lost = [r["name"] for r in files if not r["person"] and r["nature"] != "cancer"]
    if lost:
        sys.exit(f"{TAG} STOP: {len(lost)} non-cancer file names could not be read: {lost[:20]}")
    os.makedirs(args.work, exist_ok=True)
    cache = os.path.abspath(os.path.join(args.work, "img512"))
    print(f"{TAG} {len(files)} files; making small copies (first time only)...", flush=True)
    info = make_small_copies(files, cache)
    with_id = [r for r in files if r["person"]]
    rows = one_per_photo(with_id, info)
    copies = join_copies(with_id, rows, info, cache, args.work)
    meta = metadata_ids(args.data)
    if meta:
        got = {r["person"].split("_")[0].split("-")[0] for r in with_id}
        num = {str(int(re.search(r"\d+", t).group())) for t in meta}
        print(f"{TAG} metadata sheet: {len(meta)} IDs, first {meta[:3]}, last {meta[-3:]}")
        print(f"{TAG}   with an unusual form: {[t for t in meta if not re.fullmatch(r'SMITA[0-9]{5}', t)][:40]}")
        print(f"{TAG}   numbers in the sheet but not in the photos: {sorted(num - got, key=int)}")
        print(f"{TAG}   numbers in the photos but not in the sheet: {sorted(got - num, key=int)}")

    n_pp = Counter(r["person"] for r in rows)
    n_ab = Counter(r["person"] for r in rows if r["class"] == "abnormal")
    no_id = [r for r in files if not r["person"]]
    audit = {"photos": dict(Counter(r["nature"] for r in files)), "files_without_id": len(no_id),
             "files_without_id_by_category": dict(Counter(r["nature"] for r in no_id)),
             "persons": len({r["person"] for r in with_id}), "metadata_ids": len(meta),
             "patient_groups": len({r["patient"] for r in rows}),
             "photos_per_person": {"median": float(np.median(list(n_pp.values()))), "max": max(n_pp.values())},
             "persons_with_abnormal": len(n_ab), "persons_with_2_abnormal": sum(v > 1 for v in n_ab.values()),
             "part_b": {"photos": len(rows), **{k: sum(k in (r["class"], r["nature"]) for r in rows)
                                                for k in ("normal", "abnormal", "variation", "opmd")}},
             "copies": copies, "overlap_1000_seeds": overlap(files, info)}
    save(args.results, "smart_om_audit", audit, audit_report(audit))
    if args.audit_only:
        return
    if copies["near_pairs_two_groups"] and not args.pairs_checked:
        sys.exit(f"{TAG} STOP: open {os.path.join(args.work, 'near_pairs.html')} and look at the pairs. List real copies in "
                 "same_photo_pairs.csv (columns a,b) in the same folder, then pass --pairs-checked.")

    seeds = [int(s) for s in args.seeds.split(",")]
    split_dir = os.path.join(args.work, "folds")
    os.makedirs(split_dir, exist_ok=True)
    plan = []
    for s in seeds:
        folds = {p: make_folds(rows, p, s) for p in PROTOCOLS}
        for k in range(FOLDS):
            for p in PROTOCOLS:
                name = f"{p}_s{s}_f{k + 1}"
                plan.append({"name": name, "seed": s, "fold": k, "protocol": p, "where": folds[p][k],
                             "out": os.path.join(args.models, name), "csv": os.path.join(split_dir, name + ".csv")})
    if not args.summary_only:
        run_all(rows, plan, args, cache)
    r = summarize(rows, plan, seeds)
    if r is None:
        sys.exit(f"{TAG} no complete repeat yet: {sum(done(x['out']) for x in plan)} of {len(plan)} runs finished")
    save(args.results, "smart_om_leak", r, result_report(r, 3))


if __name__ == "__main__":
    main()
