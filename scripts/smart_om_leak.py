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
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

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


# ---------------------------------------------------------------- data

def find_root(base):
    for d, subs, _ in os.walk(base):
        subs[:] = [s for s in subs if s != "__MACOSX"]
        if sum(s.lower() in NATURES for s in subs) == len(NATURES):
            return d
    return None


def load_rows(root):
    """One row per unannotated photo: <category>/01. Unannotated/<region>/<ID>_<location>_<site>.JPG"""
    rows, bad = [], []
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
                stem = os.path.splitext(fn)[0]
                part = [p.strip() for p in stem.split("_")]
                if len(part) < 3 or not part[0]:
                    bad.append(os.path.join(d, fn))
                    continue
                region = os.path.relpath(d, base).replace("\\", "/").split("/")[0]
                rows.append({"abs": os.path.join(d, fn), "name": fn, "nature": nature, "region": region,
                             "id": part[0].upper(), "loc": part[1].upper(),
                             "class": "normal" if nature == "normal" else "abnormal",
                             "path": f"{nature}/{region}/{stem}.jpg"})
    return rows, bad


def set_patient(rows, choice):
    n = {"id": len({r["id"] for r in rows}), "id_loc": len({(r["id"], r["loc"]) for r in rows})}
    print(f"{TAG} patients: {n['id']} by ID, {n['id_loc']} by ID + location (published {PUBLISHED_PATIENTS})")
    if choice == "auto":
        choice = next((k for k in ("id", "id_loc") if n[k] == PUBLISHED_PATIENTS), None)
    for r in rows:
        r["patient"] = r["id"] if choice != "id_loc" else f"{r['id']}_{r['loc']}"
    return choice, n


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


def join_copies(rows, info, work, thr=6):
    """Joins IDs that share a byte-identical file or a pair confirmed in <work>/same_photo_pairs.csv (columns a, b).
    Lists near-identical photos under two IDs for a person to look at; the hash alone joins nobody."""
    J = Joiner({r["patient"] for r in rows})
    by_sha = defaultdict(list)
    for r in rows:
        by_sha[info[r["path"]]["sha"]].append(r)
    same = [g for g in by_sha.values() if len(g) > 1]
    joined = sum(J.join(g[0]["patient"], r["patient"]) for g in same for r in g[1:])
    H = np.array([int(info[r["path"]]["dhash"]) for r in rows], dtype=np.uint64)
    pairs = []
    for i in range(len(rows) - 1):
        d = np.asarray(mgs.popcount64(H[i] ^ H[i + 1:]))
        for j in np.flatnonzero(d <= thr):
            a, b = rows[i], rows[i + 1 + int(j)]
            if a["patient"] != b["patient"] and info[a["path"]]["sha"] != info[b["path"]]["sha"]:
                pairs.append((int(d[j]), a["path"], b["path"]))
    with open(os.path.join(work, "near_pairs_two_ids.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("distance", "a", "b")] + sorted(pairs))
    confirmed = os.path.join(work, "same_photo_pairs.csv")
    n_conf = 0
    if os.path.exists(confirmed):
        pat = {r["path"]: r["patient"] for r in rows}
        with open(confirmed, newline="", encoding="utf-8-sig") as f:
            for p in csv.DictReader(f):
                n_conf += 1
                joined += J.join(pat[p["a"]], pat[p["b"]])
    for r in rows:
        r["patient"] = J.find(r["patient"])
    return {"identical_file_groups": len(same),
            "identical_files_with_two_labels": sum(len({r["nature"] for r in g}) > 1 for g in same),
            "near_pairs_two_ids": len(pairs), "confirmed_pairs": n_conf, "ids_joined": joined}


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


def overlap(rows, n_seeds=1000):
    """The authors' procedure: 80:20 by image, stratified by category and region (single-image strata go to
    training), repeated with many seeds."""
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[(r["nature"], r["region"])].append(i)
    ids = {p: i for i, p in enumerate(sorted({r["patient"] for r in rows}))}
    pat = np.array([ids[r["patient"]] for r in rows])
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
        any_tr = np.bincount(pat[~test], minlength=len(ids)) > 0
        abn_tr = np.bincount(pat[~test & abn], minlength=len(ids)) > 0
        ta = test & abn
        res["test_photos"].append(int(test.sum()))
        res["test_photos_patient_in_training_pct"].append(100 * float(any_tr[pat[test]].mean()))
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
            tr = {pat[idx[p]] for p, k in x["where"].items() if k == "train" and y[idx[p]]}
            for p, k in x["where"].items():
                i = idx[p]
                if k == "test" and y[i]:
                    ex["with" if pat[i] in tr else "without"].append((pred["photo", s][i], pred["patient", s][i]))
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
          f"- Patients: {a['patients_by_key']['id']} by ID, {a['patients_by_key']['id_loc']} by ID + location; "
          f"published {PUBLISHED_PATIENTS}. Key used: {a['patient_key']}. Groups after joining copies: {a['patient_groups']}.",
          f"- Photos per patient: median {a['photos_per_patient']['median']:g}, max {a['photos_per_patient']['max']}. "
          f"Patients with an abnormal photo: {a['patients_with_abnormal']}; with two or more: {a['patients_with_2_abnormal']}.",
          f"- Patients whose worst photo is cancer: {a['patients_worst']['cancer']}; OPMD: {a['patients_worst']['opmd']}; "
          f"variation: {a['patients_worst']['variation']}.",
          f"- File names that could not be read: {a['unreadable_names']}.",
          f"- Groups of byte-identical files: {a['copies']['identical_file_groups']} (with two different labels: "
          f"{a['copies']['identical_files_with_two_labels']}).",
          f"- Near-identical photos under two IDs, to look at: {a['copies']['near_pairs_two_ids']}; confirmed: "
          f"{a['copies']['confirmed_pairs']}; IDs joined: {a['copies']['ids_joined']}.", "",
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
    ap.add_argument("--patient-key", default="auto", choices=("auto", "id", "id_loc"))
    ap.add_argument("--pairs-checked", action="store_true", help="near-identical pairs under two IDs were looked at")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--train-args", default="", help="extra options for train_classifier.py (tests only)")
    args = ap.parse_args()

    root = find_root(args.data)
    if root is None:
        sys.exit(f"{TAG} no folder with the four categories (01. Normal ... 04. Oral Cancer) under {args.data}")
    rows, bad = load_rows(root)
    if bad:
        print(f"{TAG} {len(bad)} file names could not be read, e.g. {os.path.basename(bad[0])}")
    if not rows:
        sys.exit(f"{TAG} no usable photos under {root}")
    key, n_key = set_patient(rows, args.patient_key)
    os.makedirs(args.work, exist_ok=True)
    cache = os.path.abspath(os.path.join(args.work, "img512"))
    print(f"{TAG} {len(rows)} photos; making small copies (first time only)...", flush=True)
    info = make_small_copies(rows, cache)
    copies = join_copies(rows, info, args.work)

    n_pp = Counter(r["patient"] for r in rows)
    n_ab = Counter(r["patient"] for r in rows if r["class"] == "abnormal")
    worst = defaultdict(int)
    for r in rows:
        worst[r["patient"]] = max(worst[r["patient"]], SEVERITY[r["nature"]])
    back = {v: k for k, v in SEVERITY.items()}
    audit = {"photos": dict(Counter(r["nature"] for r in rows)), "patients_by_key": n_key,
             "patient_key": key or "not settled (ID used for this report)", "patient_groups": len(n_pp),
             "photos_per_patient": {"median": float(np.median(list(n_pp.values()))), "max": max(n_pp.values())},
             "patients_with_abnormal": len(n_ab), "patients_with_2_abnormal": sum(v > 1 for v in n_ab.values()),
             "patients_worst": {k: sum(back[w] == k for w in worst.values()) for k in SEVERITY},
             "unreadable_names": len(bad), "copies": copies, "overlap_1000_seeds": overlap(rows)}
    save(args.results, "smart_om_audit", audit, audit_report(audit))
    if args.audit_only:
        return
    if key is None:
        sys.exit(f"{TAG} STOP: neither key gives {PUBLISHED_PATIENTS} patients. Settle it in docs/smart_om_plan.md, then "
                 "pass --patient-key.")
    if copies["near_pairs_two_ids"] and not args.pairs_checked:
        sys.exit(f"{TAG} STOP: look at the pairs in {os.path.join(args.work, 'near_pairs_two_ids.csv')}; list real copies "
                 "in same_photo_pairs.csv (columns a,b) next to it, then pass --pairs-checked.")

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
