"""
external_eval.py - External test of the MOD-trained disease models on the Sri Lankan oral cavity dataset
(Piyarathne et al., Oral Oncology 156:106946, 2024; Zenodo 10.5281/zenodo.10664056; CC BY-NC-ND 4.0, access on
request: the images stay private and are never uploaded or redistributed). Pre-submission review item F2.

3,000 mobile-phone photos of 714 patients, labelled Healthy / Benign / OPMD / OCA with a clinical diagnosis per image.
MOD has 7 classes, so only part of the data maps onto them:

  cancer   category OCA (oral cancer, verrucous carcinoma)            -> MOD MC + OC ("cancer" in 6-class models)
  OLP      diagnosis OLP / erosive OLP                                 -> MOD OLP
  OT       diagnosis candidiasis                                       -> MOD OT (oral thrush)
  CaS      diagnosis RAU / aphthous ulcer                              -> MOD CaS (canker sores)
  OLP/LR   lichen planus OR lichenoid reaction: reported separately (not counted as OLP)
  healthy  normal mucosa (no MOD class)
  other    every other lesion (OSF, leukoplakia, VBD, ...; no MOD class)

Reported per model, with 95% intervals from a bootstrap over PATIENTS (one patient has up to 18 photos):
  1. cancer vs everything else: AUROC of p(cancer), sensitivity and specificity of the predicted class
     (and with the model's cancer boost, if it has one); also cancer vs the other lesions only (no healthy photos)
  2. the four matched classes: accuracy and recall of each (prediction = the model's top class, MC/OC -> cancer)
  3. photos outside MOD's classes (healthy, other lesions): what the model calls them, and how many it would answer
     with the abstention threshold chosen on its own out-of-fold predictions (90% target)

Two views of each photo: the whole photo, and (if Annotation.json is present) a crop around the annotated lesions
with a 15% margin (MOD photos are close-ups of the lesion). Photos that are copies of a MOD photo (flip/rotation
invariant dHash <= 6) are dropped first.

Folder (default data/external/zenodo_oral_cancer): Imagewise_Data.csv, Patientwise_Data.csv (optional),
Annotation.json (optional), and the images anywhere below it (Images.zip extracted), found by file name.

Usage (repo root):
    python scripts/external_eval.py
    python scripts/external_eval.py --models models/mouth_mod_v9_dinov2_base_x10/best.pt --views whole
Writes results/paper/external/zenodo/: external_table.md, external.json, predictions_<model>_<view>.csv (image
names and probabilities only, no images). Finished predictions are cached and reused.
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src", "mouth"))
import make_group_split as mgs  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TARGETS = ["cancer", "OLP", "OT", "CaS"]
GROUP_TEXT = {"cancer": "Oral cancer (OCA)", "OLP": "Oral lichen planus", "OT": "Candidiasis (oral thrush)",
              "CaS": "Aphthous ulcer (canker sore)", "OLP/LR": "Lichen planus or lichenoid reaction",
              "healthy": "Normal mucosa", "other": "Other lesion (no MOD class)"}
DEFAULT_MODELS = ["models/mouth_mod_v9_dinov2_base_x10", "models/mouth_mod_v7_dinov2_base",
                  "models/paper_leak/honest_6cls", "models/paper_leak/rel_v1_6cls",
                  "models/paper_leak/rel_shipped_6cls", "models/paper_leak/aug_random_6cls"]
MODEL_TEXT = {"mouth_mod_v9_dinov2_base_x10": "v9 (development model, 10-model ensemble)",
              "mouth_mod_v7_dinov2_base": "v7 (DINOv2-base, 5-model ensemble)",
              "honest_6cls": "Leak exp.: our group split", "rel_v1_6cls": "Leak exp.: released MOD regrouped by photo",
              "rel_shipped_6cls": "Leak exp.: released MOD folders (as published, 99.6%)",
              "aug_random_6cls": "Leak exp.: augmented MOD random split (99.9%)"}


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def target_of(category, diagnosis):
    c, d = norm(category), norm(diagnosis).replace(" ", "")
    if c == "oca":
        return "cancer"
    if c == "healthy":
        return "healthy" if "normal" in d else "other"     # e.g. a healthy site photographed in an OLP patient
    if d in {"olp", "olp(erosive)", "erosivelichanplanus", "erosivelichenplanus"}:
        return "OLP"
    if d.startswith("olp/lr") or d in {"olp/lr", "olp/lr"}:
        return "OLP/LR"
    if d in {"candidiasis", "candiasis"}:
        return "OT"
    if d in {"rau", "aphthousulcers", "aphthousulcer", "apthousulcer", "majorapthousulcer", "majoraphthousulcer"}:
        return "CaS"
    if "normalmucosa" == d:
        return "healthy"
    return "other"


def find_images(root):
    by_stem = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            stem, ext = os.path.splitext(f)
            if ext.lower() in IMAGE_EXTS:
                by_stem.setdefault(stem.strip().lower(), os.path.join(dp, f))
    return by_stem


def load_dataset(root):
    csvs = glob.glob(os.path.join(root, "**", "Imagewise_Data.csv"), recursive=True) or \
        glob.glob(os.path.join(root, "**", "*magewise*.csv"), recursive=True)
    if not csvs:
        sys.exit(f"Imagewise_Data.csv not found under {root}")
    with open(csvs[0], newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    col = {norm(k): k for k in rows[0]}
    k_name, k_cat, k_diag = col["image name"], col["category"], col["clinical diagnosis"]
    imgs = find_images(root)
    out, missing = [], 0
    for r in rows:
        name = r[k_name].strip()
        path = imgs.get(name.lower())
        if path is None:
            missing += 1
            continue
        out.append({"name": name, "patient": None, "category": r[k_cat].strip(), "row": r,
                    "diagnosis": r[k_diag].strip(), "target": target_of(r[k_cat], r[k_diag]), "path": path})
    assign_patients(out, root, [k for k in rows[0] if "patient" in norm(k)])
    for it in out:
        it.pop("row")
    return out, missing, len(rows)


PATIENT_RULES = {"before the last '-'": lambda n: n.rsplit("-", 1)[0], "before the first '-'": lambda n: n.split("-")[0],
                 "before the first '_'": lambda n: n.split("_")[0]}


def assign_patients(items, root, id_cols):
    """Patient ID of every photo: a patient column of Imagewise_Data.csv if there is one; otherwise the image-name
    rule whose patients match Patientwise_Data.csv best (IDs in common, else closest count). Prints what it chose, so
    a wrong grouping shows up in the log. Patients split too finely would leak photos of one patient across splits."""
    print(f"[patients] example image names: {[it['name'] for it in items[:6]]}")
    if id_cols:
        k = id_cols[0]
        for it in items:
            it["patient"] = (it["row"].get(k) or "").strip() or it["name"]
        print(f"[patients] from the Imagewise column '{k}': {len({it['patient'] for it in items})} patients")
        return
    pw = glob.glob(os.path.join(root, "**", "*atientwise*.csv"), recursive=True)
    ref_ids, ref_n = set(), None
    if pw:
        with open(pw[0], newline="", encoding="utf-8-sig") as f:
            prow = list(csv.DictReader(f))
        ref_n = len(prow)
        cols = list(prow[0]) if prow else []
        print(f"[patients] Patientwise_Data.csv: {ref_n} rows, columns {cols[:8]}")
        for c in cols:
            ref_ids |= {norm(r[c]) for r in prow if r.get(c)}
    if ref_ids:   # names like C-27-7-1 (patient C-27): the longest "-" prefix that is a listed patient ID
        def listed_prefix(n):
            parts = n.split("-")
            for k in range(len(parts) - 1, 0, -1):
                if norm("-".join(parts[:k])) in ref_ids:
                    return "-".join(parts[:k])
            return None
        found = {it["name"]: listed_prefix(it["name"]) for it in items}
        hit = sum(v is not None for v in found.values())
        print(f"[patients] rule longest prefix listed in Patientwise_Data.csv: matches {hit} of {len(items)} photos")
        if hit >= 0.9 * len(items):
            for it in items:
                it["patient"] = found[it["name"]] or PATIENT_RULES["before the last '-'"](it["name"])
            print(f"[patients] using it: {len({it['patient'] for it in items})} patients (Patientwise_Data.csv has "
                  f"{ref_n} rows; unmatched photos use the part before the last '-')")
            return
    best, best_key = None, None
    for rule, fn in PATIENT_RULES.items():
        ids = {norm(fn(it["name"])) for it in items}
        overlap = len(ids & ref_ids) / len(ids) if ids else 0
        closeness = -abs(len(ids) - ref_n) if ref_n else 0
        key = (overlap, closeness if len(ids) >= 50 else -10 ** 9, rule == "before the last '-'")
        print(f"[patients] rule {rule}: {len(ids)} patients" + (f", {overlap:.0%} of them in Patientwise_Data.csv"
                                                                  if ref_ids else ""))
        if best_key is None or key > best_key:
            best, best_key = rule, key
    for it in items:
        it["patient"] = PATIENT_RULES[best](it["name"])
    print(f"[patients] using the rule {best}: {len({it['patient'] for it in items})} patients"
          + (f" (Patientwise_Data.csv has {ref_n} rows)" if ref_n else ""))


def lesion_boxes(root):
    """{image name stem: [x0, y0, x1, y1] union of lesion boxes} from a COCO file; categories whose name mentions the
    cavity / mouth / oral boundary are not lesions."""
    js = glob.glob(os.path.join(root, "**", "*nnotation*.json"), recursive=True)
    if not js:
        return None, []
    with open(js[0], encoding="utf-8") as f:
        coco = json.load(f)
    cats = {c["id"]: c.get("name", str(c["id"])) for c in coco.get("categories", [])}
    lesion_cats = {i for i, n in cats.items() if not re.search(r"cavity|mouth|oral ?boundary|^oral$", n, re.I)}
    files = {im["id"]: os.path.splitext(os.path.basename(im["file_name"]))[0].strip().lower()
             for im in coco.get("images", [])}
    boxes = {}
    for a in coco.get("annotations", []):
        if a.get("category_id") not in lesion_cats or not a.get("bbox"):
            continue
        x, y, w, h = a["bbox"]
        st = files.get(a["image_id"])
        if st is None:
            continue
        b = boxes.get(st)
        boxes[st] = [x, y, x + w, y + h] if b is None else [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
    return boxes, sorted(cats.values())


def open_view(path, box, margin=0.15):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    if box is None:
        return im
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1 + 2 * margin)            # square crop around the lesions
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W, H = im.size
    side = min(max(side, 64), W, H)
    left = int(min(max(cx - side / 2, 0), W - side))
    top = int(min(max(cy - side / 2, 0), H - side))
    return im.crop((left, top, left + int(side), top + int(side)))


def mod_copies(items, mod_root, split_csv):
    """Names of external photos that are copies of a MOD photo (dHash <= 6, any flip / rotation)."""
    from PIL import Image, ImageOps
    with open(split_csv, newline="", encoding="utf-8") as f:
        mod = list(csv.DictReader(f))
    mh = []
    for r in mod:
        p = os.path.join(mod_root, r["path"].replace("\\", os.sep).replace("/", os.sep))
        with Image.open(p) as im:
            mh.append(mgs.dihedral_dhashes(ImageOps.exif_transpose(im).convert("RGB"), 0.8))
    mh = np.array(mh, dtype=np.uint64)
    hits = {}
    for it in items:
        with Image.open(it["path"]) as im:
            h = mgs.dihedral_dhashes(ImageOps.exif_transpose(im).convert("RGB"), 0.8)[0]
        d = mgs.popcount64(np.uint64(h) ^ mh).min(axis=1)
        j = int(d.argmin())
        if d[j] <= 6:
            hits[it["name"]] = (mod[j]["path"], int(d[j]))
    return hits


# ------------------------------------------------------------------ prediction

_VIEWS = {}   # (view, img size) -> uint8 tensor N x 3 x S x S: each photo is decoded and resized once, not per model


def view_tensor(items, boxes, view, size):
    import torch
    from torchvision import transforms
    key = (view, size, len(items))
    if key not in _VIEWS:
        tf = transforms.Compose([transforms.Resize(int(size * 1.14)), transforms.CenterCrop(size),
                                 transforms.PILToTensor()])      # = common.eval_transform without the float/normalise
        X = torch.empty((len(items), 3, size, size), dtype=torch.uint8)
        t0 = time.time()
        for i, it in enumerate(items):
            X[i] = tf(open_view(it["path"], boxes.get(it["name"].lower()) if view == "crop" else None))
            if (i + 1) % 250 == 0 or i + 1 == len(items):
                print(f"\r  decoding photos [{view}, {size} px] {i + 1}/{len(items)} ({time.time() - t0:.0f} s)",
                      end="", flush=True)
        print()
        _VIEWS[key] = X
    return _VIEWS[key]


def predict_model(ckpt_path, items, boxes, view, cache, device, bs):
    """Probabilities of every photo. Ensemble members are loaded onto the GPU ONE AT A TIME (a 10-network ensemble
    does not fit next to other people's jobs on a shared card; when GPU memory runs out Windows moves it to RAM and
    everything crawls). Photos are decoded once per view (view_tensor)."""
    import torch
    from common import IMAGENET_MEAN, IMAGENET_STD, build_model
    if os.path.exists(cache):
        with open(cache, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        classes = [k[2:] for k in rows[0] if k.startswith("p_")]
        if {r["name"] for r in rows} >= {it["name"] for it in items}:
            P = {r["name"]: np.array([float(r[f"p_{c}"]) for c in classes]) for r in rows}
            return classes, np.stack([P[it["name"]] for it in items])
    ck = torch.load(ckpt_path, map_location="cpu")
    classes = ck["classes"]
    tta = bool(ck.get("args", {}).get("tta"))
    X = view_tensor(items, boxes, view, ck["img"])
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    sds = ck["members"] if "members" in ck else [ck["model"]]
    P = torch.zeros((len(items), len(classes)), dtype=torch.float64)
    name = os.path.basename(os.path.dirname(ckpt_path))
    t0 = time.time()
    for k, sd in enumerate(sds, 1):
        m = build_model(ck["arch"], len(classes), pretrained=False)
        m.load_state_dict(sd)
        m = m.to(device).eval()
        with torch.no_grad():
            for i in range(0, len(items), bs):
                x = (X[i:i + bs].to(device).float() / 255 - mean) / std
                views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
                P[i:i + bs] += sum(torch.softmax(m(v), 1) for v in views).double().cpu() / len(views)
                print(f"\r  {name} [{view}] network {k}/{len(sds)}: {min(i + bs, len(items))}/{len(items)} "
                      f"({time.time() - t0:.0f} s)", end="", flush=True)
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print()
    P = (P / len(sds)).numpy()
    with open(cache, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "target"] + [f"p_{c}" for c in classes])
        for it, p in zip(items, P):
            w.writerow([it["name"], it["target"]] + [round(float(v), 5) for v in p])
    return classes, P


def to_mod6(classes, P):
    """7-class models: p(cancer) = p(MC) + p(OC) for the cancer SCORE, but the predicted class is the model's own top
    class with MC/OC renamed to cancer (taking the top of the summed probabilities would favour cancer).
    Returns (classes6, P6, predicted labels)."""
    pred = np.array(["cancer" if classes[i] in ("MC", "OC") else classes[i] for i in P.argmax(1)])
    if "cancer" in classes:
        return classes, P, pred
    keep = [c for c in classes if c not in ("MC", "OC")]
    P6 = np.stack([P[:, classes.index(c)] for c in keep] + [P[:, classes.index("MC")] + P[:, classes.index("OC")]], 1)
    return keep + ["cancer"], P6, pred


def model_extras(model_dir, classes6):
    """Cancer boost weight and the 90%-target abstention threshold from the model's out-of-fold predictions."""
    boost = None
    bp = os.path.join(model_dir, "cancer_boost.json")
    if os.path.exists(bp):
        with open(bp) as f:
            boost = json.load(f).get("weight")
    tau = None
    op = os.path.join(model_dir, "oof_predictions.csv")
    if os.path.exists(op):
        import paper_stats
        with open(op, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cl = [k[2:] for k in rows[0] if k.startswith("p_")]
        p = np.array([[float(r[f"p_{c}"]) for c in cl] for r in rows])
        y = np.array([cl.index(r["true"]) for r in rows])
        tau = paper_stats.threshold_for(p, y, 0.90)
    return boost, tau


# ------------------------------------------------------------------ metrics

def auroc(score, pos):
    """Mann-Whitney AUROC with average ranks for ties."""
    s, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(items, classes6, P, pred, conf, boost, tau):
    ci = classes6.index("cancer")
    pred_b = pred
    if boost:                       # boost weights exist only for 6-class models (cancer is one class there)
        q = P.copy()
        q[:, ci] *= boost
        pred_b = np.array([classes6[i] for i in q.argmax(1)])
    tgt = np.array([it["target"] for it in items])
    is_c = tgt == "cancer"
    lesion = tgt != "healthy"
    m = np.isin(tgt, TARGETS)

    def block(idx):
        r = {}
        cc, pc, pcb = is_c[idx], pred[idx] == "cancer", pred_b[idx] == "cancer"
        les = lesion[idx]
        r["auroc"] = auroc(P[idx, ci], cc)
        r["auroc_lesions"] = auroc(P[idx][les, ci], cc[les])
        r["sens"] = pc[cc].mean() if cc.any() else np.nan
        r["spec"] = (~pc[~cc]).mean() if (~cc).any() else np.nan
        r["sens_boost"] = pcb[cc].mean() if cc.any() else np.nan
        r["spec_boost"] = (~pcb[~cc]).mean() if (~cc).any() else np.nan
        mm = m[idx]
        r["acc4"] = (pred[idx][mm] == tgt[idx][mm]).mean() if mm.any() else np.nan
        for t in TARGETS:
            tt = tgt[idx] == t
            r[f"recall_{t}"] = (pred[idx][tt] == t).mean() if tt.any() else np.nan
        return r

    idx_all = np.arange(len(items))
    point = block(idx_all)
    pats = defaultdict(list)
    for i, it in enumerate(items):
        pats[it["patient"]].append(i)
    plist = list(pats.values())
    rng = np.random.default_rng(0)
    boots = defaultdict(list)
    for _ in range(1000):
        idx = np.concatenate([plist[j] for j in rng.integers(0, len(plist), len(plist))])
        for k, v in block(idx).items():
            boots[k].append(v)
    ci95 = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots.items()}
    out_scope = {}
    for t in ("healthy", "other", "OLP/LR"):
        tt = tgt == t
        if tt.any():
            out_scope[t] = {"n": int(tt.sum()), "called": dict(Counter(pred[tt]).most_common()),
                            "answered_at_tau": None if tau is None else float((conf[tt] >= tau).mean())}
    conf_m = {t: dict(Counter(pred[tgt == t])) for t in TARGETS if (tgt == t).any()}
    return {"point": {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))
                      for k, v in point.items()},
            "ci95": ci95, "out_of_scope": out_scope, "confusion": conf_m, "boost": boost, "tau": tau,
            "answered_matched_at_tau": None if tau is None else float((conf[m] >= tau).mean()),
            "acc_matched_answered": None if tau is None or not (m & (conf >= tau)).any()
            else float((pred[m & (conf >= tau)] == tgt[m & (conf >= tau)]).mean())}


PAIRS = [("rel_shipped_6cls", "rel_v1_6cls", "same released files: its folders (leaky) vs regrouped by photo"),
         ("rel_shipped_6cls", "honest_6cls", "released folders (leaky) vs our group split"),
         ("aug_random_6cls", "honest_6cls", "augmented MOD random split (leaky) vs our group split"),
         ("mouth_mod_v9_dinov2_base_x10", "rel_shipped_6cls", "v9 vs released folders (leaky)")]


def paired_auroc_tests(items, results, boot=2000, seed=0):
    """Paired difference in cancer-vs-rest AUROC between two models on the SAME photos, 95% interval and two-sided p
    from a bootstrap over patients (both models scored on each resample), Holm-corrected over all comparisons."""
    is_c = np.array([it["target"] == "cancer" for it in items])
    pats = defaultdict(list)
    for i, it in enumerate(items):
        pats[it["patient"]].append(i)
    plist = list(pats.values())
    by = {(r["model"], r["view"]): r["_score"] for r in results}
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([plist[j] for j in rng.integers(0, len(plist), len(plist))]) for _ in range(boot)]
    out = []
    for view in sorted({r["view"] for r in results}, key=lambda v: v != "whole"):
        for a, b, text in PAIRS:
            if (a, view) not in by or (b, view) not in by:
                continue
            sa, sb = by[(a, view)], by[(b, view)]
            d0 = auroc(sa, is_c) - auroc(sb, is_c)
            d = np.array([auroc(sa[i], is_c[i]) - auroc(sb[i], is_c[i]) for i in draws])
            d = d[~np.isnan(d)]
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            out.append({"a": a, "b": b, "view": view, "what": text, "diff": float(d0),
                        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": float(p)})
    order = sorted(range(len(out)), key=lambda k: out[k]["p"])     # Holm step-down
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(out) - rank) * out[k]["p"]))
        out[k]["p_holm"] = running
    return out


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def pci(r, k, auc=False):
    v, c = r["point"].get(k), r["ci95"].get(k)
    if v is None:
        return "-"
    if auc:
        return f"{v:.3f} ({c[0]:.2f}-{c[1]:.2f})"
    return f"{100 * v:.1f}% ({100 * c[0]:.0f}-{100 * c[1]:.0f})"


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "external", "zenodo_oral_cancer"))
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS,
                    help="Model folders or best.pt files (missing ones are skipped)")
    ap.add_argument("--views", default="whole,crop", help="whole, crop (needs Annotation.json), or both")
    ap.add_argument("--mod", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--split", default=os.path.join("data", "mouth", "mod", "split_v1", "split.csv"))
    ap.add_argument("--out", default=os.path.join("results", "paper", "external", "zenodo"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()

    from common import pick_device
    items, missing, n_csv = load_dataset(args.data)
    print(f"[external] {n_csv} images in the CSV, {len(items)} found on disk, {missing} missing")
    if not items:
        sys.exit("No images found: extract Images.zip into " + args.data)
    boxes, cat_names = lesion_boxes(args.data)
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    if boxes is None and "crop" in views:
        print("[external] no Annotation.json: whole-photo view only")
        views = [v for v in views if v != "crop"]
    elif boxes is not None:
        print(f"[external] annotation categories: {cat_names}; lesion boxes for {len(boxes)} images")
    copies = mod_copies(items, args.mod, args.split) if os.path.exists(args.split) else {}
    print(f"[external] copies of MOD photos dropped: {len(copies)}" + (f" {list(copies.items())[:5]}" if copies else ""))
    items = [it for it in items if it["name"] not in copies]
    counts = Counter(it["target"] for it in items)
    print("[external] images per group: " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))

    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    results = []
    for mpath in args.models:
        ck = mpath if mpath.endswith(".pt") else os.path.join(mpath, "best.pt")
        if not os.path.exists(ck):
            print(f"[external] skip (not found): {ck}")
            continue
        mdir = os.path.dirname(os.path.abspath(ck))
        name = os.path.basename(mdir)
        for view in views:
            cache = os.path.join(args.out, f"predictions_{name}_{view}.csv")
            classes, P = predict_model(ck, items, boxes or {}, view, cache, device, args.bs)
            c6, P6, pred = to_mod6(classes, P)
            boost, tau = model_extras(mdir, c6)
            if boost and "cancer" not in classes:
                boost = None
            r = metrics(items, c6, P6, pred, P.max(1), boost, tau)   # confidence in the model's own classes (matches τ)
            r.update({"model": name, "view": view, "classes": c6, "_score": P6[:, c6.index("cancer")]})
            results.append(r)
            print(f"[external] {name} [{view}]: cancer AUROC {pci(r, 'auroc', True)}, sens {pci(r, 'sens')}, "
                  f"spec {pci(r, 'spec')}, 4-class acc {pci(r, 'acc4')}")

    n_pat = len({it["patient"] for it in items})
    L = ["# External test: Sri Lankan oral cavity photos (Piyarathne et al. 2024, Zenodo 10664056)", "",
         f"{len(items)} photos of {n_pat} patients after dropping {len(copies)} copies of MOD photos "
         f"({missing} listed images not found on disk). Mobile-phone photos of the whole mouth; MOD photos are "
         "close-ups, so a crop around the annotated lesions (15% margin) is also tested. 95% intervals: bootstrap "
         "over patients (1,000 resamples). Images are not redistributed (CC BY-NC-ND 4.0).", "",
         "Photos per group: " + ", ".join(f"{GROUP_TEXT.get(k, k)} {v}" for k, v in counts.most_common()) + ".", "",
         "## 1. Cancer vs everything else", "",
         "| Model | View | AUROC, all photos | AUROC, lesions only | Sensitivity | Specificity | "
         "Sens. / spec. with cancer boost |", "|---|---|---|---|---|---|---|"]
    for r in results:
        b = f"{pct(r['point']['sens_boost'])} / {pct(r['point']['spec_boost'])}" if r["boost"] else "-"
        L.append(f"| {MODEL_TEXT.get(r['model'], r['model'])} | {r['view']} | {pci(r, 'auroc', True)} | "
                 f"{pci(r, 'auroc_lesions', True)} | {pci(r, 'sens')} | {pci(r, 'spec')} | {b} |")
    L += ["", "## 2. The four diseases MOD also has", "",
          "| Model | View | Accuracy (4 diseases) | Cancer | Lichen planus | Thrush | Canker sore |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {MODEL_TEXT.get(r['model'], r['model'])} | {r['view']} | {pci(r, 'acc4')} | " +
                 " | ".join(pci(r, f"recall_{t}") for t in TARGETS) + " |")
    L += ["", "Recall = share of that disease's photos the model calls that disease (top class among its own 6 "
          "classes, MC/OC counted as cancer).", "", "## 3. Photos outside MOD's classes", "",
          "| Model | View | Group | Photos | Most common predictions | Answered at the OOF 90% threshold |",
          "|---|---|---|---|---|---|"]
    for r in results:
        for g, s in r["out_of_scope"].items():
            top = ", ".join(f"{k} {100 * v / s['n']:.0f}%" for k, v in list(s["called"].items())[:3])
            L.append(f"| {MODEL_TEXT.get(r['model'], r['model'])} | {r['view']} | {GROUP_TEXT[g]} | {s['n']} | {top} | "
                     f"{pct(s['answered_at_tau'])}" + (f" (tau {r['tau']:.2f}; matched diseases: "
                                                      f"{pct(r['answered_matched_at_tau'])} answered, "
                                                      f"{pct(r['acc_matched_answered'])} correct)" if r["tau"] else "")
                     + " |")
    tests = paired_auroc_tests(items, results)
    if tests:
        L += ["", "## 4. Do models trained on leaky splits transfer worse? (paired, same photos)", "",
              "Difference in cancer-vs-rest AUROC (first model minus second), 95% interval and two-sided p from 2,000 "
              "bootstrap resamples of patients; p Holm-corrected over the comparisons below.", "",
              "| View | Comparison | AUROC difference (95% CI) | p | p (Holm) |", "|---|---|---|---|---|"]
        for t in tests:
            L.append(f"| {t['view']} | {t['what']} | {t['diff']:+.3f} ({t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f}) | "
                     f"{t['p']:.3f} | {t['p_holm']:.3f} |")
    L += ["", "## Confusion on the four matched diseases (rows = truth, counts of predictions)", ""]
    for r in results:
        L.append(f"- {MODEL_TEXT.get(r['model'], r['model'])} [{r['view']}]: " +
                 "; ".join(f"{t}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))
                           for t, c in r["confusion"].items()))
    with open(os.path.join(args.out, "external_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.out, "external.json"), "w") as f:
        json.dump({"n_images": len(items), "n_patients": n_pat, "mod_copies": copies, "counts": counts,
                   "missing": missing, "annotation_categories": cat_names, "paired_auroc_tests": tests,
                   "results": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]}, f, indent=2,
                  default=lambda o: int(o) if isinstance(o, np.integer) else str(o))
    print("\n".join(L))
    print(f"\nSaved {args.out}/external_table.md and external.json")


if __name__ == "__main__":
    main()
