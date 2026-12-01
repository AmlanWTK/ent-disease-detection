"""
train_detector.py - Train the real-time bleeding detector (YOLO) on the dataset
made by scripts/prepare_bleeding_data.py.

Usage (Windows, repo root):
    python src\\bleeding\\train_detector.py --data data\\bleeding\\yolo\\data.yaml --out models\\bleeding_v1

    # continue training an existing detector (v2), or fine-tune it on new data. Use a small
    # learning rate, or the first epochs undo what the model already learned:
    python src\\bleeding\\train_detector.py --data ... --out models\\bleeding_v2 --model models\\bleeding_v1\\best.pt ^
        --epochs 60 --optimizer AdamW --lr0 0.0003 --warmup-epochs 1

    # fine-tune on WCE + mouth bleeding photos, and compare with v2 on the same test frames:
    python src\\bleeding\\train_detector.py --data data\\bleeding\\yolo_v2\\data.yaml --out models\\bleeding_v3 ^
        --model models\\bleeding_v2\\best.pt --epochs 60 --optimizer AdamW --lr0 0.0003 --compare models\\bleeding_v2\\best.pt

    # bigger model (better, ~2-3x slower; best with a GPU):
    python src\\bleeding\\train_detector.py --data ... --out models\\bleeding_v3 --model yolo11s.pt --epochs 100

Outputs in --out:
    best.pt            detector weights (used by src\\mouth\\live_demo.py --bleed-model)
    test_report.txt    box metrics (mAP) + frame-level metrics on the TEST split
    alarm.json         alarm threshold tuned on the VAL split (live_demo.py reads it automatically)
    metrics.json       summary numbers (read by scripts/model_results.py)
    train\\            full YOLO training logs and plots

Frame-level metrics answer the live-device question: "if a frame contains blood,
does the detector raise the alarm, and how often does it raise it on frames
without blood?" (sensitivity / specificity).

Alarm threshold: the default 0.35 is a guess. After training, the threshold is
tuned on the VALIDATION split: the lowest-miss threshold that still keeps at
least --target-spec of clean frames alarm-free. The test split is only used to
report the result, so the numbers stay honest.

Several sources (e.g. WCEBleedGen + Roboflow mouth photos): the frame-level result is also given per
source, taken from the file name prefix written by prepare_bleeding_data.py ("wce_...", "roboflow_..._").
--compare MODEL evaluates another detector (with its own alarm.json threshold) on the same test frames.

Note: ultralytics (YOLO) is AGPL-3.0. Fine for research; check the licence
before shipping it in a commercial product.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def frame_scores(model, img_dir, lab_dir, imgsz, device):
    """Per frame: (has blood in the labels, highest box confidence or 0, source name)."""
    paths = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if os.path.splitext(p)[1].lower() in IMG_EXT)
    truth, score, src = [], [], []
    for i in range(0, len(paths), 32):
        batch = paths[i:i + 32]
        for p, r in zip(batch, model.predict(batch, conf=0.01, imgsz=imgsz, device=device, verbose=False)):
            lab = os.path.join(lab_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
            truth.append(os.path.exists(lab) and bool(open(lab).read().strip()))
            score.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
            src.append(source_of(p))
    return truth, score, src


def source_of(path):
    """'roboflow_gum_bleeding_00012.jpg' -> 'roboflow_gum' (name format of prepare_bleeding_data.py)."""
    parts = os.path.splitext(os.path.basename(path))[0].rsplit("_", 2)
    return parts[0] if len(parts) == 3 and parts[1] in ("bleeding", "none") else "all"


def per_source(truth, score, src, conf):
    out = {}
    for name in sorted(set(src)):
        idx = [i for i, x in enumerate(src) if x == name]
        out[name] = frame_metrics([truth[i] for i in idx], [score[i] for i in idx], conf)
    others = [i for i, x in enumerate(src) if x != "wce"]
    if "wce" in out and others and len(out) > 2:
        out["all non-wce"] = frame_metrics([truth[i] for i in others], [score[i] for i in others], conf)
    return out


def balanced(m):
    return (m["sensitivity"] + m["specificity"]) / 2


def judge_vs_compare(src_m, cmp_src, wce_margin=None):
    """True/False: better balanced accuracy ((caught + clean OK) / 2) than the compared model on the non-WCE (mouth)
    test frames. Mouth first: the device looks into mouths (rule changed 2026-12-01, user decision after v5).
    With wce_margin, it must also be at most that much worse on WCE (the old rule used 0.03).
    None if it cannot be judged (the mouth frames lack bleeding or clean frames)."""
    key = "all non-wce" if "all non-wce" in src_m else next((k for k in src_m if k not in ("wce", "all")), None)
    if not key or key not in cmp_src or "wce" not in src_m or "wce" not in cmp_src:
        return None
    m = src_m[key]
    if m["tp"] + m["fn"] == 0 or m["tn"] + m["fp"] == 0:
        return None
    better = balanced(m) > balanced(cmp_src[key])
    if wce_margin is not None:
        better = better and balanced(src_m["wce"]) >= balanced(cmp_src["wce"]) - wce_margin
    return bool(better)


def oversampled_data(data_yaml, out, specs):
    """--oversample-bleeding SOURCE=N: list each training image of SOURCE that has bleeding N times (copies with new
    names under OUT/oversample/, so YOLO sees them as separate images). Returns a data.yaml for training only;
    val/test are unchanged, so all numbers stay comparable."""
    root = os.path.dirname(os.path.abspath(data_yaml))
    want = {}
    for sp in specs:
        name, _, n = sp.partition("=")
        if not n.isdigit() or int(n) < 1:
            sys.exit(f"--oversample-bleeding expects SOURCE=N, got {sp!r}")
        want[name] = int(n)
    img_dir, lab_dir = os.path.join(root, "images", "train"), os.path.join(root, "labels", "train")
    rep_img, rep_lab = os.path.join(out, "oversample", "images"), os.path.join(out, "oversample", "labels")
    for d in (rep_img, rep_lab):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    files, added = [], {k: 0 for k in want}
    for f in sorted(os.listdir(img_dir)):
        if os.path.splitext(f)[1].lower() not in IMG_EXT:
            continue
        p = os.path.join(img_dir, f)
        files.append(p)
        src, stem = source_of(f), os.path.splitext(f)[0]
        lab = os.path.join(lab_dir, stem + ".txt")
        if src in want and os.path.exists(lab) and open(lab).read().strip():
            for k in range(1, want[src]):
                new = f"{stem}_rep{k}"
                shutil.copy2(p, os.path.join(rep_img, new + os.path.splitext(f)[1]))
                shutil.copy2(lab, os.path.join(rep_lab, new + ".txt"))
                files.append(os.path.join(rep_img, new + os.path.splitext(f)[1]))
                added[src] += 1
    missing = [k for k, v in added.items() if v == 0 and want[k] > 1]
    if missing:
        sys.exit(f"--oversample-bleeding: no training images with bleeding from {missing} "
                 f"(sources found: {sorted({source_of(f) for f in os.listdir(img_dir)})})")
    lst = os.path.join(out, "oversample", "train.txt")
    with open(lst, "w") as f:
        f.writelines(p.replace("\\", "/") + "\n" for p in files)
    yml = os.path.join(out, "oversample", "data.yaml")
    with open(yml, "w") as f:
        f.write(f"path: {root.replace(chr(92), '/')}\ntrain: {lst.replace(chr(92), '/')}\n"
                f"val: images/val\ntest: images/test\nnames:\n  0: bleeding\n")
    print(f"oversampling: {added} extra copies of training images with bleeding ({len(files)} training images)")
    return yml, added


def model_imgsz(model_path, fallback):
    """Input size a detector was trained at (from its metrics.json), so --compare tests it fairly."""
    p = os.path.join(os.path.dirname(os.path.abspath(model_path)), "metrics.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f).get("imgsz", fallback)
    return fallback


def alarm_conf_of(model_path, fallback):
    p = os.path.join(os.path.dirname(os.path.abspath(model_path)), "alarm.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)["conf"]
    return fallback


def frame_metrics(truth, score, conf):
    tp = sum(t and s >= conf for t, s in zip(truth, score))
    fn = sum(t and s < conf for t, s in zip(truth, score))
    fp = sum((not t) and s >= conf for t, s in zip(truth, score))
    tn = sum((not t) and s < conf for t, s in zip(truth, score))
    n = len(truth)
    return {"conf": round(conf, 3), "frames": n, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": round(tp / max(tp + fn, 1), 4), "specificity": round(tn / max(tn + fp, 1), 4),
            "accuracy": round((tp + tn) / max(n, 1), 4)}


def tune_threshold(truth, score, target_spec, fallback):
    """Highest sensitivity whose specificity is still >= target_spec (validation split)."""
    best = None
    for c in [x / 100 for x in range(1, 91)]:   # from 0.01: v3/v4 ended at the old floor of 0.05
        m = frame_metrics(truth, score, c)
        if m["specificity"] >= target_spec and (best is None or m["sensitivity"] > best["sensitivity"]):
            best = m
    return best["conf"] if best else fallback


def main():
    ap = argparse.ArgumentParser(description="Train the YOLO bleeding detector")
    ap.add_argument("--data", required=True, help="data.yaml from prepare_bleeding_data.py")
    ap.add_argument("--out", required=True, help="Output folder, e.g. models/bleeding_v1")
    ap.add_argument("--model", default="yolo11n.pt", help="Start weights (yolo11n.pt = small and fast)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.35, help="Default alarm confidence (reported for comparison)")
    ap.add_argument("--target-spec", type=float, default=0.95,
                    help="Tuned alarm keeps at least this share of clean VAL frames alarm-free")
    ap.add_argument("--note", default="", help="Why this model was trained (goes into metrics.json)")
    ap.add_argument("--device", default="auto", help="auto, cpu, 0 (first GPU), mps")
    ap.add_argument("--optimizer", default="auto", help="auto, SGD, AdamW (use AdamW + small --lr0 to continue a model)")
    ap.add_argument("--lr0", type=float, default=0.0, help="Start learning rate (0 = YOLO default)")
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--oversample-bleeding", action="append", default=[], metavar="SOURCE=N",
                    help="Show training images with bleeding from SOURCE N times (e.g. roboflow_bleedinggum=5)")
    ap.add_argument("--tune-source", metavar="SOURCE",
                    help="Tune the alarm threshold on the val frames of this source only (e.g. the mouth photos)")
    ap.add_argument("--compare", metavar="MODEL", help="Also test this detector (e.g. the previous version) on the "
                    "same test frames, with its own alarm.json threshold")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Missing package. Run:  pip install ultralytics")

    device = None if args.device == "auto" else args.device
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    t_start = time.time()

    model = YOLO(args.model)
    extra = {"lr0": args.lr0} if args.lr0 > 0 else {}
    train_yaml, oversampled = os.path.abspath(args.data), {}
    if args.oversample_bleeding:
        train_yaml, oversampled = oversampled_data(args.data, out, args.oversample_bleeding)
    model.train(data=train_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=args.patience, workers=args.workers, device=device,
                optimizer=args.optimizer, warmup_epochs=args.warmup_epochs, **extra,
                project=out, name="train", exist_ok=True, seed=42,
                fliplr=0.5, flipud=0.5, degrees=15, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, plots=True)

    best_src = os.path.join(out, "train", "weights", "best.pt")
    best = os.path.join(out, "best.pt")
    shutil.copy2(best_src, best)
    model = YOLO(best)

    # box-level metrics on the test split
    m = model.val(data=os.path.abspath(args.data), split="test", imgsz=args.imgsz, device=device,
                  project=out, name="test", exist_ok=True, plots=True)
    box = {"mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4),
           "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4)}

    # frame-level alarm: tune the threshold on VAL, report on TEST
    root = os.path.dirname(os.path.abspath(args.data))
    vt, vs, vsrc = frame_scores(model, os.path.join(root, "images", "val"), os.path.join(root, "labels", "val"),
                                args.imgsz, device)
    tune_on = "all val frames"
    if args.tune_source:
        idx = [i for i, x in enumerate(vsrc) if x == args.tune_source]
        if not idx or not any(vt[i] for i in idx) or all(vt[i] for i in idx):
            sys.exit(f"--tune-source {args.tune_source}: needs val frames of that source with and without bleeding "
                     f"(sources in val: {sorted(set(vsrc))})")
        vt, vs = [vt[i] for i in idx], [vs[i] for i in idx]
        tune_on = f"{len(idx)} {args.tune_source} val frames ({sum(vt)} with bleeding)"
    tuned = tune_threshold(vt, vs, args.target_spec, args.conf)
    tt, ts, tsrc = frame_scores(model, os.path.join(root, "images", "test"), os.path.join(root, "labels", "test"),
                          args.imgsz, device)
    fm_def, fm = frame_metrics(tt, ts, args.conf), frame_metrics(tt, ts, tuned)
    val_tuned = frame_metrics(vt, vs, tuned)

    def block(title, m):
        return [title,
                f"  sensitivity    {m['sensitivity']:.3f}   (bleeding frames caught: {m['tp']}/{m['tp'] + m['fn']})",
                f"  specificity    {m['specificity']:.3f}   (clean frames without alarm: {m['tn']}/{m['tn'] + m['fp']})",
                f"  accuracy       {m['accuracy']:.3f}"]

    lines = ["BLEEDING DETECTOR - TEST SPLIT", "=" * 50,
             "Box level (where is the blood?):",
             f"  mAP@0.5        {box['mAP50']:.3f}",
             f"  mAP@0.5:0.95   {box['mAP50_95']:.3f}",
             f"  precision      {box['precision']:.3f}",
             f"  recall         {box['recall']:.3f}", ""]
    lines += block(f"Frame level, default alarm (conf {args.conf}), {fm_def['frames']} frames:", fm_def) + [""]
    lines += block(f"Frame level, TUNED alarm (conf {tuned}, chosen on {tune_on} for specificity >= {args.target_spec}):", fm)
    src_m = per_source(tt, ts, tsrc, tuned)
    cmp_info, cmp_src = None, {}
    if args.compare:
        cconf = alarm_conf_of(args.compare, args.conf)
        csz = model_imgsz(args.compare, args.imgsz)   # each model at the size it was trained for
        ct, cs, csrc = frame_scores(YOLO(args.compare), os.path.join(root, "images", "test"),
                                    os.path.join(root, "labels", "test"), csz, device)
        cmp_src = per_source(ct, cs, csrc, cconf)
        cmp_info = {"model": args.compare, "conf": cconf, "imgsz": csz, "frame": frame_metrics(ct, cs, cconf), "per_source": cmp_src}
    if len(src_m) > 1 or cmp_info:
        cname = os.path.basename(os.path.dirname(os.path.abspath(args.compare))) if cmp_info else ""
        lines += ["", "Frame level per source (tuned alarm)" + (f"; right of | : {cname} (conf {cmp_info['conf']}, "
                                                                   f"{cmp_info['imgsz']} px) on the same frames:" if cmp_info else ":"),
                  f"  {'source':<26}{'frames':>7}{'caught':>10}{'clean OK':>10}" + (f"   |{'caught':>9}{'clean OK':>10}" if cmp_info else "")]
        for name, m in src_m.items():
            row = f"  {name:<26}{m['frames']:>7}{m['sensitivity']:>10.3f}{m['specificity']:>10.3f}"
            if name in cmp_src:
                row += f"   |{cmp_src[name]['sensitivity']:>9.3f}{cmp_src[name]['specificity']:>10.3f}"
            lines.append(row)
        lines.append("  caught = bleeding frames with alarm (sensitivity); clean OK = clean frames without alarm (specificity)")
    # better on the new (non-WCE) frames than the compared model, without losing more than 3 points on WCE?
    mouth_better = judge_vs_compare(src_m, cmp_src) if cmp_info else None
    if cmp_info:
        lines.append(f"  better than {cname} on the mouth frames ((caught + clean OK) / 2, decides the live pick): "
                     + {True: "yes", False: "no", None: "not judged (the mouth test frames need both bleeding and clean frames)"}[mouth_better])
        if "wce" in src_m and "wce" in cmp_src:
            d = (balanced(src_m["wce"]) - balanced(cmp_src["wce"])) * 100
            lines.append(f"  WCE (gut) frames, for information: {d:+.1f} points vs {cname}")
    lines += ["", f"live_demo.py uses conf {tuned} automatically (saved in alarm.json)."]
    rep = "\n".join(lines)
    print("\n" + rep)
    with open(os.path.join(out, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    with open(os.path.join(out, "alarm.json"), "w") as f:
        json.dump({"conf": tuned, "target_spec": args.target_spec, "tuned_on": tune_on, "val": val_tuned}, f, indent=2)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                         cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:  # noqa: BLE001
        commit = ""
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({"version": os.path.basename(out), "kind": "bleeding_detector",
                   "trained_at": time.strftime("%Y-%m-%d %H:%M"), "git_commit": commit, "note": args.note,
                   "start_weights": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
                   "oversample_bleeding": oversampled, "alarm_tuned_on": tune_on,
                   "optimizer": args.optimizer, "lr0": args.lr0,
                   "box": box, "frame_default": fm_def, "frame": fm, "alarm_conf": tuned,
                   "frame_per_source": src_m, "compare": cmp_info, "better_than_compare": mouth_better,
                   "target_spec": args.target_spec, "data": os.path.abspath(args.data),
                   "train_minutes": round((time.time() - t_start) / 60, 1)}, f, indent=2)
    print(f"\nSaved {best}")


if __name__ == "__main__":
    main()
