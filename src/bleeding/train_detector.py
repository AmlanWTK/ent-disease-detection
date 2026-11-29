"""
train_detector.py - Train the real-time bleeding detector (YOLO) on the dataset
made by scripts/prepare_bleeding_data.py.

Usage (Windows, repo root):
    python src\\bleeding\\train_detector.py --data data\\bleeding\\yolo\\data.yaml --out models\\bleeding_v1

    # continue training an existing detector (v2), or fine-tune it on new data. Use a small
    # learning rate, or the first epochs undo what the model already learned:
    python src\\bleeding\\train_detector.py --data ... --out models\\bleeding_v2 --model models\\bleeding_v1\\best.pt ^
        --epochs 60 --optimizer AdamW --lr0 0.0003 --warmup-epochs 1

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
    """Per frame: (has blood in the labels, highest box confidence or 0)."""
    paths = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if os.path.splitext(p)[1].lower() in IMG_EXT)
    truth, score = [], []
    for i in range(0, len(paths), 32):
        batch = paths[i:i + 32]
        for p, r in zip(batch, model.predict(batch, conf=0.01, imgsz=imgsz, device=device, verbose=False)):
            lab = os.path.join(lab_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
            truth.append(os.path.exists(lab) and bool(open(lab).read().strip()))
            score.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    return truth, score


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
    for c in [x / 100 for x in range(5, 91)]:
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
    model.train(data=os.path.abspath(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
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
    vt, vs = frame_scores(model, os.path.join(root, "images", "val"), os.path.join(root, "labels", "val"),
                          args.imgsz, device)
    tuned = tune_threshold(vt, vs, args.target_spec, args.conf)
    tt, ts = frame_scores(model, os.path.join(root, "images", "test"), os.path.join(root, "labels", "test"),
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
    lines += block(f"Frame level, TUNED alarm (conf {tuned}, chosen on val for specificity >= {args.target_spec}):", fm)
    lines += ["", f"live_demo.py uses conf {tuned} automatically (saved in alarm.json)."]
    rep = "\n".join(lines)
    print("\n" + rep)
    with open(os.path.join(out, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    with open(os.path.join(out, "alarm.json"), "w") as f:
        json.dump({"conf": tuned, "target_spec": args.target_spec, "val": val_tuned}, f, indent=2)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                         cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:  # noqa: BLE001
        commit = ""
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({"version": os.path.basename(out), "kind": "bleeding_detector",
                   "trained_at": time.strftime("%Y-%m-%d %H:%M"), "git_commit": commit, "note": args.note,
                   "start_weights": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
                   "optimizer": args.optimizer, "lr0": args.lr0,
                   "box": box, "frame_default": fm_def, "frame": fm, "alarm_conf": tuned,
                   "target_spec": args.target_spec, "data": os.path.abspath(args.data),
                   "train_minutes": round((time.time() - t_start) / 60, 1)}, f, indent=2)
    print(f"\nSaved {best}")


if __name__ == "__main__":
    main()
