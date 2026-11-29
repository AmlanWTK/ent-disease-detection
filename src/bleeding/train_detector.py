"""
train_detector.py - Train the real-time bleeding detector (YOLO) on the dataset
made by scripts/prepare_bleeding_data.py.

Usage (Windows, repo root):
    python src\\bleeding\\train_detector.py --data data\\bleeding\\yolo\\data.yaml --out models\\bleeding_v1

    # fine-tune an existing detector on new data (e.g. after adding mouth images):
    python src\\bleeding\\train_detector.py --data ... --out models\\bleeding_v2 --model models\\bleeding_v1\\best.pt

Outputs in --out:
    best.pt            detector weights (used by src\\mouth\\live_demo.py --bleed-model)
    test_report.txt    box metrics (mAP) + frame-level metrics on the TEST split
    metrics.json
    train\\            full YOLO training logs and plots

Frame-level metrics answer the live-device question: "if a frame contains blood,
does the detector raise the alarm, and how often does it raise it on frames
without blood?" (sensitivity / specificity at --conf).

Note: ultralytics (YOLO) is AGPL-3.0. Fine for research; check the licence
before shipping it in a commercial product.
"""

import argparse
import glob
import json
import os
import shutil
import sys


def frame_metrics(model, img_dir, lab_dir, conf, imgsz, device):
    tp = fn = fp = tn = 0
    paths = sorted(p for p in glob.glob(os.path.join(img_dir, "*")) if os.path.splitext(p)[1].lower()
                   in {".png", ".jpg", ".jpeg", ".bmp"})
    for i in range(0, len(paths), 32):
        batch = paths[i:i + 32]
        results = model.predict(batch, conf=conf, imgsz=imgsz, device=device, verbose=False)
        for p, r in zip(batch, results):
            lab = os.path.join(lab_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
            truth = os.path.exists(lab) and bool(open(lab).read().strip())
            pred = len(r.boxes) > 0
            tp += truth and pred
            fn += truth and not pred
            fp += pred and not truth
            tn += not truth and not pred
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {"frames": len(paths), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": round(sens, 4), "specificity": round(spec, 4),
            "accuracy": round((tp + tn) / max(len(paths), 1), 4)}


def main():
    ap = argparse.ArgumentParser(description="Train the YOLO bleeding detector")
    ap.add_argument("--data", required=True, help="data.yaml from prepare_bleeding_data.py")
    ap.add_argument("--out", required=True, help="Output folder, e.g. models/bleeding_v1")
    ap.add_argument("--model", default="yolo11n.pt", help="Start weights (yolo11n.pt = small and fast)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.35, help="Confidence for the frame-level alarm")
    ap.add_argument("--device", default="auto", help="auto, cpu, 0 (first GPU), mps")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Missing package. Run:  pip install ultralytics")

    device = None if args.device == "auto" else args.device
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    model = YOLO(args.model)
    model.train(data=os.path.abspath(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=args.patience, workers=args.workers, device=device,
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

    # frame-level alarm metrics on the test split
    root = os.path.dirname(os.path.abspath(args.data))
    fm = frame_metrics(model, os.path.join(root, "images", "test"), os.path.join(root, "labels", "test"),
                       args.conf, args.imgsz, device)

    lines = ["BLEEDING DETECTOR - TEST SPLIT", "=" * 50,
             "Box level (where is the blood?):",
             f"  mAP@0.5        {box['mAP50']:.3f}",
             f"  mAP@0.5:0.95   {box['mAP50_95']:.3f}",
             f"  precision      {box['precision']:.3f}",
             f"  recall         {box['recall']:.3f}", "",
             f"Frame level (alarm on/off at conf {args.conf}), {fm['frames']} frames:",
             f"  sensitivity    {fm['sensitivity']:.3f}   (bleeding frames caught: {fm['tp']}/{fm['tp'] + fm['fn']})",
             f"  specificity    {fm['specificity']:.3f}   (clean frames without alarm: {fm['tn']}/{fm['tn'] + fm['fp']})",
             f"  accuracy       {fm['accuracy']:.3f}"]
    rep = "\n".join(lines)
    print("\n" + rep)
    with open(os.path.join(out, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({"box": box, "frame": fm, "conf": args.conf, "imgsz": args.imgsz,
                   "start_weights": args.model, "data": os.path.abspath(args.data)}, f, indent=2)
    print(f"\nSaved {best}")


if __name__ == "__main__":
    main()
