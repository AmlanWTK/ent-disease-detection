"""
live_demo.py - Live mouth disease prediction from the USB endoscope camera,
plus a frame/video recorder for collecting our own dataset.

Usage (Windows, from the repo root):
    python src\\mouth\\live_demo.py --model models\\mouth_mod_v1\\best.pt
    python src\\mouth\\live_demo.py --model ... --camera 1          # if 0 is the laptop webcam
    python src\\mouth\\live_demo.py --list-cameras                   # find the endoscope index
    python src\\mouth\\live_demo.py --model ... --bleed-model models\\bleeding_v1\\best.pt   # + bleeding boxes
    python src\\mouth\\live_demo.py                                  # no model: quality check + recording only

Keys:
    q / Esc   quit
    s         save the current raw frame to --save-dir/frames/
    r         start / stop recording a video to --save-dir/videos/
    space     freeze / unfreeze the display

How it decides what to show:
  1. Quality gate: frames that are too blurry, too dark, too bright or full of
     LED glare are skipped (shown as "BAD FRAME: reason").
  2. The model runs on good frames. Probabilities are averaged over the last
     --smooth good frames, so one odd frame does not flip the answer.
     If cancer_boost.json (from tune_cancer.py) is next to the model, the cancer
     probability is multiplied by its weight first, so fewer cancers are missed.
  3. If the averaged top probability is below --min-conf it shows "uncertain".
  4. With --bleed-model, a YOLO detector draws red boxes around blood. The
     "BLEEDING" alarm turns on only when blood was found in at least
     --bleed-min-hits of the last --bleed-window good frames.

IMPORTANT: a model trained only on MOD (web/clinic photos, 7 diseases, no
"healthy" class) WILL give a disease name for healthy tissue. Treat this demo
as a pipeline test until the model is trained with our own endoscope frames.
"""

import argparse
import collections
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def frame_quality(bgr, blur_min, dark_max, bright_min, glare_max):
    """Returns (ok, reason, stats)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (320, int(320 * gray.shape[0] / gray.shape[1])))
    sharp = cv2.Laplacian(small, cv2.CV_64F).var()
    mean = float(small.mean())
    glare = float((small >= 250).mean())
    stats = {"sharp": sharp, "bright": mean, "glare": glare}
    if mean < dark_max:
        return False, "too dark", stats
    if mean > bright_min:
        return False, "too bright", stats
    if glare > glare_max:
        return False, "LED glare", stats
    if sharp < blur_min:
        return False, "blurry / out of focus", stats
    return True, "", stats


def open_camera(index, width, height, backend):
    api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2,
           "avf": cv2.CAP_AVFOUNDATION}[backend]
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # most USB endoscopes stream MJPEG
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras(backend, max_index=6):
    for i in range(max_index):
        cap = open_camera(i, 1280, 720, backend)
        if cap is None:
            continue
        ok, frame = cap.read()
        if ok:
            print(f"camera {i}: {frame.shape[1]}x{frame.shape[0]}")
        cap.release()


def put(img, text, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Live endoscope demo / recorder")
    ap.add_argument("--model", help="best.pt from train_classifier.py (optional)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", default="dshow" if os.name == "nt" else "auto",
                    choices=["auto", "dshow", "msmf", "v4l2", "avf"])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--smooth", type=int, default=10, help="Average predictions over N good frames")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--members", type=int, default=0,
                    help="Use only the first N models of an ensemble (faster on CPU; 0 = all)")
    ap.add_argument("--cancer-boost", type=float, default=None,
                    help="Multiply the cancer probability (default: cancer_boost.json next to the model; 1 = off)")
    ap.add_argument("--blur-min", type=float, default=40.0, help="Min Laplacian variance (lower = allow blurrier)")
    ap.add_argument("--dark-max", type=float, default=35.0)
    ap.add_argument("--bright-min", type=float, default=235.0)
    ap.add_argument("--glare-max", type=float, default=0.08, help="Max fraction of saturated pixels")
    ap.add_argument("--bleed-model", help="best.pt from src/bleeding/train_detector.py (optional)")
    ap.add_argument("--bleed-conf", type=float, default=None,
                    help="Box confidence for the alarm (default: alarm.json next to the model, else 0.35)")
    ap.add_argument("--bleed-imgsz", type=int, default=None,
                    help="Detector input size (default: the size it was trained at, from metrics.json, else 320)")
    ap.add_argument("--bleed-window", type=int, default=10)
    ap.add_argument("--bleed-min-hits", type=int, default=4)
    ap.add_argument("--save-dir", default="captures")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--list-cameras", action="store_true")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras(args.backend)
        return

    model = classes = tf = device = None
    if args.model:
        import torch
        from PIL import Image
        from common import eval_transform, load_checkpoint, pick_device
        device = pick_device(args.device)
        model, ck = load_checkpoint(args.model, device, args.members)
        classes = ck["classes"]
        tf = eval_transform(ck["img"])
        print(f"model: {ck['arch']} @ {ck['img']}px x {ck['n_members']} member(s)  classes: {classes}  device: {device}")
        boost_w = np.ones(len(classes), dtype=np.float32)
        boost_file = os.path.join(os.path.dirname(os.path.abspath(args.model)), "cancer_boost.json")
        if args.cancer_boost is None and os.path.exists(boost_file):
            import json
            with open(boost_file) as f:
                b = json.load(f)
            args.cancer_boost, boost_cls = float(b["weight"]), b["class"]
        else:
            boost_cls = "cancer"
        if args.cancer_boost and boost_cls in classes:
            boost_w[classes.index(boost_cls)] = args.cancer_boost
            print(f"{boost_cls} probability x {args.cancer_boost} (catches more {boost_cls}; see cancer_boost_report.txt)")

    bleed = None
    if args.bleed_model:
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("--bleed-model needs:  pip install ultralytics")
        bleed = YOLO(args.bleed_model)
        if args.bleed_conf is None:
            alarm = os.path.join(os.path.dirname(os.path.abspath(args.bleed_model)), "alarm.json")
            args.bleed_conf = 0.35
            if os.path.exists(alarm):
                import json
                with open(alarm) as f:
                    args.bleed_conf = float(json.load(f)["conf"])
        if args.bleed_imgsz is None:   # the alarm threshold is only valid at the size the detector was trained at
            mpath = os.path.join(os.path.dirname(os.path.abspath(args.bleed_model)), "metrics.json")
            args.bleed_imgsz = 320
            if os.path.exists(mpath):
                import json
                with open(mpath) as f:
                    args.bleed_imgsz = int(json.load(f).get("imgsz", 320))
        print(f"bleeding detector: {args.bleed_model}  (alarm conf {args.bleed_conf}, {args.bleed_imgsz} px)")
    bleed_hist = collections.deque(maxlen=args.bleed_window)

    cap = open_camera(args.camera, args.width, args.height, args.backend)
    if cap is None:
        sys.exit(f"Cannot open camera {args.camera}. Try --list-cameras or another --backend.")
    os.makedirs(os.path.join(args.save_dir, "frames"), exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, "videos"), exist_ok=True)

    probs_hist = collections.deque(maxlen=args.smooth)
    writer, frozen, shown = None, False, None
    fps, t_last = 0.0, time.time()
    while True:
        if not frozen:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed")
                break
            if writer is not None:
                writer.write(frame)
            good, reason, st = frame_quality(frame, args.blur_min, args.dark_max, args.bright_min, args.glare_max)
            view = frame.copy()
            if model is not None and good:
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    p = torch.softmax(model(tf(rgb)[None].to(device)), 1)[0].cpu().numpy() * boost_w
                    p = p / p.sum()
                probs_hist.append(p)
            boxes = []
            if bleed is not None and good:
                r = bleed.predict(frame, conf=args.bleed_conf, imgsz=args.bleed_imgsz, verbose=False)[0]
                boxes = [(b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes]
                bleed_hist.append(len(boxes) > 0)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
            t_last = now

            for (x1, y1, x2, y2), c in boxes:
                cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                cv2.putText(view, f"blood {c:.2f}", (int(x1), max(int(y1) - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            y = 25
            if not good:
                put(view, f"BAD FRAME: {reason}", y, (0, 0, 255))
            elif model is None:
                put(view, "frame OK (no model loaded)", y, (0, 255, 0))
            if model is not None and probs_hist:
                avg = np.mean(probs_hist, axis=0)
                order = np.argsort(avg)[::-1]
                top = order[0]
                y += 28
                if avg[top] >= args.min_conf:
                    put(view, f"{classes[top]}  {avg[top] * 100:.0f}%", y, (0, 255, 255), 0.8)
                else:
                    put(view, f"uncertain (best: {classes[top]} {avg[top] * 100:.0f}%)", y, (200, 200, 200), 0.7)
                for k in order[1:3]:
                    y += 22
                    put(view, f"{classes[k]}  {avg[k] * 100:.0f}%", y, scale=0.5)
            if bleed is not None:
                hits = sum(bleed_hist)
                y += 30
                if hits >= args.bleed_min_hits:
                    put(view, f"BLEEDING DETECTED ({hits}/{len(bleed_hist)} frames)", y, (0, 0, 255), 0.8)
                else:
                    put(view, f"no bleeding ({hits}/{len(bleed_hist)} frames)", y, (0, 200, 0), 0.6)
            h = view.shape[0]
            put(view, f"sharp {st['sharp']:.0f}  bright {st['bright']:.0f}  glare {st['glare'] * 100:.1f}%  "
                      f"{fps:.0f} fps", h - 35, scale=0.45)
            put(view, "q quit | s save frame | r record | space freeze" + ("   [REC]" if writer else ""),
                h - 12, (0, 0, 255) if writer else (255, 255, 255), 0.45)
            shown = view
        cv2.imshow("mouth endoscope", shown)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if key == ord("s"):
            path = os.path.join(args.save_dir, "frames", f"{stamp}_{int(time.time() * 1000) % 1000:03d}.png")
            cv2.imwrite(path, frame)
            print(f"saved {path}")
        elif key == ord("r"):
            if writer is None:
                path = os.path.join(args.save_dir, "videos", f"{stamp}.avi")
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20,
                                         (frame.shape[1], frame.shape[0]))
                print(f"recording {path}")
            else:
                writer.release()
                writer = None
                print("recording stopped")
        elif key == ord(" "):
            frozen = not frozen

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
