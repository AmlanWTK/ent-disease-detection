"""
live_demo/server.py - Live camera demo of the mouth disease classifier in the browser (RESEARCH DEMO, NOT A DIAGNOSIS).

A small local web server holds the model. The page (live_demo/index.html) shows the camera (USB endoscope or webcam),
a square box you drag over the region of interest, and the model's live label and probabilities for that box.

Usage (Windows PowerShell, repo root):
    .\\live_demo\\run_live_demo.bat
    python live_demo\\server.py --model models\\mouth_mod_v7_dinov2_base\\best.pt     # the 5-model ensemble (faster)
    python live_demo\\server.py --members 5                                          # first 5 of the v9 ensemble
    python live_demo\\server.py --no-model                                           # camera / quality check only
Then the browser opens http://localhost:8000 (the server only listens on this PC; nothing is saved or uploaded).

Prediction = exactly the paper's (scripts/external_eval.py predict_model, src/mouth/common.eval_transform):
  region crop (RGB) -> Resize(int(img * 1.14)) -> CenterCrop(img) -> /255 -> ImageNet mean/std
  -> softmax averaged over the 4 flips (if the model was trained with --tta) and over all ensemble members.
"Uncertain" = top probability below the 90%-target abstention threshold chosen on the model's own out-of-fold
predictions (scripts/paper_stats.threshold_for on oof_predictions.csv), as in the paper; --min-conf if that file
is missing. The cancer boost is NOT applied (the paper reports the unboosted model).
Frames that are too dark, too bright, glared or blurry are not classified (same gate as src/mouth/live_demo.py).
"""

import argparse
import csv
import io
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src", "mouth"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from live_demo import frame_quality  # noqa: E402  (src/mouth/live_demo.py, the endoscope demo's quality gate)

DEFAULT_MODEL = os.path.join("models", "mouth_mod_v9_dinov2_base_x10", "best.pt")
CLASS_TEXT = {"CaS": "Canker sores (aphthous ulcer)", "CoS": "Cold sores (herpes labialis)",
              "Gum": "Gingivostomatitis", "OLP": "Oral lichen planus", "OT": "Oral thrush (candidiasis)",
              "cancer": "Oral / mouth cancer", "MC": "Mouth cancer", "OC": "Oral cancer"}
MAX_BODY = 20 * 1024 * 1024


class Model:
    def __init__(self, path, device, members, tta):
        import torch
        from common import build_model, eval_transform, pick_device
        self.torch = torch
        self.device = pick_device(device)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        states = ck["members"] if "members" in ck else [ck["model"]]
        n_all = len(states)
        if members > 0:
            states = states[:members]
        self.classes = list(ck["classes"])
        self.img = int(ck["img"])
        self.tta = bool(ck.get("args", {}).get("tta")) if tta == "auto" else tta == "on"
        self.tf = eval_transform(self.img)
        self.nets = []
        t0 = time.time()
        for k, sd in enumerate(states, 1):
            m = build_model(ck["arch"], len(self.classes), pretrained=False)
            m.load_state_dict(sd)
            self.nets.append(m.to(self.device).eval())
            print(f"\r  loading network {k}/{len(states)} ({time.time() - t0:.0f} s)", end="", flush=True)
        print()
        self.name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        self.info = {"model": self.name, "arch": ck["arch"], "img": self.img, "classes": self.classes,
                     "class_text": {c: CLASS_TEXT.get(c, c) for c in self.classes},
                     "members": len(self.nets), "members_total": n_all, "tta": self.tta, "device": str(self.device)}
        self.lock = threading.Lock()

    def predict(self, pil):
        torch = self.torch
        x = self.tf(pil)[None].to(self.device)
        views = torch.cat([x, x.flip(3), x.flip(2), x.flip(2).flip(3)]) if self.tta else x
        with self.lock, torch.no_grad():
            p = sum(torch.softmax(m(views), 1).cpu().double().mean(0) for m in self.nets) / len(self.nets)
        return p.numpy()


def abstain_threshold(model_path, target=0.90):
    """The paper's abstention threshold: from oof_predictions.csv next to the model (None if missing)."""
    op = os.path.join(os.path.dirname(os.path.abspath(model_path)), "oof_predictions.csv")
    if not os.path.exists(op):
        return None
    import paper_stats
    with open(op, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cl = [k[2:] for k in rows[0] if k.startswith("p_")]
    p = np.array([[float(r[f"p_{c}"]) for c in cl] for r in rows])
    y = np.array([cl.index(r["true"]) for r in rows])
    return paper_stats.threshold_for(p, y, target)


def make_handler(state):
    page = os.path.join(HERE, "index.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(page, "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self.send(200, state["info"])
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                return self.send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY:
                return self.send(400, {"error": "empty or too large"})
            buf = np.frombuffer(self.rfile.read(n), np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)        # the region crop from the page; kept in memory only
            if bgr is None:
                return self.send(400, {"error": "not an image"})
            a = state["args"]
            ok, reason, st = frame_quality(bgr, a.blur_min, a.dark_max, a.bright_min, a.glare_max)
            out = {"quality": {"ok": ok, "reason": reason, **{k: round(float(v), 3) for k, v in st.items()}},
                   "size": [int(bgr.shape[1]), int(bgr.shape[0])]}
            model = state["model"]
            if model is not None and (ok or a.no_gate):
                from PIL import Image
                t0 = time.time()
                p = model.predict(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                out.update({"probs": [round(float(v), 5) for v in p], "ms": round(1000 * (time.time() - t0))})
            self.send(200, out)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Live browser demo of the mouth disease classifier (research only)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"best.pt (default {DEFAULT_MODEL})")
    ap.add_argument("--no-model", action="store_true", help="camera and quality check only, no prediction")
    ap.add_argument("--members", type=int, default=0, help="use only the first N ensemble networks (0 = all)")
    ap.add_argument("--tta", choices=["auto", "on", "off"], default="auto",
                    help="flip averaging: auto = as the model was trained (paper setting)")
    ap.add_argument("--device", default="auto", help="auto, cuda, cpu")
    ap.add_argument("--min-conf", type=float, default=0.6,
                    help="'uncertain' threshold if the model has no oof_predictions.csv")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this PC only")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--no-gate", action="store_true", help="classify bad (dark/blurry/glare) frames too")
    ap.add_argument("--blur-min", type=float, default=40.0, help="min sharpness (Laplacian variance)")
    ap.add_argument("--dark-max", type=float, default=35.0)
    ap.add_argument("--bright-min", type=float, default=235.0)
    ap.add_argument("--glare-max", type=float, default=0.08, help="max fraction of saturated pixels")
    args = ap.parse_args()

    model, tau, tau_src = None, None, None
    if not args.no_model:
        if not os.path.exists(args.model):
            sys.exit(f"model not found: {args.model}\n(run from the repo root, give --model, or --no-model "
                     "to test the camera only)")
        print(f"[live] loading {args.model}")
        try:
            model = Model(args.model, args.device, args.members, args.tta)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                sys.exit("GPU out of memory (the card is shared). Try --members 5, or the v7 model, or --device cpu.")
            raise
        tau = abstain_threshold(args.model)
        tau_src = "out-of-fold 90% target (paper)" if tau is not None else "--min-conf (no oof_predictions.csv)"
        if tau is None:
            tau = args.min_conf
        print(f"[live] {model.name}: {model.info['arch']} @ {model.img}px x {len(model.nets)} network(s), "
              f"TTA {'on' if model.tta else 'off'}, device {model.device}; classes {model.classes}")
        print(f"[live] 'uncertain' below {tau:.3f} ({tau_src})")
        # warm-up so the first live frame is not slow
        from PIL import Image
        model.predict(Image.new("RGB", (model.img, model.img), (128, 90, 90)))
    info = dict(model.info) if model else {"model": None, "classes": []}
    info.update({"tau": tau, "tau_source": tau_src, "gate": not args.no_gate})
    state = {"model": model, "info": info, "args": args}

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://localhost:{args.port}"
    print(f"[live] open {url}   (Ctrl+C here to stop)")
    print("[live] RESEARCH DEMO - NOT A DIAGNOSIS. Camera frames stay on this PC and are not saved.")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[live] stopped")


if __name__ == "__main__":
    main()
