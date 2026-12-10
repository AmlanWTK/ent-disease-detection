"""
train_classifier.py - Train a real-time mouth disease classifier from split.csv
(made by scripts/make_group_split.py).

Usage (Windows, from the repo root):
    # one model (as v1 / v2):
    python src\\mouth\\train_classifier.py --data data\\mouth\\mod --split data\\mouth\\mod\\split_v1\\split.csv ^
        --out models\\mouth_mod_v1

    # improved (v3): 5-model ensemble, EfficientNet-B0 at 320 px, two-stage training,
    # MixUp/CutMix and flip test-time augmentation:
    python src\\mouth\\train_classifier.py --data ... --split ... --out models\\mouth_mod_v3 ^
        --merge MC,OC=cancer --arch efficientnet_b0 --img 320 --folds 5 --freeze-epochs 2 --mix 0.5 --tta

    # faster smoke test:
    python src\\mouth\\train_classifier.py --data ... --split ... --out models\\tmp --epochs 1 --limit 64

Main options:
    --arch mobilenet_v3_large | efficientnet_b0 | efficientnet_b2 | convnext_tiny | resnet50 | vit_b_16 | inception_resnet_v2 |
           dinov2_small | dinov2_base   (DINOv2: pip install transformers; use a GPU)
    --backbone-lr-mult 0.1    pretrained body learns 10x slower than the new last layer (for DINOv2)
    --img 224                 input size (320 sees more detail, ~2x slower)
    --folds K                 K>1: pool train+val, train K models on K group-folds, ensemble them.
                              The TEST split is never touched, so results stay comparable with v1/v2.
    --repeats R               with --folds K: repeat the K-fold training R times with differently shuffled
                              folds and new seeds -> a K*R-model ensemble (repeat 1 = the same folds as before)
    --freeze-epochs N         two-stage training: first N epochs train only the new last layer
    --mix P                   use MixUp or CutMix on a fraction P of the training batches
    --tta                     test-time augmentation: average predictions over 4 flips
    --no-endoscope-aug        turn off the endoscope-look augmentation
    --merge "MC,OC=cancer"    train on merged classes (repeat the option for more merges)
    --note "text"             why this model was trained (saved in metrics.json, shown in docs/model_results.md)

Outputs in --out:
    best.pt            weights (one model, or all ensemble members) + class names + settings
    model.onnx         same model in ONNX (for deployment)
    history.csv        loss / accuracy / macro-F1 per epoch (fold*/history.csv with --folds)
    test_report.txt    per-class precision / recall / F1 on the TEST split, with 95% intervals
                       and an ablation table (one model vs ensemble, with / without TTA)
    confusion_test.png confusion matrix on the TEST split
    metrics.json       summary numbers (read by scripts/model_results.py)
    test_predictions.csv  every test image: true class, predicted class, probabilities
"""

import argparse
import csv
import json
import gc
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ARCHS, Ensemble, build_model, enable_grad_checkpoint, eval_transform, head_of,  # noqa: E402
                    pick_device, train_transform)


class CsvImages(Dataset):
    def __init__(self, root, rows, class_to_idx, tf):
        self.root, self.rows, self.c2i, self.tf = root, rows, class_to_idx, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(os.path.join(self.root, r["path"])) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        return self.tf(im), self.c2i[r["class"]]


def read_split(csv_path, root):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:  # split.csv may have been made on another OS
        r["path"] = r["path"].replace("\\", os.sep).replace("/", os.sep)
        if r["path"].startswith(".."):   # external photos (import_external.py): resolve the ".." as text
            r["path"] = os.path.normpath(os.path.join(os.path.abspath(root), r["path"]))  # absolute
        r.setdefault("group", r["path"])
    missing = [r["path"] for r in rows if not os.path.exists(os.path.join(root, r["path"]))]
    if missing:
        sys.exit(f"{len(missing)} images in {csv_path} not found under {root}, e.g. {missing[0]}\n"
                 f"--data must be the same folder that was given to make_group_split.py")
    # "extra" = external photos added by scripts/import_external.py: used for TRAINING only
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test", "extra")}
    return by


def parse_merges(specs):
    """["MC,OC=cancer"] -> {"MC": "cancer", "OC": "cancer"}"""
    m = {}
    for spec in specs or []:
        if "=" not in spec:
            sys.exit(f"--merge must look like 'A,B=new_name', got {spec!r}")
        src, dst = spec.split("=", 1)
        for c in src.split(","):
            if c.strip():
                m[c.strip()] = dst.strip()
    return m


def group_folds(rows, k, seed):
    """Split rows into k folds. Near-duplicate groups stay together (no leakage);
    each group goes to the fold that has the fewest images of its class."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    items = list(groups.items())
    random.Random(seed).shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))
    cnt, tot, fold_of = [Counter() for _ in range(k)], [0] * k, {}
    for g, rs in items:
        c = Counter(r["class"] for r in rs).most_common(1)[0][0]
        f = min(range(k), key=lambda i: (cnt[i][c], tot[i]))
        fold_of[g] = f
        cnt[f][c] += len(rs)
        tot[f] += len(rs)
    return [[r for g, rs in groups.items() if fold_of[g] == i for r in rs] for i in range(k)]


def fold_seed(seed, rep):
    """Fold-shuffle seed of repeat `rep` (0-based). Repeat 0 keeps the old folds, so a
    --repeats run contains exactly the folds of the matching --folds-only model."""
    return seed + 1000 * rep


def oof_average(parts):
    """parts: list of (rows, probs). Average the probabilities of each image over the repeats
    (every repeat predicts every train+val image once, from a member that did not train on it)."""
    acc, ys, order = {}, {}, []
    for rows, p in parts:
        for r, pi in zip(rows, p):
            if r["path"] not in acc:
                order.append(r["path"])
                acc[r["path"]] = []
            acc[r["path"]].append(pi)
            ys[r["path"]] = r["class"]
    return order, np.stack([np.mean(acc[k], 0) for k in order]), [ys[k] for k in order]


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def macro_f1(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(f1.mean()), prec, rec, f1


def bootstrap_ci(y_true, y_pred, n_cls, reps=2000, seed=0):
    """95% interval of accuracy and macro-F1 by resampling the test images."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        cm = confusion(y_true[i], y_pred[i], n_cls)
        accs.append(np.trace(cm) / n)
        f1s.append(macro_f1(cm)[0])
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]  # noqa: E731
    return q(accs), q(f1s)


@torch.no_grad()
def evaluate(model, loader, device, n_cls):
    model.eval()
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    loss_sum, n = 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += crit(out, y).item()
        n += len(y)
        for t, p in zip(y.cpu().numpy(), out.argmax(1).cpu().numpy()):
            cm[t, p] += 1
    return loss_sum / max(n, 1), cm


@torch.no_grad()
def predict(models, loader, device, tta):
    """Average softmax over models (ensemble) and, with tta, over 4 flips.
    Members are kept on the CPU and moved to the GPU one at a time, so a 10-model ensemble fits in a capped
    share of a shared GPU (each member goes back to where it was afterwards)."""
    total, Y = None, None
    for m in models:
        home = next(m.parameters()).device
        m.to(device).eval()
        P, Ys = [], []
        for x, y in loader:
            x = x.to(device)
            views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
            P.append((sum(torch.softmax(m(v), 1) for v in views) / len(views)).cpu())
            Ys.append(y)
        m.to(home)
        p = torch.cat(P)
        total = p if total is None else total + p
        Y = torch.cat(Ys)
    return (total / len(models)).numpy(), Y.numpy()


def mix_batch(x, y, alpha=0.4):
    """MixUp (blend two images) or CutMix (paste a patch of one image into another)."""
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    if random.random() < 0.5:
        x = lam * x + (1 - lam) * x[idx]
    else:
        x = x.clone()
        H, W = x.shape[2:]
        r = np.sqrt(1 - lam)
        h, w = int(H * r), int(W * r)
        cy, cx = random.randint(0, H - 1), random.randint(0, W - 1)
        y1, y2 = max(cy - h // 2, 0), min(cy + h // 2, H)
        x1, x2 = max(cx - w // 2, 0), min(cx + w // 2, W)
        x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    return x, y, y[idx], lam


def make_optimizer(params, lr, wd, n_steps):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)   # params may be groups with their own lr
    warm = min(max(n_steps // 10, 1), n_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(n_steps - warm, 1))))
    return opt, sched


def param_groups(model, lr, mult):
    """With --backbone-lr-mult < 1 the pretrained body learns slower than the new last layer
    (standard for fine-tuning vision transformers such as DINOv2)."""
    if mult == 1.0:
        return model.parameters()
    head = set(id(p) for p in head_of(model).parameters())
    return [{"params": [p for p in model.parameters() if id(p) not in head], "lr": lr * mult},
            {"params": list(head_of(model).parameters()), "lr": lr}]


def train_one(args, root, train_rows, val_rows, classes, out_dir, device, seed):
    """Train one model; returns it with the best-validation weights loaded."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    c2i = {c: i for i, c in enumerate(classes)}
    pin = device.type == "cuda"
    dl_kw = dict(num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    train_dl = DataLoader(CsvImages(root, train_rows, c2i, train_transform(args.img, not args.no_endoscope_aug)),
                          batch_size=args.bs, shuffle=True, drop_last=len(train_rows) > args.bs, **dl_kw)
    val_dl = DataLoader(CsvImages(root, val_rows, c2i, eval_transform(args.img)), batch_size=args.bs, **dl_kw)

    # class weights against imbalance (inverse frequency, mean 1)
    cnt = Counter(r["class"] for r in train_rows)
    w = torch.tensor([len(train_rows) / (len(classes) * max(cnt[c], 1)) for c in classes], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.1)

    model = build_model(args.arch, len(classes), pretrained=not args.no_pretrained).to(device)
    if args.grad_checkpoint:   # recompute activations in the backward pass: much less GPU memory, ~30% slower
        if not enable_grad_checkpoint(model):
            sys.exit("--grad-checkpoint is only supported for the dinov2_* and vit_b_16 networks")
    per_ep = max(len(train_dl), 1)
    freeze = min(args.freeze_epochs, args.epochs - 1)
    if freeze > 0:   # stage 1: only the new last layer learns, the pretrained body is kept as is
        for p in model.parameters():
            p.requires_grad = False
        for p in head_of(model).parameters():
            p.requires_grad = True
        opt, sched = make_optimizer(head_of(model).parameters(), args.lr * 3, args.wd, freeze * per_ep)
    else:
        opt, sched = make_optimizer(param_groups(model, args.lr, args.backbone_lr_mult), args.lr, args.wd,
                                    args.epochs * per_ep)
    use_amp = device.type == "cuda"
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))

    hist_path = os.path.join(out_dir, "history.csv")
    best_f1, best_ep, bad = -1.0, 0, 0
    ckpt_path = os.path.join(out_dir, "best.pt")
    last_path = os.path.join(out_dir, "last.pt")          # --resume: state after the latest finished epoch
    done_path = os.path.join(out_dir, "train_done.json")  # --resume: this model finished training
    start_ep = 1
    if args.resume and os.path.exists(done_path) and os.path.exists(ckpt_path):
        with open(done_path) as f:
            d = json.load(f)
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
        print(f"  [resume] {out_dir} already trained (best epoch {d['best_ep']}): skipped", flush=True)
        return model.eval(), d["best_f1"], d["best_ep"]
    if args.resume and os.path.exists(last_path):
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        if freeze > 0 and st["epoch"] >= freeze + 1:   # stage 2 had started: rebuild its optimizer first
            for p in model.parameters():
                p.requires_grad = True
            opt, sched = make_optimizer(param_groups(model, args.lr, args.backbone_lr_mult), args.lr, args.wd,
                                        (args.epochs - freeze) * per_ep)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        best_f1, best_ep, bad, start_ep = st["best_f1"], st["best_ep"], st["bad"], st["epoch"] + 1
        random.setstate(st["rng_py"])
        np.random.set_state(st["rng_np"])
        torch.set_rng_state(st["rng_torch"].cpu())
        if device.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in st["rng_cuda"]])
        if os.path.exists(hist_path):      # drop history rows of an epoch that ran after the last saved state
            with open(hist_path, newline="") as f:
                hrows = list(csv.reader(f))
            with open(hist_path, "w", newline="") as f:
                csv.writer(f).writerows([r for r in hrows if not r[0].isdigit() or int(r[0]) <= st["epoch"]])
        print(f"  [resume] {out_dir}: continuing after epoch {st['epoch']} (best so far epoch {best_ep}, "
              f"val macro-F1 {best_f1:.3f})", flush=True)
    else:
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr", "sec"])
    if start_ep > 1 and start_ep - 1 > freeze and bad >= args.patience:
        start_ep = args.epochs + 1         # it had already stopped early; only the bookkeeping below was missing
    for ep in range(start_ep, args.epochs + 1):
        if freeze > 0 and ep == freeze + 1:   # stage 2: everything learns
            for p in model.parameters():
                p.requires_grad = True
            opt, sched = make_optimizer(param_groups(model, args.lr, args.backbone_lr_mult), args.lr, args.wd,
                                        (args.epochs - freeze) * per_ep)
            print("  -- stage 2: training the whole network")
        model.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            mixed = args.mix > 0 and random.random() < args.mix
            if mixed:
                x, ya, yb, lam = mix_batch(x, y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
                loss = lam * crit(out, ya) + (1 - lam) * crit(out, yb) if mixed else crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            tn += len(y)
        vl, cm = evaluate(model, val_dl, device, len(classes))
        vf1 = macro_f1(cm)[0]
        vacc = np.trace(cm) / max(cm.sum(), 1)
        sec = time.time() - t0
        mem = f" | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
        print(f"ep {ep:3d}/{args.epochs}  train loss {tl / tn:.3f} acc {tc / tn:.3f} | "
              f"val loss {vl:.3f} acc {vacc:.3f} macroF1 {vf1:.3f} | {sec:.0f}s{mem}", flush=True)
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(tl / tn, 4), round(tc / tn, 4), round(vl, 4), round(vacc, 4),
                                    round(vf1, 4), opt.param_groups[0]["lr"], round(sec, 1)])
        if vf1 > best_f1:
            best_f1, best_ep, bad = vf1, ep, 0
            torch.save({"model": model.state_dict(), "arch": args.arch, "classes": classes, "img": args.img,
                        "epoch": ep, "val_macro_f1": vf1, "args": vars(args)}, ckpt_path)
        elif ep > freeze:
            bad += 1
        if args.resume:
            tmp = last_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep, "best_f1": best_f1, "best_ep": best_ep, "bad": bad,
                        "rng_py": random.getstate(), "rng_np": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, tmp)
            os.replace(tmp, last_path)     # atomic: a stop while saving leaves the previous epoch intact
        if ep > freeze and bad >= args.patience:
            print(f"early stop: no val macro-F1 gain for {args.patience} epochs")
            break
    if args.resume:
        with open(done_path, "w") as f:
            json.dump({"best_f1": best_f1, "best_ep": best_ep}, f)
        if os.path.exists(last_path):
            os.remove(last_path)           # ~1 GB for DINOv2-base; no longer needed
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    return model.eval(), best_f1, best_ep


def save_confusion(cm, classes, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(1.1 * len(classes) + 2, 1.1 * len(classes) + 1.5))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:  # noqa: BLE001
        return ""


def main():
    ap = argparse.ArgumentParser(description="Train a mouth disease classifier from split.csv")
    ap.add_argument("--data", required=True, help="Dataset folder that split.csv paths are relative to")
    ap.add_argument("--split", required=True, help="split.csv from make_group_split.py")
    ap.add_argument("--out", required=True, help="Output folder, e.g. models/mouth_mod_v1")
    ap.add_argument("--arch", default="mobilenet_v3_large", choices=ARCHS)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="Save GPU memory (DINOv2, ViT-B/16), e.g. for --img 336 or a shared GPU; same results, slower")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0,
                    help="Learning rate of the pretrained body = lr x this (e.g. 0.1 for DINOv2)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0),
                    help="Cap this job's GPU memory at this fraction of the card (e.g. 0.55 = 5.5 of 10 GB) so another "
                         "job keeps the rest; going over raises out-of-memory instead of slowing the whole GPU. "
                         "Default: environment variable GPU_MEM_FRACTION, else no cap")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TRAIN_WORKERS") or 4),
                    help="Data-loading processes. On Windows each one loads its own copy of torch + CUDA (~1-2 GB of "
                         "virtual memory); lower it if you see 'WinError 1455: the paging file is too small'. "
                         "Default: environment variable TRAIN_WORKERS, else 4")
    ap.add_argument("--patience", type=int, default=8, help="Stop after N epochs without val macro-F1 gain")
    ap.add_argument("--resume", action="store_true",
                    help="Save the full training state after every epoch (last.pt) and, when run again with the same "
                         "--out, continue from it; models (or ensemble members) that finished are not retrained")
    ap.add_argument("--folds", type=int, default=0, help="K>1: train a K-model ensemble on group folds of train+val")
    ap.add_argument("--repeats", type=int, default=1,
                    help="With --folds K: repeat K-fold training R times on reshuffled folds (K*R-model ensemble)")
    ap.add_argument("--freeze-epochs", type=int, default=0, help="Two-stage: train only the last layer first")
    ap.add_argument("--mix", type=float, default=0.0, help="Fraction of batches with MixUp/CutMix (e.g. 0.5)")
    ap.add_argument("--tta", action="store_true", help="Average test predictions over 4 flips")
    ap.add_argument("--no-endoscope-aug", action="store_true")
    ap.add_argument("--merge", action="append", default=[], metavar="A,B=NEW",
                    help="Merge classes, e.g. --merge MC,OC=cancer (can repeat)")
    ap.add_argument("--note", default="", help="Why this model was trained (goes into metrics.json)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Use only N images per split (smoke test)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.repeats > 1 and args.folds < 2:
        sys.exit("--repeats needs --folds K (K>1)")
    args.repeats = max(args.repeats, 1)
    os.makedirs(args.out, exist_ok=True)
    device = pick_device(args.device)
    if args.arch.startswith("dinov2") and device.type == "mps" and args.device == "auto":
        # tested 2026-11-30: DINOv2 forward on Apple MPS is correct, but training on MPS does not learn
        # (train acc 90%, val stuck at chance). CUDA and CPU are fine.
        print("note: DINOv2 training is broken on Apple MPS, using the CPU instead")
        device = torch.device("cpu")
    if device.type == "cuda":
        gpu = device.index if device.index is not None else torch.cuda.current_device()   # "cuda" -> 0
        if args.gpu_mem_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction, gpu)
            total = torch.cuda.get_device_properties(gpu).total_memory / 2**30
            print(f"GPU memory cap: {args.gpu_mem_fraction:.2f} x {total:.1f} GB = {args.gpu_mem_fraction * total:.1f} GB")
        torch.cuda.reset_peak_memory_stats(gpu)
    t_start = time.time()

    root = os.path.abspath(args.data)
    by = read_split(args.split, root)
    merges = parse_merges(args.merge)
    if merges:
        found = {r["class"] for rows in by.values() for r in rows}
        unknown = sorted(set(merges) - found)
        if unknown:
            sys.exit(f"--merge: class(es) {unknown} not in split.csv (classes: {sorted(found)})")
        for rows in by.values():
            for r in rows:
                r["class"] = merges.get(r["class"], r["class"])
        print(f"merged classes: {merges}")
    if args.limit:
        by = {s: random.Random(args.seed).sample(r, min(args.limit, len(r))) for s, r in by.items()}
    classes = sorted({r["class"] for rows in by.values() for r in rows})
    c2i = {c: i for i, c in enumerate(classes)}
    n_cls = len(classes)
    for s in ("train", "val", "test", "extra"):
        if s == "extra" and not by[s]:
            continue
        print(f"{s:5s}: {len(by[s]):5d}  {dict(sorted(Counter(r['class'] for r in by[s]).items()))}")
    if not by["train"] or not by["val"]:
        sys.exit("split.csv needs train and val rows")
    print(f"device: {device}   arch: {args.arch}   img: {args.img}   endoscope aug: {not args.no_endoscope_aug}   "
          f"folds: {args.folds or 1} x {args.repeats}   two-stage: {args.freeze_epochs}   mix: {args.mix}   tta: {args.tta}")

    # ---- train one model, or K models on group folds of train+val
    members, oof_p, oof_y, fold_info, oof_parts, rep_cv = [], [], [], [], [], []
    if args.folds > 1:
        for rp in range(args.repeats):
            folds = group_folds(by["train"] + by["val"], args.folds, fold_seed(args.seed, rp))
            parts = []
            for k in range(args.folds):
                val_rows = folds[k]
                train_rows = [r for j, f in enumerate(folds) if j != k for r in f] + by["extra"]
                tag = f"fold{k + 1}" if rp == 0 else f"rep{rp + 1}_fold{k + 1}"
                print(f"\n===== repeat {rp + 1}/{args.repeats}, fold {k + 1}/{args.folds}: "
                      f"train {len(train_rows)}  val {len(val_rows)} =====")
                m, f1, ep = train_one(args, root, train_rows, val_rows, classes, os.path.join(args.out, tag),
                                      device, args.seed + k + 100 * rp)
                members.append(m)
                fold_info.append({"repeat": rp + 1, "fold": k + 1, "val_macro_f1": round(f1, 4), "best_epoch": ep})
                dl = DataLoader(CsvImages(root, val_rows, c2i, eval_transform(args.img)), batch_size=args.bs,
                                num_workers=args.workers)
                p, y = predict([m], dl, device, args.tta)   # out-of-fold predictions
                m.cpu()                                     # finished members wait on the CPU (GPU memory)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                parts.append((val_rows, p))
                if rp == 0:
                    oof_p.append(p)
                    oof_y.append(y)
            cm_r = confusion(np.array([c2i[r["class"]] for rows, _ in parts for r in rows]),
                             np.concatenate([p for _, p in parts]).argmax(1), n_cls)
            rep_cv.append(round(macro_f1(cm_r)[0], 4))
            oof_parts += parts
    else:
        m, f1, ep = train_one(args, root, by["train"] + by["extra"], by["val"], classes, args.out, device, args.seed)
        members.append(m)
        fold_info.append({"fold": 1, "val_macro_f1": round(f1, 4), "best_epoch": ep})

    ckpt = {"arch": args.arch, "classes": classes, "img": args.img, "args": vars(args), "merges": merges}
    if len(members) > 1:
        ckpt["members"] = [m.state_dict() for m in members]
    else:
        ckpt["model"] = members[0].state_dict()
    torch.save(ckpt, os.path.join(args.out, "best.pt"))

    metrics = {"version": os.path.basename(os.path.normpath(args.out)), "kind": "disease_classifier",
               "trained_at": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "note": args.note,
               "arch": args.arch, "img": args.img, "classes": classes, "merges": merges,
               "folds": max(args.folds, 1), "repeats": args.repeats, "n_members": len(members), "freeze_epochs": args.freeze_epochs, "mix": args.mix, "tta": args.tta,
               "endoscope_aug": not args.no_endoscope_aug, "epochs": args.epochs, "lr": args.lr,
               "backbone_lr_mult": args.backbone_lr_mult, "grad_checkpoint": args.grad_checkpoint, "device": str(device),
               "folds_detail": fold_info, "val_macro_f1": round(float(np.mean([f["val_macro_f1"] for f in fold_info])), 4),
               "best_epoch": fold_info[0]["best_epoch"],
               "n_train": len(by["train"]), "n_val": len(by["val"]), "n_test": len(by["test"]),
               "n_extra": len(by["extra"]),
               "extra_per_class": dict(sorted(Counter(r["class"] for r in by["extra"]).items())),
               "split": args.split}
    if oof_p:   # cross-validation score over all train+val images (more reliable than 74 test images)
        cm = confusion(np.concatenate(oof_y), np.concatenate(oof_p).argmax(1), n_cls)
        metrics["cv_macro_f1"] = round(macro_f1(cm)[0], 4)
        metrics["cv_accuracy"] = round(float(np.trace(cm) / cm.sum()), 4)
        print(f"\ncross-validation (out-of-fold, {cm.sum()} images): accuracy {metrics['cv_accuracy']:.3f}  "
              f"macro F1 {metrics['cv_macro_f1']:.3f}")
        if args.repeats > 1:
            _, p_avg, y_avg = oof_average(oof_parts)
            cm_e = confusion(np.array([c2i[c] for c in y_avg]), p_avg.argmax(1), n_cls)
            metrics["cv_macro_f1_repeat1"] = metrics["cv_macro_f1"]
            metrics["cv_macro_f1_per_repeat"] = rep_cv
            metrics["cv_macro_f1"] = round(macro_f1(cm_e)[0], 4)     # the whole K*R ensemble
            metrics["cv_accuracy"] = round(float(np.trace(cm_e) / cm_e.sum()), 4)
            print(f"cross-validation per repeat ({args.folds} models each): {rep_cv}")
            print(f"cross-validation, {len(members)}-model ensemble (each image averaged over {args.repeats} "
                  f"members that did not train on it): accuracy {metrics['cv_accuracy']:.3f}  "
                  f"macro F1 {metrics['cv_macro_f1']:.3f}")

    # ---- test
    if by["test"]:
        test_dl = DataLoader(CsvImages(root, by["test"], c2i, eval_transform(args.img)), batch_size=args.bs,
                             num_workers=args.workers)
        # ablation: what each trick adds, all on the same test images
        rows_ab, final = [], None
        variants = [("one model", members[:1], False), ("one model + flip TTA", members[:1], True)]
        if args.repeats > 1:
            variants += [(f"{args.folds}-model ensemble (repeat 1)", members[:args.folds], False),
                         (f"{args.folds}-model ensemble (repeat 1) + flip TTA", members[:args.folds], True)]
        if len(members) > 1:
            variants += [(f"{len(members)}-model ensemble", members, False),
                         (f"{len(members)}-model ensemble + flip TTA", members, True)]
        for name, ms, tta in variants:
            p, y = predict(ms, test_dl, device, tta)
            cm_v = confusion(y, p.argmax(1), n_cls)
            rows_ab.append((name, float(np.trace(cm_v) / cm_v.sum()), macro_f1(cm_v)[0]))
            if len(ms) == len(members) and tta == args.tta:
                final = (y, p.argmax(1), cm_v, p)
        y, pred, cm, p_final = final
        # per-image predictions (paired tests between models, leak analysis in scripts/leak_experiment.py)
        with open(os.path.join(args.out, "test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "true", "pred"] + [f"p_{c}" for c in classes])
            for r, t, pr, pp in zip(by["test"], y, pred, p_final):
                w.writerow([r["path"], classes[t], classes[pr]] + [round(float(v), 5) for v in pp])
        f1m, prec, rec, f1 = macro_f1(cm)
        acc = np.trace(cm) / max(cm.sum(), 1)
        ci_acc, ci_f1 = bootstrap_ci(y, pred, n_cls)
        used = f"{len(members)}-model ensemble" if len(members) > 1 else "one model"
        lines = [f"TEST  ({len(by['test'])} images; {used}{' + flip TTA' if args.tta else ''}; {args.arch} @ {args.img}px)",
                 "", f"{'class':<14}{'precision':>10}{'recall':>10}{'f1':>8}{'n':>6}"]
        for i, c in enumerate(classes):
            lines.append(f"{c:<14}{prec[i]:>10.3f}{rec[i]:>10.3f}{f1[i]:>8.3f}{cm[i].sum():>6}")
        lines += ["", f"accuracy  {acc:.3f}   (95% interval {ci_acc[0]:.2f}-{ci_acc[1]:.2f})",
                  f"macro F1  {f1m:.3f}   (95% interval {ci_f1[0]:.2f}-{ci_f1[1]:.2f})"]
        if "cv_macro_f1" in metrics:
            lines.append(f"cross-validation on train+val ({sum(len(o) for o in oof_y)} images): "
                         f"accuracy {metrics['cv_accuracy']:.3f}  macro F1 {metrics['cv_macro_f1']:.3f}"
                         + (f"   ({len(members)}-model ensemble; per repeat: {rep_cv})" if args.repeats > 1 else ""))
        lines += ["", "what each part adds (same test images):", f"  {'variant':<42}{'accuracy':>9}{'macro F1':>10}"]
        lines += [f"  {n:<42}{a:>9.3f}{f:>10.3f}" for n, a, f in rows_ab]
        lines += ["", "confusion matrix (rows = true, cols = predicted):", "  " + " ".join(classes)]
        lines += [f"  {c:<10} {' '.join(str(v) for v in cm[i])}" for i, c in enumerate(classes)]
        report = "\n".join(lines)
        print("\n" + report)
        with open(os.path.join(args.out, "test_report.txt"), "w", encoding="utf-8") as f:
            f.write(report + "\n")
        save_confusion(cm, classes, os.path.join(args.out, "confusion_test.png"),
                       f"{metrics['version']} test (macro F1 {f1m:.2f})")
        metrics.update({"test_accuracy": round(float(acc), 4), "test_macro_f1": round(f1m, 4),
                        "test_accuracy_ci95": ci_acc, "test_macro_f1_ci95": ci_f1,
                        "test_recall_per_class": {c: round(float(rec[i]), 4) for i, c in enumerate(classes)},
                        "ablation": [{"variant": n, "accuracy": round(a, 4), "macro_f1": round(f, 4)}
                                     for n, a, f in rows_ab]})

    # ---- ONNX export for deployment (ensemble = one graph that averages its members)
    try:
        net = (Ensemble(members) if len(members) > 1 else members[0]).eval().to("cpu")
        dummy = torch.randn(1, 3, args.img, args.img)
        torch.onnx.export(net, dummy, os.path.join(args.out, "model.onnx"), input_names=["image"],
                          output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=18)
        print(f"exported {os.path.join(args.out, 'model.onnx')}")
    except Exception as e:  # noqa: BLE001
        print(f"ONNX export skipped: {e}")

    metrics["train_minutes"] = round((time.time() - t_start) / 60, 1)
    if device.type == "cuda":
        metrics["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        metrics["gpu_mem_fraction"] = args.gpu_mem_fraction or None
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
