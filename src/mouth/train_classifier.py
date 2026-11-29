"""
train_classifier.py - Train a real-time mouth disease classifier from split.csv
(made by scripts/make_group_split.py).

Usage (Windows, from the repo root):
    python src\\mouth\\train_classifier.py --data data\\mouth\\mod --split data\\mouth\\mod\\split_v1\\split.csv ^
        --out models\\mouth_mod_v1

    # faster smoke test:
    python src\\mouth\\train_classifier.py --data ... --split ... --out models\\tmp --epochs 1 --limit 64

Main options:
    --arch mobilenet_v3_large | efficientnet_b0 | resnet50   (default mobilenet_v3_large: fastest live)
    --no-endoscope-aug   turn off the endoscope-look augmentation
    --merge "MC,OC=cancer"   train on merged classes (repeat the option for more merges)
    --epochs 30 --img 224 --bs 32 --lr 3e-4

Outputs in --out:
    best.pt            weights + class names + settings (use with live_demo.py)
    model.onnx         same model in ONNX (for deployment)
    history.csv        loss / accuracy / macro-F1 per epoch
    test_report.txt    per-class precision / recall / F1 on the TEST split
    confusion_test.png confusion matrix on the TEST split
    metrics.json       summary numbers
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ARCHS, build_model, eval_transform, pick_device, train_transform  # noqa: E402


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
    missing = [r["path"] for r in rows if not os.path.exists(os.path.join(root, r["path"]))]
    if missing:
        sys.exit(f"{len(missing)} images in {csv_path} not found under {root}, e.g. {missing[0]}\n"
                 f"--data must be the same folder that was given to make_group_split.py")
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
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


def macro_f1(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(f1.mean()), prec, rec, f1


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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8, help="Stop after N epochs without val macro-F1 gain")
    ap.add_argument("--no-endoscope-aug", action="store_true")
    ap.add_argument("--merge", action="append", default=[], metavar="A,B=NEW",
                    help="Merge classes, e.g. --merge MC,OC=cancer (can repeat)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Use only N images per split (smoke test)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = pick_device(args.device)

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
    for s in ("train", "val", "test"):
        print(f"{s:5s}: {len(by[s]):5d}  {dict(sorted(Counter(r['class'] for r in by[s]).items()))}")
    if not by["train"] or not by["val"]:
        sys.exit("split.csv needs train and val rows")
    print(f"device: {device}   arch: {args.arch}   endoscope aug: {not args.no_endoscope_aug}")

    pin = device.type == "cuda"
    dl_kw = dict(num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    train_dl = DataLoader(CsvImages(root, by["train"], c2i, train_transform(args.img, not args.no_endoscope_aug)),
                          batch_size=args.bs, shuffle=True, drop_last=len(by["train"]) > args.bs, **dl_kw)
    val_dl = DataLoader(CsvImages(root, by["val"], c2i, eval_transform(args.img)), batch_size=args.bs, **dl_kw)
    test_dl = (DataLoader(CsvImages(root, by["test"], c2i, eval_transform(args.img)), batch_size=args.bs, **dl_kw)
               if by["test"] else None)

    # class weights against imbalance (inverse frequency, mean 1)
    cnt = Counter(r["class"] for r in by["train"])
    w = torch.tensor([len(by["train"]) / (len(classes) * max(cnt[c], 1)) for c in classes], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.1)

    model = build_model(args.arch, len(classes), pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(len(train_dl), 1)
    warm = min(len(train_dl), steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm
        else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(steps - warm, 1))))
    use_amp = device.type == "cuda"
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))

    hist_path = os.path.join(args.out, "history.csv")
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr", "sec"])

    best_f1, best_ep, bad = -1.0, 0, 0
    ckpt_path = os.path.join(args.out, "best.pt")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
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
        print(f"ep {ep:3d}  train loss {tl / tn:.3f} acc {tc / tn:.3f} | "
              f"val loss {vl:.3f} acc {vacc:.3f} macroF1 {vf1:.3f} | {sec:.0f}s")
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(tl / tn, 4), round(tc / tn, 4), round(vl, 4), round(vacc, 4),
                                    round(vf1, 4), opt.param_groups[0]["lr"], round(sec, 1)])
        if vf1 > best_f1:
            best_f1, best_ep, bad = vf1, ep, 0
            torch.save({"model": model.state_dict(), "arch": args.arch, "classes": classes, "img": args.img,
                        "epoch": ep, "val_macro_f1": vf1, "args": vars(args)}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val macro-F1 gain for {args.patience} epochs")
                break

    # ---- test the best checkpoint
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    metrics = {"arch": args.arch, "classes": classes, "best_epoch": best_ep, "val_macro_f1": round(best_f1, 4),
               "endoscope_aug": not args.no_endoscope_aug, "merges": merges,
               "n_train": len(by["train"]), "n_val": len(by["val"]), "n_test": len(by["test"])}
    if test_dl is not None:
        _, cm = evaluate(model, test_dl, device, len(classes))
        f1m, prec, rec, f1 = macro_f1(cm)
        acc = np.trace(cm) / max(cm.sum(), 1)
        lines = [f"TEST  ({len(by['test'])} images, best epoch {best_ep})", "",
                 f"{'class':<14}{'precision':>10}{'recall':>10}{'f1':>8}{'n':>6}"]
        for i, c in enumerate(classes):
            lines.append(f"{c:<14}{prec[i]:>10.3f}{rec[i]:>10.3f}{f1[i]:>8.3f}{cm[i].sum():>6}")
        lines += ["", f"accuracy  {acc:.3f}", f"macro F1  {f1m:.3f}", "",
                  "confusion matrix (rows = true, cols = predicted):", "  " + " ".join(classes)]
        lines += [f"  {c:<10} {' '.join(str(v) for v in cm[i])}" for i, c in enumerate(classes)]
        report = "\n".join(lines)
        print("\n" + report)
        with open(os.path.join(args.out, "test_report.txt"), "w", encoding="utf-8") as f:
            f.write(report + "\n")
        save_confusion(cm, classes, os.path.join(args.out, "confusion_test.png"),
                       f"{args.arch} test (macro F1 {f1m:.2f})")
        metrics.update({"test_accuracy": round(float(acc), 4), "test_macro_f1": round(f1m, 4),
                        "test_recall_per_class": {c: round(float(rec[i]), 4) for i, c in enumerate(classes)}})

    # ---- ONNX export for deployment
    try:
        model.eval().to("cpu")
        dummy = torch.randn(1, 3, args.img, args.img)
        torch.onnx.export(model, dummy, os.path.join(args.out, "model.onnx"), input_names=["image"],
                          output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17)
        print(f"exported {os.path.join(args.out, 'model.onnx')}")
    except Exception as e:  # noqa: BLE001
        print(f"ONNX export skipped: {e}")

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
