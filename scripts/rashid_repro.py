"""
rashid_repro.py - The dataset authors' own recipe on the leaky and the leak-free splits (pre-submission item:
"did you reproduce the original setup?").

Rashid et al. (Multimed Tools Appl 2024, doi 10.1007/s11042-023-16776-x) report 99.51% with InceptionResNetV2 on
their augmented release. Their recipe, as stated in Sections 3.2-3.4 and 4, Tables 3 and 4:

  network        InceptionResNetV2, ImageNet weights (Keras), global average pooling + one dense softmax layer
  input          224 x 224, pixels rescaled by 1/255 (range 0-1, no mean/std normalisation)
  augmentation   Keras ImageDataGenerator: rotation 25 deg, width and height shift 0.1, shear 0.2, zoom 0.2,
                 horizontal flip, brightness 0.5-1.0, channel shift 0.05, fill mode "nearest"
  training       Adam, learning rate 1e-4, categorical cross-entropy, batch size 4, 50 epochs,
                 early stopping on val_loss, the checkpoint with the best val_accuracy is kept
  split          60/20/20, i.e. the release's own Training/Validation/Testing folders (3,087/1,028/1,028)

How this script matches it in PyTorch:
  - timm "inception_resnet_v2" weights are the Keras/TF ImageNet weights ported to PyTorch (same numbers).
  - The new layer is Dense(7) with Keras' default initialisation (Glorot uniform weights, zero bias); softmax +
    categorical cross-entropy = PyTorch cross-entropy on logits.
  - Batch norm momentum is set to Keras' 0.99 (PyTorch momentum 0.01); every layer is trained (Keras' default:
    the paper does not say any layer was frozen).
  - Images are loaded like Keras' load_img: EXIF ignored, RGB, resized to 224 with NEAREST interpolation.
  - The augmentation re-implements Keras' ImageDataGenerator.random_transform step by step (same order, same
    parameter draws, scipy affine with spline order 1 and mode "nearest", brightness through PIL ImageEnhance as in
    tf.keras 2.x), then rescale 1/255.
  - Adam with Keras' defaults (beta 0.9/0.999, epsilon 1e-7), no weight decay, data reshuffled every epoch.
  - Not stated in the paper: the early-stopping patience (Keras' default would be 0, i.e. stop at the first epoch
    without a lower val_loss). We use --patience 10 (generous) and save the val-accuracy-best checkpoint, as they did.
    The shear value follows the text (0.2; Keras reads shear_range in degrees). Table 3 says "20 deg"; --shear 20
    runs that reading instead.

Runs this recipe on the three splits of the architecture sweep (split CSVs from scripts/leak_experiment.py):
  rel_shipped   the authors' augmented release, its own folders (as published)
  rel_v1        the same files regrouped by photograph
  honest        our group split v1 of the 501 original photographs (original photos only, so the offline augmented
                copies are absent; the online Keras augmentation still applies)
Seeds 42, 43, 44. Accuracy intervals and the leaked/not-leaked breakdown use the same photo-level code as the sweep.

Writes models/paper_rashid/<split>_s<seed>/ (best.pt, metrics.json, history.csv, test_predictions.csv) and
results/paper/rashid_repro/ (rashid_table.md, rashid.json, runs/<name>/). Finished runs are skipped. Runs on an NVIDIA
GPU (CUDA), an Apple GPU (MPS) or the CPU. Seeds can be split across machines (e.g. --seeds 42 on one, --seeds 43,44 on
the other); after pulling both sets of results/paper/rashid_repro/runs, --summary-only builds one table from all.

Usage (repo root, on the training PC):
    python scripts/rashid_repro.py
    python scripts/rashid_repro.py --protocols rel_shipped --seeds 42        # one run
    python scripts/rashid_repro.py --smoke                                    # 2 epochs on 40 images, to test
    python scripts/rashid_repro.py --summary-only                             # table from all finished runs
"""

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time

import numpy as np
from PIL import Image, ImageEnhance

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src", "mouth"))

PROTO_TEXT = {"rel_v1c": "Released augmented MOD, regrouped by split v1c (copies corrected)",
              "honest_v1c": "Our group split v1c (501 photos, verified copies kept together)",
              "rel_shipped": "Released augmented MOD, its own folders (as published)",
              "rel_v1": "Released augmented MOD, regrouped by photo",
              "honest": "Our group split v1 (501 original photos)"}
PAPER_ACC = 0.9951


# ------------------------------------------------------------------ Keras ImageDataGenerator, re-implemented

def keras_load(path, size):
    """keras.utils.load_img(path, target_size=(size, size)): RGB, NEAREST resize, no EXIF rotation."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.NEAREST), dtype=np.float32)


def affine(x, theta, tx, ty, shear, zx, zy):
    """keras apply_affine_transform (channels last, row axis 0, col axis 1, order 1, fill mode nearest)."""
    from scipy import ndimage
    m = None
    if theta:
        t = np.deg2rad(theta)
        m = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    if tx or ty:
        s = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
        m = s if m is None else m @ s
    if shear:
        sh = np.deg2rad(shear)
        s = np.array([[1, -math.sin(sh), 0], [0, math.cos(sh), 0], [0, 0, 1]])
        m = s if m is None else m @ s
    if zx != 1 or zy != 1:
        s = np.array([[zx, 0, 0], [0, zy, 0], [0, 0, 1]])
        m = s if m is None else m @ s
    if m is None:
        return x
    h, w = x.shape[0], x.shape[1]
    ox, oy = h / 2 - 0.5, w / 2 - 0.5
    m = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]]) @ m @ np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1]])
    m[:, [0, 1]] = m[:, [1, 0]]                     # Keras >= 2.4 swaps x/y (M' = PMP) before scipy
    m[[0, 1]] = m[[1, 0]]
    return np.stack([ndimage.affine_transform(x[..., c], m[:2, :2], m[:2, 2], order=1, mode="nearest", cval=0.0)
                     for c in range(x.shape[2])], axis=-1)


def keras_augment(x, rng, a):
    """ImageDataGenerator(rotation_range, width/height_shift_range, shear_range, zoom_range, horizontal_flip,
    brightness_range, channel_shift_range, fill_mode='nearest').random_transform(x), in Keras' order."""
    h, w = x.shape[0], x.shape[1]
    theta = rng.uniform(-a.rotation, a.rotation)
    tx = rng.uniform(-a.shift, a.shift) * h          # height_shift_range -> rows
    ty = rng.uniform(-a.shift, a.shift) * w          # width_shift_range -> columns
    shear = rng.uniform(-a.shear, a.shear)
    zx, zy = rng.uniform(1 - a.zoom, 1 + a.zoom, 2)
    flip = rng.uniform() < 0.5
    cs = rng.uniform(-a.channel_shift, a.channel_shift)
    br = rng.uniform(a.brightness[0], a.brightness[1])
    x = affine(x, theta, tx, ty, shear, zx, zy)
    lo, hi = x.min(), x.max()                       # apply_channel_shift
    x = np.clip(x + cs, lo, hi)
    if flip:
        x = x[:, ::-1, :]
    # apply_brightness_shift(x, br, scale=False), as tf.keras' ImageDataGenerator.apply_transform calls it:
    # values already lie in 0-255, so array_to_img only casts to uint8 (no min-max stretch)
    im = ImageEnhance.Brightness(Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))).enhance(br)
    return np.asarray(im, dtype=np.float32)


# ------------------------------------------------------------------ training

class KerasImages:
    """Map-style dataset (module level so DataLoader workers can be spawned on Windows)."""

    def __init__(self, root, rows, c2i, aug, train, cache_path=None):
        self.root, self.rows, self.c2i, self.aug, self.train = root, rows, c2i, aug, train
        self.cache_path, self.cache = cache_path, None   # .npy of the loaded images (opened per worker, shared)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        r = self.rows[i]
        if self.cache_path and self.cache is None:
            self.cache = np.load(self.cache_path, mmap_mode="r")   # memory-mapped: one copy in RAM for all workers
        x = (np.asarray(self.cache[i], dtype=np.float32) if self.cache is not None
             else keras_load(os.path.join(self.root, r["path"]), self.aug.img))
        if self.train:
            x = keras_augment(x, np.random.default_rng(np.random.randint(2**31)), self.aug)  # seeded per worker
        x = np.ascontiguousarray(x.transpose(2, 0, 1)) / 255.0    # rescale=1./255
        return torch.from_numpy(x.astype(np.float32)), self.c2i[r["class"]]


def preload(root, rows, size, threads=8):
    """keras_load every image once (the NEAREST resize is deterministic, so caching changes nothing)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        arrs = list(ex.map(lambda r: keras_load(os.path.join(root, r["path"]), size).astype(np.uint8), rows))
    return np.stack(arrs)


def worker_init(wid):
    import torch
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def build(n_cls, pretrained=True):
    import timm
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = timm.create_model("inception_resnet_v2", pretrained=pretrained, num_classes=0)  # + GAP
            self.fc = nn.Linear(self.body.num_features, n_cls)
            nn.init.xavier_uniform_(self.fc.weight)      # Keras Dense default: glorot_uniform, zeros
            nn.init.zeros_(self.fc.bias)
            for mod in self.body.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.momentum = 0.01                  # Keras BatchNormalization momentum 0.99

        def forward(self, x):
            return self.fc(self.body(x))
    return Net()


def run_one(args, root, split_csv, out, seed, device):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from train_classifier import read_split

    by = read_split(split_csv, root)
    if args.smoke:
        by = {k: v[:40] for k, v in by.items()}
    classes = sorted({r["class"] for k in ("train", "val", "test") for r in by[k]})
    c2i = {c: i for i, c in enumerate(classes)}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    cache, cache_files = {}, {}
    os.makedirs(out, exist_ok=True)
    if not args.no_cache:
        t_load = time.time()
        for k in ("train", "val", "test"):
            cache_files[k] = os.path.join(out, f"cache_{k}.npy")
            np.save(cache_files[k], preload(root, by[k], args.img))
            cache[k] = np.load(cache_files[k], mmap_mode="r")
        print(f"  loaded {sum(len(by[k]) for k in cache)} images once "
              f"({sum(v.nbytes for v in cache.values()) / 2**30:.1f} GB on disk, memory-mapped; "
              f"{time.time() - t_load:.0f} s)", flush=True)
    g = torch.Generator().manual_seed(seed)
    aug = argparse.Namespace(**{k: getattr(args, k) for k in ("img", "rotation", "shift", "shear", "zoom",
                                                               "brightness", "channel_shift")})
    tr = DataLoader(KerasImages(root, by["train"], c2i, aug, True, cache_files.get("train")), batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=device.type == "cuda",
                    worker_init_fn=worker_init, generator=g, drop_last=False, persistent_workers=args.workers > 0)
    def mk(k):
        if k in cache:                                   # no augmentation: batches straight from memory
            xs = torch.from_numpy(np.ascontiguousarray(cache[k])).permute(0, 3, 1, 2)
            ys = torch.tensor([c2i[r["class"]] for r in by[k]])
            return [(xs[i:i + 32].float() / 255.0, ys[i:i + 32]) for i in range(0, len(ys), 32)]
        return DataLoader(KerasImages(root, by[k], c2i, aug, False), batch_size=32, shuffle=False,
                          num_workers=args.workers)
    va, te = mk("val"), mk("test")

    if args.gpu_mem_fraction > 0 and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    net = build(len(classes), pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7, weight_decay=0.0)

    def evaluate(dl):
        net.eval()
        ps, ys, loss = [], [], 0.0
        with torch.no_grad():
            for x, y in dl:
                lo = net(x.to(device))
                loss += F.cross_entropy(lo, y.to(device), reduction="sum").item()
                ps.append(lo.softmax(1).cpu().numpy())
                ys.append(y.numpy())
        p, y = np.concatenate(ps), np.concatenate(ys)
        return loss / len(y), float((p.argmax(1) == y).mean()), p, y

    os.makedirs(out, exist_ok=True)
    t0, hist = time.time(), []
    best_acc, best_loss, wait, best_epoch = -1.0, float("inf"), 0, 0
    for ep in range(1, args.epochs + 1):
        net.train()
        tl, tc, tn, t_wait, t_step = 0.0, 0, 0, 0.0, 0.0
        ta = time.time()
        for x, y in tr:
            tb = time.time()
            t_wait += tb - ta
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lo = net(x)
            loss = F.cross_entropy(lo, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (lo.argmax(1) == y).sum().item()
            tn += len(y)
            ta = time.time()
            t_step += ta - tb
        vl, vacc, _, _ = evaluate(va)
        hist.append({"epoch": ep, "loss": round(tl / tn, 4), "accuracy": round(tc / tn, 4),
                     "val_loss": round(vl, 4), "val_accuracy": round(vacc, 4)})
        if vacc > best_acc:                          # ModelCheckpoint(monitor="val_accuracy", save_best_only=True)
            best_acc, best_epoch = vacc, ep
            torch.save(net.state_dict(), os.path.join(out, "best.pt"))
        if vl < best_loss:                           # EarlyStopping(monitor="val_loss", patience=args.patience)
            best_loss, wait = vl, 0
        else:
            wait += 1
        print(f"  epoch {ep:>2}/{args.epochs}  loss {tl / tn:.4f} acc {tc / tn:.4f}  val_loss {vl:.4f} "
              f"val_acc {vacc:.4f}{'  *' if best_epoch == ep else ''}  ({(time.time() - t0) / 60:.1f} min; waiting for "
              f"data {t_wait / 60:.1f}, GPU steps {t_step / 60:.1f})", flush=True)
        if wait > args.patience:
            print(f"  early stop: val_loss has not improved for {args.patience + 1} epochs")
            break
    with open(os.path.join(out, "history.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    net.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    _, tacc, p, y = evaluate(te)
    with open(os.path.join(out, "test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred"] + [f"p_{c}" for c in classes])
        for r, t, pp in zip(by["test"], y, p):
            w.writerow([portable(r["path"]), classes[t], classes[int(pp.argmax())]] + [round(float(v), 5) for v in pp])
    n = len(classes)
    cm = np.bincount(y * n + p.argmax(1), minlength=n * n).reshape(n, n)
    tp = np.diag(cm).astype(float)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = float((2 * prec * rec / np.maximum(prec + rec, 1e-9)).mean())
    metrics = {"recipe": "Rashid et al. 2024 (InceptionResNetV2, Keras settings)", "split_csv": split_csv,
               "seed": seed, "classes": classes, "n_train": len(by["train"]), "n_val": len(by["val"]),
               "n_test": len(by["test"]), "epochs_run": len(hist), "best_epoch": best_epoch,
               "best_val_accuracy": round(best_acc, 4), "test_accuracy": round(tacc, 4), "test_macro_f1": round(f1, 4),
               "settings": {k: getattr(args, k) for k in ("img", "bs", "lr", "epochs", "patience", "rotation", "shift",
                                                          "shear", "zoom", "brightness", "channel_shift")},
               "train_minutes": round((time.time() - t0) / 60, 1)}
    if device.type == "cuda":
        metrics["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  test accuracy {tacc:.4f}, macro F1 {f1:.4f} (best val epoch {best_epoch})")
    del tr, va, te, cache
    for fp in cache_files.values():
        try:
            os.remove(fp)
        except OSError:
            pass



def portable(p):
    """Path relative to data/mouth/mod (e.g. ../mod_released/...), the same on every machine: no drive letters or
    home folders in the shared prediction files."""
    q = p.replace("\\", "/")
    i = q.find("data/mouth/")
    if i < 0:
        return q
    tail = q[i + len("data/mouth/"):]
    return tail[len("mod/"):] if tail.startswith("mod/") else "../" + tail


def portable_predictions(path):
    """Rewrite the path column of a test_predictions.csv / test_groups.csv in place with portable()."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for r in rows[1:]:
        r[0] = portable(r[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

def done(out):
    return all(os.path.exists(os.path.join(out, f)) for f in ("metrics.json", "test_predictions.csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--data", default=os.path.join("data", "mouth", "mod"))
    ap.add_argument("--work", default=os.path.join("data", "mouth", "leak_experiment"))
    ap.add_argument("--models", default=os.path.join("models", "paper_rashid"))
    ap.add_argument("--results", default=os.path.join("results", "paper", "rashid_repro"))
    ap.add_argument("--protocols", default="rel_shipped,rel_v1,honest")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10, help="Not stated in the paper (Keras default 0)")
    ap.add_argument("--rotation", type=float, default=25.0)
    ap.add_argument("--shift", type=float, default=0.1)
    ap.add_argument("--shear", type=float, default=0.2, help="Keras shear_range, degrees (text 0.2; Table 3 '20')")
    ap.add_argument("--zoom", type=float, default=0.2)
    ap.add_argument("--brightness", type=float, nargs=2, default=[0.5, 1.0])
    ap.add_argument("--channel-shift", dest="channel_shift", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TRAIN_WORKERS") or min(8, max(2, (os.cpu_count() or 4) - 2))))
    ap.add_argument("--no-cache", action="store_true", help="Read images from disk every epoch (slower, less RAM)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=float(os.environ.get("GPU_MEM_FRACTION") or 0))
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 40 images per split, separate folders")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.models, args.results = 2, args.models + "_smoke", args.results + "_smoke"

    import torch
    import leak_experiment as le
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                          else "cpu")
    root = os.path.abspath(args.data)
    protocols = [p for p in args.protocols.split(",") if p]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    csvs = {p: os.path.join(args.work, f"{p}.csv") for p in protocols}
    missing = [p for p in protocols if not os.path.exists(csvs[p])]
    if missing:
        sys.exit(f"[rashid] no split CSV for {missing} in {args.work}: run scripts/leak_experiment.py first")
    plan = [(p, s, f"{p}_s{s}", os.path.join(args.models, f"{p}_s{s}")) for s in seeds for p in protocols]  # seed 42 first
    print(f"[rashid] {len(plan)} runs on {device}"
          + ("" if device.type != "cpu" else "  (NO GPU: check that torch is a CUDA build)"), flush=True)

    if not args.summary_only:
        for k, (p, s, name, out) in enumerate(plan, 1):
            if done(out):
                print(f"[rashid {k}/{len(plan)}] {name}: already done")
                continue
            print(f"\n[rashid {k}/{len(plan)}] {name}: {PROTO_TEXT[p]}, seed {s}", flush=True)
            run_one(args, root, csvs[p], out, s, device)

    _, group, _ = le.copy_groups(root)
    runs = []
    for p, s, name, out in plan:
        dst = os.path.join(args.results, "runs", name)
        if not done(out):
            if not done(dst):            # run made on the other machine and pulled from git: use its results copy
                continue
            out = dst
        portable_predictions(os.path.join(out, "test_predictions.csv"))
        with open(os.path.join(out, "metrics.json")) as f:
            m = json.load(f)
        r = {"protocol": p, "seed": s, "name": name, **{k: m[k] for k in ("n_train", "n_test", "test_accuracy",
                                                                           "test_macro_f1", "best_epoch",
                                                                           "epochs_run", "train_minutes")}}
        r.update(le.leak_breakdown(root, csvs[p], out, group) or {})
        r.update(le.photo_group_ci(root, csvs[p], out, group))
        runs.append(r)
        os.makedirs(dst, exist_ok=True)
        for fn in ("metrics.json", "history.csv", "test_predictions.csv", "test_groups.csv"):
            if os.path.exists(os.path.join(out, fn)) and os.path.abspath(out) != os.path.abspath(dst):
                with open(os.path.join(out, fn), "rb") as fi, open(os.path.join(dst, fn), "wb") as fo:
                    fo.write(fi.read())
        portable_predictions(os.path.join(dst, "test_groups.csv"))

    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    L = ["# The dataset authors' recipe on leaky and leak-free splits", "",
         f"Rashid et al. (2024) report {100 * PAPER_ACC:.2f}% with InceptionResNetV2 on their release's own folders. "
         "Same recipe here (InceptionResNetV2, 224 px, 1/255 input, Keras augmentation, Adam 1e-4, batch 4, up to "
         f"50 epochs, early stop on val_loss with patience {args.patience}, best-val-accuracy checkpoint). Intervals "
         "resample test photographs.", "",
         "| Split | Seed | Train / test images | Test accuracy (95% CI) | Macro F1 | Acc. on test images with a copy in "
         "training | Acc. on the rest | Best epoch / run |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        ci = r.get("test_accuracy_ci95") or [None, None]
        cis = f" ({100 * ci[0]:.0f}-{100 * ci[1]:.0f})" if ci[0] is not None else ""
        L.append(f"| {PROTO_TEXT[r['protocol']]} | {r['seed']} | {r['n_train']} / {r['n_test']} | "
                 f"{pct(r['test_accuracy'])}{cis} | {r['test_macro_f1']:.3f} | "
                 f"{pct(r.get('acc_with_copy'))} (n={r.get('test_with_copy_in_train', 0)}) | "
                 f"{pct(r.get('acc_without_copy'))} (n={r.get('test_without_copy', 0)}) | "
                 f"{r['best_epoch']} / {r['epochs_run']} |")
    mean = {p: statistics.mean([r["test_accuracy"] for r in runs if r["protocol"] == p])
            for p in protocols if any(r["protocol"] == p for r in runs)}
    L += ["", "Mean over seeds: " + "; ".join(f"{PROTO_TEXT[p]} {pct(v)}" for p, v in mean.items())]
    for rg in ("rel_v1", "rel_v1c"):
        if "rel_shipped" not in mean or rg not in mean:
            continue
        L.append(f"Gap, release's folders minus regrouped ({rg}): {100 * (mean['rel_shipped'] - mean[rg]):+.1f} points "
                 f"(paper's figure {100 * PAPER_ACC:.2f}%).")
        acc = {(r["protocol"], r["seed"]): r["test_accuracy"] for r in runs}
        per = [f"seed {s} {100 * (acc[('rel_shipped', s)] - acc[(rg, s)]):+.1f}" for s in seeds
               if ("rel_shipped", s) in acc and (rg, s) in acc]
        if per:
            L.append(f"Gap per seed ({rg}, points): " + ", ".join(per) + ".")
    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, "rashid_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.results, "rashid.json"), "w") as f:
        json.dump({"settings": vars(args), "runs": runs, "mean_accuracy": mean}, f, indent=2)
    print("\n".join(L))
    print(f"\nSaved to {args.results}")


if __name__ == "__main__":
    main()
