"""
common.py - Shared pieces for the mouth models: model builder, image transforms
and the "endoscope look" augmentation.

The live device is a mini USB endoscope (5.5 / 7 mm, LED ring, fixed focus,
low resolution). Public mouth photos look very different, so during training
EndoscopeSim makes them look more like endoscope frames: low resolution, JPEG
artefacts, dark corners (vignette), LED glare spots, colour cast, blur and
lens (barrel) distortion.
"""

import io
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Small, fast backbones that run in real time on a laptop / Jetson-class device.
ARCHS = ("mobilenet_v3_large", "efficientnet_b0", "resnet50")


def build_model(arch, num_classes, pretrained=True):
    if arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch {arch!r}, choose from {ARCHS}")
    return m


# --------------------------------------------------------------- endoscope look
class EndoscopeSim:
    """PIL -> PIL. Each effect is applied with probability p_each."""

    def __init__(self, p=0.8, p_each=0.5):
        self.p, self.q = p, p_each

    def __call__(self, img):
        if random.random() > self.p:
            return img
        img = img.convert("RGB")
        q = self.q
        if random.random() < q:   # low sensor resolution (VGA-ish), then back up
            w, h = img.size
            s = random.uniform(0.25, 0.6)
            img = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        if random.random() < q:   # defocus (fixed-focus lens) blur
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))
        a = np.asarray(img, dtype=np.float32) / 255.0
        h, w = a.shape[:2]
        if random.random() < q:   # colour cast of cheap white LEDs / auto white balance
            a = a * np.array([random.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)
        if random.random() < q:   # LED-ring vignette: bright centre, dark corners
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = w * random.uniform(0.4, 0.6), h * random.uniform(0.4, 0.6)
            r = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
            strength = random.uniform(0.4, 1.2)
            a = a * np.clip(1 - strength * r ** 2, 0.15, 1)[..., None]
        if random.random() < q:   # specular glare from LEDs on wet mucosa
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for _ in range(random.randint(1, 6)):
                cx, cy = random.uniform(0, w), random.uniform(0, h)
                rad = random.uniform(0.005, 0.03) * max(w, h)
                blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2)))
                a = a + blob[..., None] * random.uniform(0.6, 1.2)
        img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        if random.random() < q:   # MJPEG compression of USB cameras
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(25, 70))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


class BarrelDistort:
    """Tensor -> tensor. Wide-angle lens distortion, applied with probability p."""

    def __init__(self, p=0.3, k=(0.05, 0.25)):
        self.p, self.k = p, k

    def __call__(self, t):
        if random.random() > self.p:
            return t
        k = random.uniform(*self.k)
        _, h, w = t.shape
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        r2 = xs ** 2 + ys ** 2
        f = (1 + k * r2) / (1 + k)       # keeps the corners inside the image
        grid = torch.stack((xs * f, ys * f), dim=-1)[None]
        return F.grid_sample(t[None], grid, mode="bilinear", padding_mode="reflection", align_corners=True)[0]


def train_transform(size, endoscope_aug=True):
    t = [transforms.RandomResizedCrop(size, scale=(0.25, 1.0), ratio=(0.75, 1.33)),
         transforms.RandomHorizontalFlip(),
         transforms.RandomVerticalFlip(),
         transforms.RandomRotation(20),
         transforms.ColorJitter(0.3, 0.3, 0.2, 0.03)]
    if endoscope_aug:
        t.append(EndoscopeSim())
    t.append(transforms.ToTensor())
    if endoscope_aug:
        t.append(BarrelDistort())
    t.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(t)


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, ck
