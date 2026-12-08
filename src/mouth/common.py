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
from PIL import Image, ImageFile, ImageFilter
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True   # a few dataset JPEGs miss their last bytes (Zenodo 10664056); read what is there

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# mobilenet_v3_large / efficientnet_b0 run in real time on a CPU laptop.
# efficientnet_b2 / convnext_tiny are stronger but slower: use them with a GPU.
# dinov2_small / dinov2_base: DINOv2 vision transformers (Meta, Apache-2.0) pretrained on 142M images
# without labels. Known to transfer well to small medical datasets. Need `pip install transformers`
# and a GPU for training; weights are downloaded once from Hugging Face.
# vit_b_16 (torchvision, ImageNet-1k) and inception_resnet_v2 (timm, ImageNet-1k; the network of the original MOD
# paper, native input 299 px) are for the paper's architecture sweep (scripts/arch_sweep.py), not the live demo.
ARCHS = ("mobilenet_v3_large", "efficientnet_b0", "efficientnet_b2", "convnext_tiny", "resnet50",
         "dinov2_small", "dinov2_base", "vit_b_16", "inception_resnet_v2")
DINOV2 = {"dinov2_small": "facebook/dinov2-small", "dinov2_base": "facebook/dinov2-base"}


class DinoV2Classifier(nn.Module):
    """DINOv2 backbone + one linear layer on [CLS token, mean of patch tokens] (as in the DINOv2 paper)."""

    def __init__(self, name, num_classes, pretrained=True):
        super().__init__()
        try:
            from transformers import Dinov2Config, Dinov2Model
        except ImportError as e:
            raise SystemExit("DINOv2 needs:  pip install transformers") from e
        self.backbone = (Dinov2Model.from_pretrained(name) if pretrained
                         else Dinov2Model(Dinov2Config.from_pretrained(name)))
        self.fc = nn.Linear(2 * self.backbone.config.hidden_size, num_classes)

    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        return self.fc(torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1))


class TimmInception(nn.Module):
    """timm inception_resnet_v2. Our transforms normalise with ImageNet mean/std; Inception weights expect
    (x - 0.5) / 0.5, so the input is converted first. The new last layer is self.fc (for head_of)."""

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise SystemExit("inception_resnet_v2 needs:  pip install timm") from e
        self.body = timm.create_model("inception_resnet_v2", pretrained=pretrained, num_classes=0)
        self.fc = nn.Linear(self.body.num_features, num_classes)
        mean, std = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("scale", std / 0.5)
        self.register_buffer("shift", (mean - 0.5) / 0.5)

    def forward(self, x):
        return self.fc(self.body(x * self.scale + self.shift))


def build_model(arch, num_classes, pretrained=True):
    if arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b2":
        m = models.efficientnet_b2(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif arch in DINOV2:
        m = DinoV2Classifier(DINOV2[arch], num_classes, pretrained)
    elif arch == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "vit_b_16":
        m = models.vit_b_16(weights="IMAGENET1K_V1" if pretrained else None)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    elif arch == "inception_resnet_v2":
        m = TimmInception(num_classes, pretrained)
    else:
        raise ValueError(f"Unknown arch {arch!r}, choose from {ARCHS}")
    return m


def enable_grad_checkpoint(model):
    """Recompute activations in the backward pass instead of storing them: same results, much less GPU memory,
    ~30% slower. DINOv2 (Hugging Face) and torchvision ViT. Returns False for other networks. For ViT the blocks'
    forward is wrapped in place, so saved weights keep their usual names."""
    bb = getattr(model, "backbone", None)
    if hasattr(bb, "gradient_checkpointing_enable"):
        bb.gradient_checkpointing_enable()
        return True
    enc = getattr(model, "encoder", None)
    if enc is not None and hasattr(enc, "layers"):          # torchvision VisionTransformer
        from torch.utils.checkpoint import checkpoint
        for blk in enc.layers:
            def fwd(x, f=blk.forward, b=blk):
                return checkpoint(f, x, use_reentrant=False) if b.training and torch.is_grad_enabled() else f(x)
            blk.forward = fwd
        return True
    return False


def head_of(model):
    """The final (new) layers, trained alone during the first stage of two-stage training."""
    if hasattr(model, "fc"):
        return model.fc
    if hasattr(model, "heads"):        # torchvision ViT
        return model.heads.head
    return model.classifier


class Ensemble(nn.Module):
    """Averages the softmax of several models. Returns log-probabilities, so
    softmax(output) gives the averaged probabilities (same use as one model)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        p = torch.stack([torch.softmax(m(x), 1) for m in self.members]).mean(0)
        return torch.log(p.clamp_min(1e-8))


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


def load_checkpoint(path, device="cpu", max_members=0):
    """Loads one model or an ensemble (best.pt with "members"). max_members > 0
    keeps only the first N ensemble members (faster live video)."""
    ck = torch.load(path, map_location=device)
    states = ck["members"] if "members" in ck else [ck["model"]]
    if max_members > 0:
        states = states[:max_members]
    nets = []
    for sd in states:
        m = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
        m.load_state_dict(sd)
        nets.append(m)
    model = nets[0] if len(nets) == 1 else Ensemble(nets)
    model.to(device).eval()
    ck["n_members"] = len(nets)
    return model, ck
