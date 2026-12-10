"""
check_keras_equivalence.py - Show that scripts/rashid_repro.py reproduces Keras, not an approximation of it.

Needs TensorFlow (any 2.x with tf.keras.preprocessing.image.ImageDataGenerator; tested with 2.20), timm and torch.
No dataset needed. Checks:
  1. image loading: rashid_repro.keras_load == keras.utils.load_img(target_size=224)
  2. augmentation: rashid_repro.keras_augment == ImageDataGenerator(...).apply_transform with the same random draws
     (rotation 25, shifts 0.1, shear 0.2, zoom 0.2, horizontal flip, brightness 0.5-1.0, channel shift 0.05, nearest)
  3. weights: timm inception_resnet_v2 (tf_in1k) pooled features == keras.applications.InceptionResNetV2(imagenet)
     on the same 0-1 input (downloads both weight files, about 220 MB each)

Usage:  python scripts/check_keras_equivalence.py [--skip-weights]
Result on 2026-12-10 (TF 2.20, torch 2.8, timm 1.0.30): load 0 difference; augmentation 0 difference over 50 draws;
pooled features max difference 3.2e-6 (largest feature 2.39), cosine 1.0.
"""

import argparse
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageEnhance  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rashid_repro as R  # noqa: E402


def smooth_image(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.clip(np.stack([128 + 100 * np.sin(xx / 17 + c) * np.cos(yy / 23 - c) for c in range(3)], -1), 0, 255)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--skip-weights", action="store_true")
    args = ap.parse_args()
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jpg")
        Image.fromarray(smooth_image(300, 400).astype(np.uint8)).save(p, quality=90)
        k = tf.keras.utils.img_to_array(tf.keras.utils.load_img(p, target_size=(224, 224)))
        print(f"1. load_img: max abs difference {np.abs(k - R.keras_load(p, 224)).max():g}")

    img = smooth_image(224, 224).astype(np.float32)
    gen = ImageDataGenerator(rotation_range=25, width_shift_range=0.1, height_shift_range=0.1, shear_range=0.2,
                             zoom_range=0.2, horizontal_flip=True, brightness_range=[0.5, 1.0],
                             channel_shift_range=0.05, fill_mode="nearest")
    a = SimpleNamespace(rotation=25, shift=0.1, shear=0.2, zoom=0.2, channel_shift=0.05, brightness=[0.5, 1.0])
    worst = 0.0
    for t in range(50):
        r2 = np.random.default_rng(t)      # the same draws keras_augment makes, in the same order
        th, tx, ty, sh = r2.uniform(-25, 25), r2.uniform(-.1, .1) * 224, r2.uniform(-.1, .1) * 224, r2.uniform(-.2, .2)
        zx, zy = r2.uniform(.8, 1.2, 2)
        fl, cs, br = r2.uniform() < .5, r2.uniform(-.05, .05), r2.uniform(.5, 1.0)
        ours = R.keras_augment(img.copy(), np.random.default_rng(t), a)
        keras = gen.apply_transform(img.copy(), dict(theta=th, tx=tx, ty=ty, shear=sh, zx=zx, zy=zy,
                                                     flip_horizontal=bool(fl), channel_shift_intensity=cs,
                                                     brightness=br))
        worst = max(worst, float(np.abs(keras - ours).max()))
    print(f"2. augmentation: max abs pixel difference over 50 random transforms {worst:g}")

    if not args.skip_weights:
        import timm
        import torch
        km = tf.keras.applications.InceptionResNetV2(weights="imagenet", include_top=False, pooling="avg",
                                                     input_shape=(224, 224, 3))
        tm = timm.create_model("inception_resnet_v2", pretrained=True, num_classes=0).eval()
        x = np.random.default_rng(0).uniform(0, 1, (2, 224, 224, 3)).astype(np.float32)
        fk = km.predict(x, verbose=0)
        with torch.no_grad():
            ft = tm(torch.from_numpy(x.transpose(0, 3, 1, 2).copy())).numpy()
        cos = [float(np.dot(fk[i], ft[i]) / np.linalg.norm(fk[i]) / np.linalg.norm(ft[i])) for i in range(2)]
        print(f"3. weights ({tm.pretrained_cfg.get('hf_hub_id')}): max abs feature difference "
              f"{np.abs(fk - ft).max():.2g} (largest feature {np.abs(fk).max():.2f}), cosine {min(cos):.6f}")


if __name__ == "__main__":
    main()
