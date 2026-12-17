"""Tiny SYNTHETIC change-detection set, only to check that the code runs (smoke test).
Results on it mean nothing and are tagged smoke=True; aggregate.py refuses them."""
import os

import numpy as np
from PIL import Image


def make_fake(dst, n=(16, 8, 8), size=64, seed=0):
    rng = np.random.default_rng(seed)
    for split, count in zip(("train", "val", "test"), n):
        for sub in ("A", "B", "label"):
            os.makedirs(os.path.join(dst, split, sub), exist_ok=True)
        for i in range(count):
            a = rng.integers(60, 120, (size, size, 3), dtype=np.uint8)
            b = np.clip(a.astype(int) + rng.integers(-10, 10, a.shape), 0, 255).astype(np.uint8)
            y = np.zeros((size, size), np.uint8)
            for _ in range(rng.integers(1, 4)):  # new "buildings" on date 2
                h, w = rng.integers(6, 16, 2)
                r, c = rng.integers(0, size - h), rng.integers(0, size - w)
                b[r:r + h, c:c + w] = rng.integers(180, 255, 3)
                y[r:r + h, c:c + w] = 255
            name = f"fake_{i:03d}.png"
            Image.fromarray(a).save(os.path.join(dst, split, "A", name))
            Image.fromarray(b).save(os.path.join(dst, split, "B", name))
            Image.fromarray(y).save(os.path.join(dst, split, "label", name))
    return dst
