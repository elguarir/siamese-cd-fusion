"""Dataset reader for <root>/<split>/{A,B,label}/<name>.png (256 x 256 patches).

A = date 1, B = date 2, label = 0 (no change) / 255 (change).
Test-time misregistration: B is shifted by exactly `shift` pixels in x AND in y
(random signs, fixed by `shift_seed` so every method and every run sees the same offsets).
A and the label are not moved. Use a scoring margin >= shift so the reflected border is ignored.
"""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _read_mask(path):
    return (np.asarray(Image.open(path).convert("L")) > 127).astype(np.float32)


def shift_image(img, dx, dy):
    """Move img by (dx, dy) pixels; uncovered border is filled by reflection."""
    s = max(abs(dx), abs(dy))
    if s == 0:
        return img
    h, w = img.shape[:2]
    pad = np.pad(img, ((s, s), (s, s), (0, 0)), mode="reflect")
    return pad[s - dy:s - dy + h, s - dx:s - dx + w]


def to_tensor(img):
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class CDDataset(Dataset):
    def __init__(self, root, split, augment=False, shift=0, shift_seed=1234, limit=None, subset_seed=2026):
        self.dir = os.path.join(root, split)
        names = sorted(os.listdir(os.path.join(self.dir, "A")))
        if not names:
            raise FileNotFoundError(f"no images in {self.dir}/A")
        for sub in ("B", "label"):
            missing = [n for n in names[:20] if not os.path.exists(os.path.join(self.dir, sub, n))]
            if missing:
                raise FileNotFoundError(f"{sub} is missing files such as {missing[:3]}")
        # reduced study: a FIXED random subset (same subset_seed for every method and run seed)
        self.names = sorted(random.Random(subset_seed).sample(names, limit)) if limit and limit < len(names) else names
        self.augment = augment
        self.shift = int(shift)
        rng = random.Random(shift_seed)
        signs = [(rng.choice((-1, 1)), rng.choice((-1, 1))) for _ in names]  # over ALL names: stable
        self.offsets = {n: (sx * self.shift, sy * self.shift) for n, (sx, sy) in zip(names, signs)}

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = _read_rgb(os.path.join(self.dir, "A", n))
        b = _read_rgb(os.path.join(self.dir, "B", n))
        y = _read_mask(os.path.join(self.dir, "label", n))
        if self.shift:
            b = shift_image(b, *self.offsets[n])
        if self.augment:  # same flip / rotation for both dates and the label
            k = random.randint(0, 3)
            a, b, y = (np.rot90(t, k) for t in (a, b, y))
            if random.random() < 0.5:
                a, b, y = (t[:, ::-1] for t in (a, b, y))
            if random.random() < 0.5:
                a, b, y = (t[::-1] for t in (a, b, y))
        return to_tensor(a), to_tensor(b), torch.from_numpy(np.ascontiguousarray(y))[None]
