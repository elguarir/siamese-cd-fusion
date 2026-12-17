"""Turn the downloaded datasets into <dst>/<split>/{A,B,label}/*.png 256x256 patches.

LEVIR-CD : official folders train|val|test/{A,B,label} with 1024x1024 PNGs.
           Each image -> 16 non-overlapping 256x256 tiles, official split kept
           (gives 7120 / 1024 / 2048 patches, the numbers reported in P04 and P05).
WHU-CD   : either three big images (before, after, change label) or a folder of
           already-cut patches with A, B, label sub-folders. We cut 256x256 tiles,
           optionally rescale first (see --scale), and make a FIXED 8:1:1 split that
           is saved to <dst>/split.json so every teammate uses the same test tiles.
"""
import json
import os
import random

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # WHU-CD comes as one very large image
TILE = 256


def _save(arr, path, mask=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if mask:
        arr = np.where(arr > 0, 255, 0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def _load(path, mask=False, scale=1.0):
    im = Image.open(path)
    im = im.convert("L") if mask else im.convert("RGB")
    if scale != 1.0:
        size = (round(im.width * scale), round(im.height * scale))
        im = im.resize(size, Image.NEAREST if mask else Image.BILINEAR)
    return np.asarray(im)


def _tiles(h, w):
    return [(r, c) for r in range(0, h - TILE + 1, TILE) for c in range(0, w - TILE + 1, TILE)]


def prepare_levir(src, dst):
    counts = {}
    for split in ("train", "val", "test"):
        names = sorted(os.listdir(os.path.join(src, split, "A")))
        n = 0
        for name in names:
            stem = os.path.splitext(name)[0]
            a = _load(os.path.join(src, split, "A", name))
            b = _load(os.path.join(src, split, "B", name))
            y = _load(os.path.join(src, split, "label", name), mask=True)
            for r, c in _tiles(*a.shape[:2]):
                out = f"{stem}_{r // TILE}_{c // TILE}.png"
                _save(a[r:r + TILE, c:c + TILE], os.path.join(dst, split, "A", out))
                _save(b[r:r + TILE, c:c + TILE], os.path.join(dst, split, "B", out))
                _save(y[r:r + TILE, c:c + TILE], os.path.join(dst, split, "label", out), mask=True)
                n += 1
        counts[split] = n
    print("LEVIR-CD patches:", counts)
    return counts


def prepare_whu(dst, before=None, after=None, label=None, patches_dir=None, scale=1.0, split_seed=0, all_to=None):
    """Give EITHER before/after/label (big images) OR patches_dir (with A, B, label).
    all_to="test": put every tile in that split (used for the OFFICIAL WHU-CD test area,
    i.e. 2012/2016 whole_image/test + change_label/test, instead of a random 8:1:1 split)."""
    tmp = []  # list of (name, a, b, y) arrays
    if patches_dir:
        files = []
        for root, _, fs in os.walk(os.path.join(patches_dir, "A")):
            files += [os.path.relpath(os.path.join(root, f), os.path.join(patches_dir, "A")) for f in fs]
        for rel in sorted(files):
            a = _load(os.path.join(patches_dir, "A", rel), scale=scale)
            b = _load(os.path.join(patches_dir, "B", rel), scale=scale)
            y = _load(os.path.join(patches_dir, "label", rel), mask=True, scale=scale)
            stem = os.path.splitext(rel.replace(os.sep, "_"))[0]
            for r, c in _tiles(*a.shape[:2]):
                tmp.append((f"{stem}_{r // TILE}_{c // TILE}.png", r, c, a, b, y))
    else:
        a, b, y = _load(before, scale=scale), _load(after, scale=scale), _load(label, mask=True, scale=scale)
        assert a.shape[:2] == b.shape[:2] == y.shape[:2], "before/after/label sizes differ"
        tmp = [(f"whu_{r // TILE}_{c // TILE}.png", r, c, a, b, y) for r, c in _tiles(*a.shape[:2])]
    if not tmp:
        raise ValueError("no 256x256 tile could be cut. With --patches-dir, a --scale below 1 makes each "
                         "patch smaller than 256 px: use the three big images (--before/--after/--label) to rescale.")
    names = [t[0] for t in tmp]
    rng = random.Random(split_seed)
    order = names[:]
    rng.shuffle(order)
    n_tr, n_va = int(0.8 * len(order)), int(0.1 * len(order))
    split_of = {n: "train" for n in order[:n_tr]}
    split_of.update({n: "val" for n in order[n_tr:n_tr + n_va]})
    split_of.update({n: "test" for n in order[n_tr + n_va:]})
    if all_to:
        split_of = {n: all_to for n in names}
    for name, r, c, a, b, y in tmp:
        s = split_of[name]
        _save(a[r:r + TILE, c:c + TILE], os.path.join(dst, s, "A", name))
        _save(b[r:r + TILE, c:c + TILE], os.path.join(dst, s, "B", name))
        _save(y[r:r + TILE, c:c + TILE], os.path.join(dst, s, "label", name), mask=True)
    split = {s: sorted(n for n in names if split_of[n] == s) for s in ("train", "val", "test")}
    with open(os.path.join(dst, "split.json"), "w") as f:
        json.dump({"scale": scale, "split_seed": split_seed, "all_to": all_to,
                   "sources": [before, after, label, patches_dir], **split}, f)
    counts = {s: len(v) for s, v in split.items()}
    print("WHU-CD patches:", counts, "scale:", scale)
    return counts
