"""Additional analyses on the saved checkpoints (no training). They were added AFTER the main
study, so they explain its results; they are not part of the decision rule.

1. sanity     : re-test each checkpoint on LEVIR-CD and compare with the F1 stored at training time
2. shifts     : the sizes between 0 and 5 px that the main study did not test (1, 3, 4)
3. identical  : feed the SAME image as date 1 and date 2. Nothing changed, so every pixel predicted
                as "change" is a false alarm that cannot come from a real change or from misalignment
4. thresholds : histogram of the output probability, to get F1 at any threshold and the best one
5. speed      : milliseconds per 256 x 256 pair and peak memory
6. examples   : predictions on a few test patches drawn at random with a fixed seed
"""
import json
import os
import random
import time

import numpy as np
import torch
from PIL import Image

from .data import CDDataset
from .metrics import Confusion
from .model import SiameseCD

BINS = 1000


class IdenticalPairs(CDDataset):
    """Every item is (X, X, no change) with X = date 1 or date 2."""

    def __init__(self, root, split, date):
        super().__init__(root, split)
        self.date = date

    def __getitem__(self, i):
        a, b, y = super().__getitem__(i)
        x = a if self.date == 1 else b
        return x, x.clone(), torch.zeros_like(y)


def _loader(ds, workers, bs=16):
    return torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers, pin_memory=torch.cuda.is_available())


def _forward(model, a, b, device, amp):
    with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
        return model(a.to(device), b.to(device)).float()


@torch.no_grad()
def score(model, loader, device, amp, margin=0, hist=False):
    conf, pos, neg = Confusion(), torch.zeros(BINS, dtype=torch.long), torch.zeros(BINS, dtype=torch.long)
    patches_with_change = n = 0
    for a, b, y in loader:
        lg, gt = _forward(model, a, b, device, amp), y.to(device) > 0.5
        if margin:
            lg, gt = lg[..., margin:-margin, margin:-margin], gt[..., margin:-margin, margin:-margin]
        pred = lg > 0
        conf.update(pred, gt)
        patches_with_change += int(pred.flatten(1).any(1).sum())
        n += len(a)
        if hist:
            q = (torch.sigmoid(lg) * BINS).long().clamp_(0, BINS - 1)
            pos += torch.bincount(q[gt], minlength=BINS).cpu()
            neg += torch.bincount(q[~gt], minlength=BINS).cpu()
    out = conf.compute()
    out.update(patches=n, patches_with_predicted_change=patches_with_change)
    if hist:
        out["hist_change"], out["hist_no_change"] = pos.tolist(), neg.tolist()
    return out


@torch.no_grad()
def speed(model, device, amp, n=200):
    x = torch.randn(1, 3, 256, 256)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(n + 20):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        _forward(model, x, x, device, amp)
        if cuda:
            torch.cuda.synchronize()
        if i >= 20:
            times.append(1000 * (time.perf_counter() - t))
    return {"ms_median": float(np.median(times)), "n": n,
            "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None}


def pick_examples(root, n, min_change=0.05, seed=0):
    """n test patches drawn at random among those with at least min_change changed pixels."""
    d = os.path.join(root, "test", "label")
    ok = [f for f in sorted(os.listdir(d)) if (np.asarray(Image.open(os.path.join(d, f)).convert("L")) > 127).mean() >= min_change]
    return sorted(random.Random(seed).sample(ok, min(n, len(ok))))


@torch.no_grad()
def save_examples(model, root, names, out, device, amp, tag, shift=0):
    ds = CDDataset(root, "test", shift=shift)
    os.makedirs(out, exist_ok=True)
    for f in names:
        a, b, _ = ds[ds.names.index(f)]
        p = (_forward(model, a[None], b[None], device, amp)[0, 0] > 0).cpu().numpy()
        Image.fromarray((p * 255).astype(np.uint8)).save(os.path.join(out, f"{tag}__{f}"))


def analyze(ckpt, fusion, seed, levir_root, whu_root, out_dir, stored=None, workers=2, shifts=(1, 3, 4), margin=5,
            n_examples=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = SiameseCD(fusion, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    res = {"fusion": fusion, "seed": seed, "full": {}, "shift": {}, "identical": {}}
    for ds, root in (("levir", levir_root), ("whu", whu_root)):
        res["full"][ds] = score(model, _loader(CDDataset(root, "test"), workers), device, amp, hist=True)
        for s in shifts:
            res["shift"][f"{ds}_s{s}_m{margin}"] = score(model, _loader(CDDataset(root, "test", shift=s), workers),
                                                        device, amp, margin)
        for date in (1, 2):
            res["identical"][f"{ds}_date{date}"] = score(model, _loader(IdenticalPairs(root, "test", date), workers),
                                                        device, amp)
        if seed == 0:
            names = pick_examples(root, n_examples)
            save_examples(model, root, names, os.path.join(out_dir, "examples", ds), device, amp, fusion)
            res[f"examples_{ds}"] = names
    res["speed"] = speed(model, device, amp)
    if stored:
        res["sanity"] = {k: [stored["tests"][f"{k}_s0_full"]["f1"], res["full"][k]["f1"]] for k in ("levir", "whu")}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{fusion}_s{seed}.json"), "w") as f:
        json.dump(res, f)
    return res
