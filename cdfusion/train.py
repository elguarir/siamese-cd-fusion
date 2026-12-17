"""Train ONE (fusion, seed) run on LEVIR-CD, pick the checkpoint on LEVIR-CD val,
then test it once on LEVIR-CD test and WHU-CD test, with and without shifted date-2 images.
Writes <out_dir>/result.json. Resumes from <out_dir>/ckpt_last.pt if it exists."""
import json
import math
import os
import platform
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader

from .data import CDDataset
from .metrics import Confusion
from .model import SiameseCD, count_params

DEFAULTS = dict(
    fusion="concat", seed=0,
    levir_root="data/LEVIR-CD-256", whu_root="data/WHU-CD-256", out_dir="runs/concat_s0",
    epochs=50, batch_size=8, lr=2e-4, weight_decay=1e-2, warmup_epochs=1,
    window=7, heads=4, pretrained=True,
    shifts=[0, 2, 5], margin=5, shift_seed=1234,
    num_workers=4, threads=None, limit_train=None, limit_eval=None, subset_seed=2026,
    tag="main", smoke=False,
)
# everything that must be IDENTICAL between runs we compare (aggregate.py checks it)
PROTOCOL_KEYS = ["epochs", "batch_size", "lr", "weight_decay", "warmup_epochs", "window", "heads", "pretrained",
                 "shifts", "margin", "shift_seed", "limit_train", "limit_eval", "subset_seed", "smoke"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _worker_init(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def bce_dice(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, margin=0):
    model.eval()
    conf = Confusion()
    for a, b, y in loader:
        a, b, y = a.to(device, non_blocking=True), b.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(a, b)
        pred, gt = logits.float() > 0, y > 0.5
        if margin:
            pred, gt = pred[..., margin:-margin, margin:-margin], gt[..., margin:-margin, margin:-margin]
        conf.update(pred, gt)
    return conf.compute()


def run(cfg, on_epoch_end=None):
    cfg = {**DEFAULTS, **cfg}
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":  # native bf16 only from Ampere (compute capability 8); a T4 (7.5) uses fp16
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    seed_everything(cfg["seed"])
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])

    model = SiameseCD(cfg["fusion"], cfg["pretrained"], cfg["window"], cfg["heads"]).to(device)
    nw = cfg["num_workers"]
    loader = lambda ds, shuffle=False, gen=None: DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=shuffle, drop_last=shuffle, num_workers=nw,
        worker_init_fn=_worker_init, generator=gen, pin_memory=device.type == "cuda")
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"])
    train_ds = CDDataset(cfg["levir_root"], "train", augment=True, limit=cfg["limit_train"],
                         subset_seed=cfg["subset_seed"])
    train_dl = loader(train_ds, True, gen)
    val_dl = loader(CDDataset(cfg["levir_root"], "val", limit=cfg["limit_eval"], subset_seed=cfg["subset_seed"]))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = cfg["epochs"] * len(train_dl)
    warm = max(1, cfg["warmup_epochs"] * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    st = {"epoch": 0, "best_f1": -1.0, "best_epoch": -1, "history": [], "resumed_from": None}
    last, best = os.path.join(out, "ckpt_last.pt"), os.path.join(out, "ckpt_best.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen"]); st = ck["state"]; st["resumed_from"] = st["epoch"]
        print(f"resuming at epoch {st['epoch']}")

    t_start = time.time()
    for epoch in range(st["epoch"], cfg["epochs"]):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for a, b, y in train_dl:
            a, b, y = a.to(device, non_blocking=True), b.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(a, b)
            loss = bce_dice(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item()
        val = evaluate(model, val_dl, device, amp_dtype)
        row = {"epoch": epoch + 1, "loss": loss_sum / len(train_dl), "val_f1": val["f1"],
               "epoch_seconds": round(time.time() - t0, 1)}
        st["history"].append(row)
        if val["f1"] > st["best_f1"]:
            st["best_f1"], st["best_epoch"] = val["f1"], epoch + 1
            torch.save(model.state_dict(), best)
        st["epoch"] = epoch + 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "gen": gen.get_state(), "state": st}, last)
        print(f"[{cfg['fusion']} s{cfg['seed']}] epoch {epoch + 1}/{cfg['epochs']} loss {row['loss']:.4f} "
              f"val_f1 {val['f1']:.4f} ({row['epoch_seconds']} s)", flush=True)
        if on_epoch_end:
            on_epoch_end()

    # ---- test ONCE with the checkpoint chosen on LEVIR-CD val
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    tests = {}
    for name, root in (("levir", cfg["levir_root"]), ("whu", cfg["whu_root"])):
        if not root or not os.path.isdir(os.path.join(root, "test")):
            print(f"skip {name}: no test set at {root}")
            continue
        tests[f"{name}_s0_full"] = evaluate(model, loader(CDDataset(root, "test", limit=cfg["limit_eval"])),
                                            device, amp_dtype)
        for s in cfg["shifts"]:
            ds = CDDataset(root, "test", shift=s, shift_seed=cfg["shift_seed"], limit=cfg["limit_eval"])
            tests[f"{name}_s{s}_m{cfg['margin']}"] = evaluate(model, loader(ds), device, amp_dtype, cfg["margin"])

    result = {
        "config": cfg, "params": count_params(model), "tests": tests, "n_train": len(train_ds),
        "best_epoch": st["best_epoch"], "val_f1_best": st["best_f1"], "history": st["history"],
        "resumed_from_epoch": st["resumed_from"], "train_seconds_this_session": round(time.time() - t_start, 1),
        # str(): torch.__version__ is a TorchVersion object, which can't be unpickled without torch
        "env": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                "python": platform.python_version(),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "amp": str(amp_dtype)},
    }
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    if on_epoch_end:
        on_epoch_end()
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="One run: train on LEVIR-CD, then test on LEVIR-CD and WHU-CD.")
    ap.add_argument("--fusion", required=True, choices=["concat", "diff", "attn", "diffattn"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--limit-train", type=int, default=1780, help="0 = all 7120 patches")
    ap.add_argument("--levir-root", default=DEFAULTS["levir_root"])
    ap.add_argument("--whu-root", default=DEFAULTS["whu_root"])
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    run(dict(fusion=a.fusion, seed=a.seed, epochs=a.epochs, limit_train=a.limit_train or None,
             levir_root=a.levir_root, whu_root=a.whu_root, out_dir=a.out_dir or f"runs/{a.fusion}_s{a.seed}"))
