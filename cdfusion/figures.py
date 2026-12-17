"""Draws every figure of the article from the saved results.

    python -m cdfusion.figures --main results/main --followup results/followup --analysis results/analysis --out figures
"""
import argparse
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

NAMES = {"concat": "Concatenation", "diff": "Subtraction", "attn": "Attention", "diffattn": "Subtraction + attention"}
# colour-blind safe (Okabe-Ito); markers and line styles also differ, so it reads in black and white
STYLE = {"concat": ("#0072B2", "o", "-"), "diff": ("#D55E00", "s", "--"), "attn": ("#009E73", "^", "-."),
         "diffattn": ("#7B3F98", "D", ":")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": 0.6, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})
COL = 3.45  # width of one IEEE column, in inches


def load(folder):
    return {(r["config"]["fusion"], r["config"]["seed"]): r
            for r in (json.load(open(p)) for p in glob.glob(os.path.join(folder, "*_s?.json")))}


def save(fig, out, name):
    for ext in ("pdf", "png"):   # pdf for the article, png for the README
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def method(out):
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    ax.set_xlim(0, 142); ax.set_ylim(0, 51); ax.axis("off")

    def box(x, y, w, h, text, fc="white", size=7.5, ls="-", weight="normal"):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="black", lw=0.7, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight)

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="black", ls=ls,
                                     shrinkA=0, shrinkB=0))
    enc, fus, dec = "#DCE9F5", "#FBE3D3", "#E3F1E1"
    box(1, 36, 12, 9, "Image\ndate 1"); box(1, 6, 12, 9, "Image\ndate 2")
    box(19, 34, 19, 13, "ResNet-18\nencoder", enc); box(19, 4, 19, 13, "ResNet-18\nencoder", enc)
    arrow(13, 40.5, 19, 40.5); arrow(13, 10.5, 19, 10.5)
    ax.add_patch(FancyArrowPatch((28.5, 17), (28.5, 34), arrowstyle="<|-|>", mutation_scale=6, lw=0.7, ls="--", color="black",
                                 shrinkA=0, shrinkB=0))
    ax.text(27.3, 25.5, "same\nweights", ha="right", va="center", fontsize=7)
    box(49, 17, 17, 17, "Fusion block\n(one per scale,\n5 scales)", fus, weight="bold", size=7)
    arrow(38, 40.5, 55, 34); arrow(38, 10.5, 55, 17)
    ax.text(47, 39.8, "$f_1$", fontsize=8.5); ax.text(47, 9.6, "$f_2$", fontsize=8.5)
    box(72, 19, 14, 13, "U-Net-style\ndecoder", dec); arrow(66, 25.5, 72, 25.5)
    box(72, 2, 14, 9, "Change\nmap"); arrow(79, 19, 79, 11)
    ax.plot([91, 91], [1, 50], color="0.6", lw=0.6, ls=(0, (4, 3)))
    ax.text(93, 47.5, "Content of the fusion block (the only part that changes)", fontsize=7.5, weight="bold", va="center")
    rows = [("Concatenation", r"conv$_{3\times3}$([$f_1$, $f_2$])"),
            ("Subtraction", r"conv$_{3\times3}$(|$f_1 - f_2$|)"),
            ("Attention", r"conv$_{3\times3}$([$f_1$, $A(f_1, f_2)$])"),
            ("Subtraction + attention\n(follow-up)", r"conv$_{3\times3}$(|$f_1 - A(f_1, f_2)$|)")]
    for i, (n, f) in enumerate(rows):
        y = 37 - i * 9
        box(93, y, 22, 7.5, n, fus, size=6.1 if i == 3 else 7.2, ls="--" if i == 3 else "-")
        ax.text(117, y + 3.75, f, fontsize=8, va="center")
    ax.text(93, 4, r"$A(f_1, f_2)$: each position of $f_1$ reads a $7\times7$ window of $f_2$", fontsize=7.5, va="center")
    save(fig, out, "fig_method")


def curves(runs, out):
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    for f in NAMES:
        hs = [[100 * h["val_f1"] for h in r["history"]] for (g, _), r in sorted(runs.items()) if g == f]
        if not hs:
            continue
        c, m, ls = STYLE[f]; h = np.array(hs); x = np.arange(1, h.shape[1] + 1)
        ax.plot(x, h.mean(0), color=c, marker=m, ls=ls, ms=3, lw=1.1, label=NAMES[f])
        ax.fill_between(x, h.min(0), h.max(0), color=c, alpha=0.15, lw=0)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation F1 (%)"); ax.set_xticks(range(1, 11)); ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, out, "fig_curves")


def shifts(runs, an, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.15))
    for ax, ds, t in zip(axes, ("levir", "whu"), ("(a) LEVIR-CD test", "(b) WHU-CD test (never used for training)")):
        for f in NAMES:
            seeds = sorted(s for g, s in runs if g == f)
            if not seeds:
                continue
            pts = []
            for s in range(6):
                k = f"{ds}_s{s}_m5"
                v = [100 * runs[(f, q)]["tests"][k]["f1"] if k in runs[(f, q)]["tests"]
                     else 100 * an[(f, q)]["shift"][k]["f1"] for q in seeds if k in runs[(f, q)]["tests"] or (f, q) in an]
                if len(v) == len(seeds):
                    pts.append((s, st.fmean(v), st.stdev(v)))
            c, m, ls = STYLE[f]
            ax.errorbar(*zip(*[(p[0], p[1]) for p in pts]), yerr=[p[2] for p in pts], color=c, marker=m, ls=ls, ms=3.2, lw=1.1,
                        capsize=2, elinewidth=0.7, label=NAMES[f])
        ax.set_title(t, fontsize=8); ax.set_xlabel("Shift of the second image (pixels)"); ax.set_ylabel("F1 (%)")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(w_pad=1.5); save(fig, out, "fig_shift")


def examples(an_dir, out, per_ds=2):
    cols = ["Date 1", "Date 2", "Ground truth"] + [NAMES[f] for f in NAMES]
    rows = []
    for ds in ("levir", "whu"):
        d = os.path.join(an_dir, "examples", ds)
        rows += [(ds, d, n) for n in sorted(os.path.basename(p)[3:] for p in glob.glob(os.path.join(d, "A__*")))[:per_ds]]
    if not rows:
        print("example figure skipped: the original patches (A__, B__, label__) are not in", an_dir)
        return
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(7.1, 7.1 / len(cols) * len(rows) * 1.03))
    for i, (ds, d, n) in enumerate(rows):
        rd = lambda p, mode: np.asarray(Image.open(os.path.join(d, f"{p}__{n}")).convert(mode))
        gt = rd("label", "L") > 127
        ims = [rd("A", "RGB"), rd("B", "RGB"), np.repeat((gt * 255).astype(np.uint8)[..., None], 3, 2)]
        for f in NAMES:
            p, im = rd(f, "L") > 127, np.zeros(gt.shape + (3,), np.uint8)
            im[p & gt] = 255; im[p & ~gt] = (230, 60, 40); im[~p & gt] = (60, 130, 230)
            ims.append(im)
        for j, im in enumerate(ims):
            ax = axes[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j].replace(" + ", " +\n"), fontsize=7.5, pad=3)
            if j == 0:
                ax.set_ylabel("LEVIR-CD" if ds == "levir" else "WHU-CD", fontsize=7.5, labelpad=2)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, out, "fig_examples")


def thresholds(an, out):
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for f in NAMES:
        cs = []
        for (g, _), r in sorted(an.items()):
            if g == f:
                h = r["full"]["whu"]; pos, neg = np.array(h["hist_change"]), np.array(h["hist_no_change"])
                tp, fp = pos[::-1].cumsum()[::-1], neg[::-1].cumsum()[::-1]
                cs.append(100 * 2 * tp / (tp + fp + pos.sum()))
        if cs:
            c, _, ls = STYLE[f]; h = np.array(cs); x = np.arange(h.shape[1]) / h.shape[1]
            ax.plot(x, h.mean(0), color=c, ls=ls, lw=1.2, label=NAMES[f]); ax.fill_between(x, h.min(0), h.max(0), color=c, alpha=0.13, lw=0)
    ax.axvline(0.5, color="0.4", lw=0.6); ax.set_xlabel("Decision threshold"); ax.set_ylabel("F1 on WHU-CD (%)")
    ax.set_xlim(0, 1); ax.grid(alpha=0.3, lw=0.4); ax.legend(fontsize=6.5, frameon=True, framealpha=1, edgecolor="none", loc="lower center")
    save(fig, out, "fig_thresholds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/main"); ap.add_argument("--followup", default="results/followup")
    ap.add_argument("--analysis", default="results/analysis"); ap.add_argument("--out", default="figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    runs = {**load(a.main), **load(a.followup)}
    an = {(r["fusion"], r["seed"]): r for r in (json.load(open(p)) for p in glob.glob(os.path.join(a.analysis, "*_s?.json")))}
    method(a.out); curves(runs, a.out); shifts(runs, an, a.out)
    if an:
        thresholds(an, a.out); examples(a.analysis, a.out)
