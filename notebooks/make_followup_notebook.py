"""Builds notebooks/followup_colab.ipynb: the follow-up runs (subtraction + attention) and the extra analyses.
The code cells are copies of cdfusion/*.py, so the notebook is self-contained."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "cdfusion")
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# Follow-up study: subtraction + attention, and analyses of the trained models

The main study (9 runs: concatenation, subtraction, attention, seeds 0, 1, 2) was finished before this notebook was written.
Nothing here changes its results or its decision rule.

**Hypothesis, written before these runs.** In the main study, subtraction transferred best to WHU-CD and attention lost the
fewest points under a shift. A block that first aligns date 2 with the attention window and then *subtracts* may keep both
advantages. We compare it with plain subtraction using the same rule as before (mean paired F1 difference > 0, larger than its
standard deviation, better in every seed) on the same two tests: WHU-CD, and LEVIR-CD shifted by 5 pixels.""")
code('''SEEDS, EPOCHS, LIMIT_TRAIN, BATCH_SIZE = [0, 1, 2], 10, 1780, 8      # same as the main study
TAG = "colab_e10_n1780"
DRIVE_DIR = "/content/drive/MyDrive/G18_experiment"
import os, sys, glob, json, shutil, subprocess, time, torch
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0))
from google.colab import drive
drive.mount("/content/drive")
os.makedirs("/content/cdfusion", exist_ok=True); os.chdir("/content")''')
for f in ("__init__", "model", "data", "metrics", "train", "analyze", "aggregate", "decide"):
    src = open(os.path.join(PKG, f + ".py"), encoding="utf-8").read() or "# package marker\n"
    code(f"%%writefile /content/cdfusion/{f}.py\n{src}")
code('''if not os.path.isdir("/content/data/WHU-CD-256/test"):
    subprocess.run(["tar", "-xf", f"{DRIVE_DIR}/data_prepared.tar", "-C", "/content"], check=True)
for d in ("LEVIR-CD-256/train", "LEVIR-CD-256/val", "LEVIR-CD-256/test", "WHU-CD-256/test"):
    print(d, len(os.listdir(f"/content/data/{d}/A")), "patches")''')
md("## Follow-up runs")
code('''from cdfusion.train import run
FU = f"{DRIVE_DIR}/results/followup"; os.makedirs(FU, exist_ok=True)
for seed in SEEDS:
    out_dir, final = f"{DRIVE_DIR}/runs/{TAG}/diffattn_s{seed}", f"{FU}/diffattn_s{seed}.json"
    if os.path.exists(final):
        print("already done:", final); continue
    t0 = time.time()
    res = run(dict(fusion="diffattn", seed=seed, epochs=EPOCHS, batch_size=BATCH_SIZE, limit_train=LIMIT_TRAIN, tag=TAG,
                   levir_root="/content/data/LEVIR-CD-256", whu_root="/content/data/WHU-CD-256", out_dir=out_dir, num_workers=2))
    shutil.copy(f"{out_dir}/result.json", final)
    if os.path.exists(f"{out_dir}/ckpt_last.pt"): os.remove(f"{out_dir}/ckpt_last.pt")
    print(f"DONE diffattn seed {seed} in {(time.time() - t0) / 60:.1f} min | best epoch {res['best_epoch']} | "
          f"LEVIR F1 {res['tests']['levir_s0_full']['f1']:.4f} | WHU F1 {res['tests']['whu_s0_full']['f1']:.4f}", flush=True)''')
code('''from cdfusion.aggregate import main as aggregate
summary = aggregate([f"{DRIVE_DIR}/results/{TAG}", FU], out=f"{DRIVE_DIR}/results/all")''')
md("## Analyses of the 12 trained models (no training)")
code('''from cdfusion.analyze import analyze
AN = f"{DRIVE_DIR}/results/analysis"
for seed in SEEDS:
    for fusion in ("concat", "diff", "attn", "diffattn"):
        if os.path.exists(f"{AN}/{fusion}_s{seed}.json"):
            print("already done:", fusion, seed); continue
        t0 = time.time()
        stored = json.load(open(f"{FU if fusion == 'diffattn' else f'{DRIVE_DIR}/results/{TAG}'}/{fusion}_s{seed}.json"))
        r = analyze(f"{DRIVE_DIR}/runs/{TAG}/{fusion}_s{seed}/ckpt_best.pt", fusion, seed, "/content/data/LEVIR-CD-256",
                    "/content/data/WHU-CD-256", AN, stored=stored)
        fa = {k: round(100 * v["fp"] / (v["fp"] + v["tn"]), 3) for k, v in r["identical"].items()}
        print(f"ANALYSED {fusion} s{seed} {time.time() - t0:.0f}s | F1 stored vs re-tested {r['sanity']} | "
              f"false alarms on identical pairs (%) {fa} | {r['speed']['ms_median']:.1f} ms", flush=True)''')
code('''# copy the raw images of the example patches and pack everything for download
for ds in ("levir", "whu"):
    names = json.load(open(f"{AN}/concat_s0.json"))[f"examples_{ds}"]
    root = "/content/data/" + ("LEVIR-CD-256" if ds == "levir" else "WHU-CD-256") + "/test"
    for n in names:
        for sub in ("A", "B", "label"):
            shutil.copy(f"{root}/{sub}/{n}", f"{AN}/examples/{ds}/{sub}__{n}")
subprocess.run(["zip", "-q", "-r", f"{DRIVE_DIR}/followup_results.zip", "results/followup", "results/all", "results/analysis"],
               cwd=DRIVE_DIR, check=True)
print("ALL FINISHED", os.path.getsize(f"{DRIVE_DIR}/followup_results.zip") / 1e6, "MB")''')
nb = {"cells": [{**c, "source": c["source"].splitlines(keepends=True)} for c in cells],
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(os.path.join(HERE, "followup_colab.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("notebook written,", len(cells), "cells")
