"""Combine the result JSON files of all runs into mean ± std tables.
Pure Python (no numpy / torch), so it runs on any laptop.

    python -m cdfusion.aggregate results/main                              (Tables of the main study)
    python -m cdfusion.aggregate results/main results/followup --out results/all    (+ follow-up block)

Writes into the first folder (or into --out):
  summary.json       every number, with the per-seed values
  placeholders.json  the values used to fill the abstract templates
  table_f1.md, table_iou.md, table_paired.md, table.csv
It STOPS if it finds a smoke run (fake data) or runs with different settings.
All metrics are shown in % (x100), mean ± sample standard deviation over seeds.
"""
import csv
import glob
import json
import os
import statistics
import sys

ALL_FUSIONS = ["concat", "diff", "attn", "diffattn"]
NAMES = {"concat": "Concatenation", "diff": "Subtraction", "attn": "Attention", "diffattn": "Subtraction + attention"}
METRICS = ["f1", "iou", "precision", "recall"]
ALL_PAIRS = [("attn", "concat"), ("attn", "diff"), ("concat", "diff"),
             ("diffattn", "concat"), ("diffattn", "diff"), ("diffattn", "attn")]
PROTOCOL_KEYS = ["epochs", "batch_size", "lr", "weight_decay", "warmup_epochs", "window", "heads", "pretrained",
                 "shifts", "margin", "shift_seed", "limit_train", "limit_eval", "subset_seed", "smoke"]
OUTPUTS = {"summary.json", "placeholders.json"}


def load_runs(folders, allow_smoke=False):
    folders = [folders] if isinstance(folders, str) else folders
    runs, seen = [], {}
    for p in [p for d in folders for p in sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True))]:
        if os.path.basename(p) in OUTPUTS:
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if "tests" not in r:
            continue
        c = r["config"]
        if c.get("smoke") and not allow_smoke:
            sys.exit(f"STOP: {p} is a smoke-test run on FAKE data. Remove it.")
        key = (c["fusion"], c["seed"])
        if key in seen:
            sys.exit(f"STOP: {key} appears twice: {seen[key]} and {p}")
        seen[key] = p
        runs.append(r)
    if not runs:
        sys.exit(f"no result files in {folders}")
    ref = {k: runs[0]["config"].get(k) for k in PROTOCOL_KEYS}
    for r in runs[1:]:
        diff = {k: (ref[k], r["config"].get(k)) for k in PROTOCOL_KEYS if r["config"].get(k) != ref[k]}
        if diff:
            sys.exit(f"STOP: runs were trained with different settings: {diff}")
    # same test data for everybody? (pixel count and number of changed pixels must match)
    for cond in {c for r in runs for c in r["tests"]}:
        sizes = {(t["tp"] + t["fp"] + t["fn"] + t["tn"], t["tp"] + t["fn"])
                 for r in runs for c, t in r["tests"].items() if c == cond}
        if len(sizes) > 1:
            sys.exit(f"STOP: test set '{cond}' is not the same in all runs (pixels, changed pixels): {sizes}. "
                     "Someone prepared the data differently (e.g. another WHU --scale).")
    envs = {(r["env"]["device"], r["env"]["torch"]) for r in runs}
    if len(envs) > 1:
        print("WARNING: runs come from different GPUs / torch versions:", envs, "- report this as a limitation.")
    return runs, ref


def with_derived(r):
    """Per-run drops, computed BEFORE averaging (mean of drops, not drop of means)."""
    t = dict(r["tests"])
    m, shifts = r["config"]["margin"], r["config"]["shifts"]
    if "levir_s0_full" in t and "whu_s0_full" in t:
        t["drop_levir_to_whu"] = {k: t["levir_s0_full"][k] - t["whu_s0_full"][k] for k in METRICS}
    for ds in ("levir", "whu"):
        base = t.get(f"{ds}_s0_m{m}")
        for s in shifts:
            if s and base and f"{ds}_s{s}_m{m}" in t:
                t[f"drop_{ds}_shift{s}"] = {k: base[k] - t[f"{ds}_s{s}_m{m}"][k] for k in METRICS}
    return t


def stats(values):
    n = len(values)
    return {"mean": statistics.fmean(values) if n else None,
            "std": statistics.stdev(values) if n >= 2 else None, "n": n, "values": values}


def summarize(runs, protocol):
    present = {r["config"]["fusion"] for r in runs}
    FUSIONS = [f for f in ALL_FUSIONS if f in present]
    PAIRS = [(x, y) for x, y in ALL_PAIRS if x in present and y in present]
    per = {(r["config"]["fusion"], r["config"]["seed"]): with_derived(r) for r in runs}
    conds = []
    for t in per.values():
        conds += [c for c in t if c not in conds]
    table = {}
    for cond in conds:
        table[cond] = {}
        for f in FUSIONS:
            seeds = sorted(s for (ff, s) in per if ff == f and cond in per[(ff, s)])
            table[cond][f] = {m: {**stats([100 * per[(f, s)][cond][m] for s in seeds]), "seeds": seeds} for m in METRICS}
    paired = {}
    for x, y in PAIRS:
        for cond in conds:
            seeds = sorted(s for (f, s) in per if f == x and (y, s) in per and cond in per[(x, s)] and cond in per[(y, s)])
            for m in ("f1", "iou"):
                d = [100 * (per[(x, s)][cond][m] - per[(y, s)][cond][m]) for s in seeds]
                paired[f"{x}-{y}.{cond}.{m}"] = {**stats(d), "wins": sum(v > 0 for v in d), "seeds": seeds}
    by_fusion = {r["config"]["fusion"]: r["params"] for r in runs}
    params = {f: by_fusion[f] for f in FUSIONS}
    best_epochs = {f: [r["best_epoch"] for r in runs if r["config"]["fusion"] == f] for f in FUSIONS}
    n_train = sorted({r.get("n_train") for r in runs if r.get("n_train")})
    return {"protocol": protocol, "n_runs": len(runs), "n_train": n_train, "conditions": table, "paired": paired,
            "params": params, "best_epochs": best_epochs,
            "env": sorted({f"{r['env']['device']} / torch {r['env']['torch']}" for r in runs})}


def fmt(s, signed=False):
    if s["mean"] is None:
        return "n/a"
    sign = "+" if signed and s["mean"] > 0 else ""
    return f"{sign}{s['mean']:.2f}" + (f" ± {s['std']:.2f}" if s["std"] is not None else " (1 run)")


def placeholders(summary):
    ph = {}
    for cond, fs in summary["conditions"].items():
        for f, ms in fs.items():
            for m, s in ms.items():
                if s["mean"] is None:
                    continue
                ph[f"{cond}.{f}.{m}"] = fmt(s)
                ph[f"{cond}.{f}.{m}.mean"] = f"{s['mean']:.2f}"
                if s["std"] is not None:
                    ph[f"{cond}.{f}.{m}.std"] = f"{s['std']:.2f}"
    for k, s in summary["paired"].items():
        if s["mean"] is None:
            continue
        ph[f"pair.{k}"] = fmt(s, signed=True)
        ph[f"pair.{k}.mean"] = f"{s['mean']:+.2f}"
        ph[f"pair.{k}.wins"] = str(s["wins"])
        ph[f"pair.{k}.n"] = str(s["n"])
    FUSIONS = list(summary["params"])
    for f, p in summary["params"].items():
        ph[f"params.{f}.total"] = f"{p['total'] / 1e6:.2f} M"
        ph[f"params.{f}.fusion"] = f"{p['fusion'] / 1e6:.2f} M"
    seeds = [len(summary["conditions"]["levir_s0_full"][f]["f1"]["seeds"]) for f in FUSIONS
             if "levir_s0_full" in summary["conditions"]]
    if seeds:
        ph["n_seeds"] = str(min(seeds))
    shifts = [s for s in summary["protocol"]["shifts"] if s]
    ph["shifts_text"] = " and ".join(str(s) for s in shifts)
    ph["max_shift"] = str(max(shifts)) if shifts else "0"
    ph["epochs"] = str(summary["protocol"]["epochs"])
    if len(summary.get("n_train", [])) == 1:
        ph["train_patches"] = str(summary["n_train"][0])
    ph["margin"] = str(summary["protocol"]["margin"])
    return ph


def label(cond, margin):
    ds = {"levir": "LEVIR-CD test", "whu": "WHU-CD test (never seen)"}
    if cond.endswith("_s0_full"):
        return ds[cond.split("_")[0]] + ", full image"
    if cond.startswith("drop_levir_to_whu"):
        return "Drop LEVIR -> WHU (lower is better)"
    if cond.startswith("drop_"):
        _, d, s = cond.split("_")
        return f"Drop on {d.upper()} when shifted {s[5:]} px (lower is better)"
    d, s, _ = cond.split("_")
    return f"{ds[d]}, shift {s[1:]} px (border {margin} px ignored)"


def write_tables(summary, folder):
    FUSIONS = list(summary["params"])
    margin = summary["protocol"]["margin"]
    for m in ("f1", "iou"):
        lines = [f"| Test condition ({m.upper()} %, mean ± std) | " + " | ".join(NAMES[f] for f in FUSIONS) + " |",
                 "|---|" + "---|" * len(FUSIONS)]
        for cond, fs in summary["conditions"].items():
            lines.append(f"| {label(cond, margin)} | " + " | ".join(fmt(fs[f][m]) for f in FUSIONS) + " |")
        n = {f: len(summary["conditions"]["levir_s0_full"][f][m]["seeds"]) for f in FUSIONS} \
            if "levir_s0_full" in summary["conditions"] else {}
        lines.append(f"\nSeeds per method: {n}. Std = sample standard deviation over seeds.")
        open(os.path.join(folder, f"table_{m}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    lines = ["| Comparison (F1 points, same seed) | Condition | Mean difference ± std | Seeds where first is better |",
             "|---|---|---|---|"]
    for k, s in summary["paired"].items():
        pair, cond, m = k.split(".")
        if m == "f1" and s["n"]:
            a, b = pair.split("-")
            lines.append(f"| {NAMES[a]} - {NAMES[b]} | {label(cond, margin)} | {fmt(s, True)} | {s['wins']} / {s['n']} |")
    open(os.path.join(folder, "table_paired.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    with open(os.path.join(folder, "table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "fusion", "metric", "mean", "std", "n", "seeds", "values"])
        for cond, fs in summary["conditions"].items():
            for fu, ms in fs.items():
                for m, s in ms.items():
                    w.writerow([cond, fu, m, s["mean"], s["std"], s["n"], s["seeds"], s["values"]])


def main(folders, out=None, allow_smoke=False):
    folders = [folders] if isinstance(folders, str) else folders
    folder = out or folders[0]
    os.makedirs(folder, exist_ok=True)
    runs, protocol = load_runs(folders, allow_smoke)
    summary = summarize(runs, protocol)
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(folder, "placeholders.json"), "w", encoding="utf-8") as f:
        json.dump(placeholders(summary), f, indent=1, ensure_ascii=False)
    write_tables(summary, folder)
    print(open(os.path.join(folder, "table_f1.md"), encoding="utf-8").read())
    print(open(os.path.join(folder, "table_paired.md"), encoding="utf-8").read())
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-smoke", action="store_true")
    a = ap.parse_args()
    main(a.folders, a.out, a.allow_smoke)
