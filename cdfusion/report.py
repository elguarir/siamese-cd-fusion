"""Prints the numbers of the article that are not in the tables of aggregate.py. Pure Python.

    python -m cdfusion.report            (from the root of the repository)

Best-threshold F1, F1 at a few thresholds, false alarms on identical and on real pairs, cost, shifts of 1, 3 and 4 px.
"""
import glob
import json
import os
import statistics as st

from .aggregate import ALL_FUSIONS, NAMES


def load(*folders):
    return [json.load(open(p, encoding="utf-8")) for d in folders for p in sorted(glob.glob(os.path.join(d, "*_s?.json")))]


def ms(v, d=2):
    return f"{st.fmean(v):.{d}f} ± {st.stdev(v):.{d}f}"


def f1_from(hist):
    """F1 (%) when every pixel at or above bin i is called change, for each bin i."""
    pos, neg = hist["hist_change"], hist["hist_no_change"]
    total, tp, fp, out = sum(pos), 0, 0, [0.0] * len(pos)
    for i in range(len(pos) - 1, -1, -1):
        tp += pos[i]
        fp += neg[i]
        out[i] = 200 * tp / (tp + fp + total)
    return out


def table(title, rows, fusions):
    print(f"\n### {title}\n\n| | " + " | ".join(NAMES[f] for f in fusions) + " |\n|---|" + "---|" * len(fusions))
    for name, fn in rows:
        print(f"| {name} | " + " | ".join(fn(f) for f in fusions) + " |")


def main(root="results"):
    runs = {(r["config"]["fusion"], r["config"]["seed"]): r for r in load(f"{root}/main", f"{root}/followup")}
    an = {(r["fusion"], r["seed"]): r for r in load(f"{root}/analysis")}
    fusions = [f for f in ALL_FUSIONS if any(g == f for g, _ in an)]
    of = lambda d, f: [d[k] for k in sorted(d) if k[0] == f]
    fpr = lambda t: 100 * t["fp"] / (t["fp"] + t["tn"])
    curve = {k: {ds: f1_from(r["full"][ds]) for ds in ("levir", "whu")} for k, r in an.items()}

    for ds, name in (("levir", "LEVIR-CD"), ("whu", "WHU-CD")):
        at = lambda t: (lambda f: ms([c[ds][round(t * len(c[ds]))] for c in of(curve, f)]))
        table(f"F1 (%) on {name} by decision threshold",
              [(f"threshold {t}", at(t)) for t in (0.2, 0.5, 0.8)] +
              [("best threshold of each model", lambda f: ms([max(c[ds]) for c in of(curve, f)])),
               ("value of that threshold", lambda f: ms([c[ds].index(max(c[ds])) / len(c[ds]) for c in of(curve, f)]))], fusions)
    table("Unchanged pixels marked as change (%)",
          [("real pairs, LEVIR-CD", lambda f: ms([fpr(r["tests"]["levir_s0_full"]) for r in of(runs, f)])),
           ("real pairs, WHU-CD", lambda f: ms([fpr(r["tests"]["whu_s0_full"]) for r in of(runs, f)])),
           ("identical images, worst case of all models and sets",
            lambda f: f"{max(fpr(t) for r in of(an, f) for t in r['identical'].values()):.2f}")], fusions)
    table("F1 (%) for the shifts added after the main study",
          [(f"{ds}, {s} px", lambda f, k=f"{ds}_s{s}_m5": ms([100 * r["shift"][k]["f1"] for r in of(an, f)]))
           for ds in ("levir", "whu") for s in (1, 3, 4)], fusions)
    table("Cost (Tesla T4)",
          [("parameters (M)", lambda f: f"{of(runs, f)[0]['params']['total'] / 1e6:.2f}"),
           ("seconds per epoch", lambda f: f"{st.fmean(h['epoch_seconds'] for r in of(runs, f) for h in r['history']):.0f}"),
           ("ms per 256 x 256 pair", lambda f: f"{st.fmean(r['speed']['ms_median'] for r in of(an, f)):.1f}")], fusions)


if __name__ == "__main__":
    main()
