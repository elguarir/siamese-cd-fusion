"""Apply the decision rule that was FIXED BEFORE the runs (see README). Pure Python.

    python -m cdfusion.decide results/main/summary.json

Attention counts as "better" on a test only if, against BOTH concatenation and subtraction
(paired by seed): the mean F1 difference is > 0, it is larger than its std, and attention
wins in every seed (all but one when there are 6 or more seeds).
Tests: WHU-CD full image (new dataset) and LEVIR-CD with the largest shift (misalignment).
Outcome A = better on both tests, C = better on only one (mixed), B = better on none.
"""

def tests_of(summary):
    p = summary["protocol"]
    return ["whu_s0_full", f"levir_s{max(p['shifts'])}_m{p['margin']}"]


def _passes(s):
    if not s or not s["n"] or s["mean"] is None or s["std"] is None:
        return False
    need = s["n"] if s["n"] < 6 else s["n"] - 1
    return s["mean"] > 0 and s["mean"] > s["std"] and s["wins"] >= need


def decide(summary):
    rows, per_test = [], {}
    for cond in tests_of(summary):
        ok_test = True
        for other in ("concat", "diff"):
            s = summary["paired"].get(f"attn-{other}.{cond}.f1")
            ok = _passes(s)
            ok_test &= ok
            rows.append({"test": cond, "vs": other, "ok": ok,
                         "mean": None if not s else s["mean"], "std": None if not s else s["std"],
                         "wins": None if not s else f"{s['wins']}/{s['n']}"})
        per_test[cond] = ok_test
    n_ok = sum(per_test.values())
    outcome = "A" if n_ok == len(per_test) else ("C" if n_ok else "B")
    return outcome, rows


def report(summary):
    outcome, rows = decide(summary)
    lines = ["| Test | Attention vs | Mean F1 diff (points) | Std | Seeds won | Rule met |", "|---|---|---|---|---|---|"]
    for r in rows:
        mean = "n/a" if r["mean"] is None else "%+.2f" % r["mean"]
        std = "n/a" if r["std"] is None else "%.2f" % r["std"]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (r["test"], r["vs"], mean, std, r["wins"],
                                                       "yes" if r["ok"] else "no"))
    meaning = {"A": "attention is better on both new conditions",
               "B": "no clear winner: the differences are not larger than the seed-to-seed variation",
               "C": "mixed: attention is better on only one of the two new conditions"}
    lines.append(f"\n**Outcome {outcome}**: {meaning[outcome]}.")
    return outcome, "\n".join(lines)


if __name__ == "__main__":
    import json
    import sys
    print(report(json.load(open(sys.argv[1], encoding="utf-8")))[1])
