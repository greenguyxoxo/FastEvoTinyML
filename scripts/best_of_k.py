"""
Would several short searches beat one long one?  Uses existing runs only (no GPU).

    python scripts/best_of_k.py runs/pop_surrogate_v2_10min

Part 1  Selection reliability: across seeds, does calibration KL (the only thing a real
        search may use to choose) rank runs the same way as held-out KL / WikiText-2?
Part 2  Best-of-k full runs (k x the compute): run k seeds, keep the one with the lowest
        full-calibration KL. Expected result = average over all subsets of k seeds.
Part 3  Equal compute: k runs of (budget / k) minutes each. Quality of a short run is read
        from its held-out curve at that time (the best parent's held-out KL, measured every
        10 generations). No calibration KL exists at intermediate times, so the pick here
        uses held-out KL: an optimistic upper bound. Part 1 tells you how optimistic.
"""

import glob
import itertools
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict


def spearman(a, b):
    n = len(a)
    if n < 3:
        return float("nan")
    ra = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(n), key=lambda i: b[i]))}
    ma, mb = (n - 1) / 2, (n - 1) / 2
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    den = math.sqrt(sum((ra[i] - ma) ** 2 for i in range(n)) * sum((rb[i] - mb) ** 2 for i in range(n)))
    return num / den if den else float("nan")


def expected_best_of_k(values_pick, values_report, k):
    """Average over all k-subsets of: report-value of the member with the lowest pick-value."""
    idx = range(len(values_pick))
    out = [values_report[min(sub, key=lambda i: values_pick[i])] for sub in itertools.combinations(idx, k)]
    return st.mean(out)


def curve_at(stats, minutes):
    """Held-out KL of the best parent at the last measurement taken by `minutes` of search time."""
    pts = [(t["cumulative_search_time_s"] / 60, t["heldout_kl"]) for t in stats["trajectory"] if "heldout_kl" in t]
    before = [k for m, k in pts if m <= minutes + 1e-9]
    return before[-1] if before else None


def main(folder):
    runs = defaultdict(dict)
    for p in glob.glob(os.path.join(folder, "*_seed*.json")):
        if os.path.basename(p).startswith("noise_"):
            continue
        v, s = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p)).groups()
        runs[v][int(s)] = json.load(open(p))

    budget = None
    for v in sorted(runs):
        seeds = sorted(runs[v])
        S = [runs[v][s]["summary"] for s in seeds]
        budget = budget or runs[v][seeds[0]]["args"].get("time_budget_min")
        calib = [x["final_full_calib_kl"] for x in S]
        held = [x["final_heldout_kl"] for x in S]
        wiki = [x.get("final_ppl_eval_wikitext2") for x in S]
        n = len(seeds)
        print(f"\n=================== {v}: {n} seeds ===================")

        # Part 1
        best_held = min(range(n), key=lambda i: held[i])
        best_calib = min(range(n), key=lambda i: calib[i])
        print("Part 1: does calibration KL pick the right run?")
        print(f"  Spearman(calib KL, held-out KL) across seeds = {spearman(calib, held):+.2f}")
        if all(w is not None for w in wiki):
            print(f"  Spearman(calib KL, WikiText-2)  across seeds = {spearman(calib, wiki):+.2f}")
        print(f"  Lowest calib KL is seed {seeds[best_calib]} (held-out {held[best_calib]:.4f}); "
              f"lowest held-out is seed {seeds[best_held]} ({held[best_held]:.4f})")

        # Part 2
        print(f"Part 2: best of k full {budget:g}-min runs, picked by calibration KL (costs k x {budget:g} min)")
        print(f"  {'k':>3s}{'compute (min)':>15s}{'held-out KL':>13s}{'vs k=1':>9s}{'WikiText-2':>12s}{'vs k=1':>9s}")
        h1 = st.mean(held)
        w1 = st.mean(wiki) if all(w is not None for w in wiki) else None
        for k in range(1, n + 1):
            h = expected_best_of_k(calib, held, k)
            row = f"  {k:>3d}{k * budget:>15g}{h:>13.4f}{100 * (h / h1 - 1):>+8.1f}%"
            if w1:
                w = expected_best_of_k(calib, wiki, k)
                row += f"{w:>12.2f}{100 * (w / w1 - 1):>+8.1f}%"
            print(row)

        # Part 3
        print(f"Part 3: equal compute, k runs of {budget:g}/k min (held-out curve; pick by held-out = optimistic)")
        print(f"  {'k':>3s}{'min per run':>13s}{'held-out KL':>13s}{'vs 1 run':>10s}{'runs with data':>16s}")
        base = None
        for k in range(1, n + 1):
            t = budget / k
            vals = [curve_at(runs[v][s], t) for s in seeds]
            vals = [x for x in vals if x is not None]
            if len(vals) < k:
                print(f"  {k:>3d}{t:>13.1f}{'-':>13s}{'':>10s}{len(vals):>13d}/{n}  (too short: no held-out point yet)")
                continue
            h = expected_best_of_k(vals, vals, k)
            base = base or h
            print(f"  {k:>3d}{t:>13.1f}{h:>13.4f}{100 * (h / base - 1):>+9.1f}%{len(vals):>13d}/{n}")

    print("\nReading:")
    print("  Part 1 Spearman near +1: calibration KL picks good runs, so best-of-k is practical.")
    print("  Part 2: the gain from k independent runs (the value of diversity) if compute were free.")
    print("  Part 3: if a k>1 row beats 1 run, several short searches beat one long one at equal compute.")
    print("  With 5 seeds these are rough estimates; use them to decide whether to build multi-start, not as results.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/pop_surrogate_v2_10min")
