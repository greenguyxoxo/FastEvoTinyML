"""
Check 1: do different seeds plateau at the same quality, and on the same configurations?

    python scripts/check_plateau_seeds.py runs/pop_surrogate_v2_20min

For each variant (A_pop1, B_pop4, C_pop4_surr) and seed it reports:
  * final held-out KL, and the spread across seeds
  * when the run reached its plateau (first time held-out KL got within 1% of its run's best)
  * how many of the 32 blocks differ between the seeds' final configurations

Reading:
  same quality + different configs  -> broad plateau of equally good solutions (stop early)
  same quality + same configs       -> one clear optimum that the method reliably finds
  different quality across seeds    -> local optima (restarts / diversity should help)
"""

import glob
import itertools
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

VALID = {"none", "attn", "mlp", "attn+mlp"}


def final_config(stats, log_path):
    cfg = stats["summary"].get("final_config")
    if cfg:
        return cfg
    n = len(stats["trajectory"][-1]["parent"])
    if os.path.exists(log_path):
        lines = open(log_path, errors="ignore").read().splitlines()
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].strip() == "Final configuration:":
                block = [l.strip() for l in lines[i + 1 : i + 1 + n]]
                if len(block) == n and all(b in VALID for b in block):
                    return block
    return None


def sublayer_diff(a, b):
    """Depth configs: sublayers removed in one config but not the other. Level configs: total level difference."""
    if a and isinstance(a[0], (int, float)):
        return int(sum(abs(x - y) for x, y in zip(a, b)))
    d = 0
    for x, y in zip(a, b):
        d += (("attn" in x) != ("attn" in y)) + (("mlp" in x) != ("mlp" in y))
    return d


def main(folder):
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(folder, "*_seed*.json"))):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(path))
        if not m or os.path.basename(path).startswith("noise_"):
            continue
        stats = json.load(open(path))
        runs[m.group(1)][int(m.group(2))] = (stats, final_config(stats, path.replace(".json", ".log")))

    for variant in sorted(runs):
        seeds = runs[variant]
        print(f"\n=== {variant}: {len(seeds)} seeds ===")
        print(f"{'seed':>5s}{'held-out KL':>13s}{'best during run':>17s}{'plateau at (min)':>18s}{'restarts':>10s}")
        finals = []
        for s in sorted(seeds):
            stats, _ = seeds[s]
            h = stats["summary"].get("final_heldout_kl")
            curve = [(t["cumulative_search_time_s"] / 60, t["heldout_kl"]) for t in stats["trajectory"] if "heldout_kl" in t]
            best = min(k for _, k in curve) if curve else float("nan")
            plateau = next((m for m, k in curve if k <= 1.01 * best), float("nan")) if curve else float("nan")
            finals.append(h)
            print(f"{s:>5d}{h:>13.4f}{best:>17.4f}{plateau:>18.1f}{stats['summary'].get('restarts', 0):>10d}")
        vals = [v for v in finals if v is not None]
        if len(vals) > 1:
            print(f"  held-out KL across seeds: mean {st.mean(vals):.4f}, sd {st.stdev(vals):.4f} "
                  f"({100 * st.stdev(vals) / st.mean(vals):.1f}% of mean), range {min(vals):.4f}-{max(vals):.4f}")
        cfgs = {s: c for s, (_, c) in seeds.items() if c}
        if len(cfgs) > 1:
            diffs = [sublayer_diff(cfgs[a], cfgs[b]) for a, b in itertools.combinations(sorted(cfgs), 2)]
            print(f"  final configs: difference between seeds (depth: sublayers removed in only one of a pair, max 48; levels: total level difference): mean {st.mean(diffs):.1f}, "
                  f"min {min(diffs)}, max {max(diffs)}")

    print("\nReading: compare each variant's seed spread with the gaps between variants.")
    print("  Small spread + configs that differ a lot -> broad plateau of equally good solutions.")
    print("  Large spread -> seeds get stuck in different local optima.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/pop_surrogate_v2_20min")
