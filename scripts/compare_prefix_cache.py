"""
Compare a baseline run and a prefix-cached run (both made with --stats_path, same --seed).

    python scripts/compare_prefix_cache.py runs/base.json runs/cache.json

Checks the search followed the same trajectory and reports speedup / skip rate / memory.
"""

import json
import sys


def main(base_path, cache_path):
    base = json.load(open(base_path))
    cache = json.load(open(cache_path))
    tb, tc = base["trajectory"], cache["trajectory"]
    n = min(len(tb), len(tc))

    same_parent = sum(tb[i]["parent"] == tc[i]["parent"] for i in range(n))
    max_fit_diff = max(abs(tb[i]["train_fitness"] - tc[i]["train_fitness"]) for i in range(n))
    first_div = next((i + 1 for i in range(n) if tb[i]["parent"] != tc[i]["parent"]), None)

    sb, sc = base["summary"], cache["summary"]
    print(f"generations compared       : {n}")
    print(f"identical parent configs   : {same_parent}/{n}" + (f"  (first divergence at gen {first_div})" if first_div else ""))
    print(f"max |train fitness diff|   : {max_fit_diff:.3e}")
    print(f"final config identical     : {tb[n - 1]['parent'] == tc[n - 1]['parent']}")
    print()
    print(f"{'':28s}{'baseline':>14s}{'prefix cache':>14s}")
    print(f"{'selection time (s)':28s}{sb['selection_time_s']:14.1f}{sc['selection_time_s']:14.1f}")
    print(f"{'block forwards':28s}{sb['layer_forwards_executed']:14d}{sc['layer_forwards_executed']:14d}")
    print(f"{'peak GPU mem (GB)':28s}{sb['peak_gpu_mem_GB']:14.2f}{sc['peak_gpu_mem_GB']:14.2f}")
    print(f"{'peak cache size (GB)':28s}{'-':>14s}{sc['peak_cache_GB']:14.2f}")
    print()
    print(f"speedup (selection time)   : {sb['selection_time_s'] / sc['selection_time_s']:.2f}x")
    print(f"block-forward skip rate    : {100 * sc['layer_forward_skip_rate']:.1f}%")
    print(f"candidate hit rate         : {100 * sc['candidate_hit_rate']:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
