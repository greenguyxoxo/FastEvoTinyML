"""
Compare search variants (any number of --stats_path JSON files; several seeds per variant are averaged).

    python scripts/compare_methods.py runs/pop_surrogate/*.json

Variant name = file name without the _seedN.json suffix.
Also writes <dir>/curves.csv: cumulative search time vs. stage-final train fitness per generation.
"""

import csv
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

runs = defaultdict(list)
for path in sys.argv[1:]:
    name = re.sub(r"_seed\d+\.json$", "", os.path.basename(path))
    runs[name].append(json.load(open(path)))


def ms(vals, fmt):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return fmt.format(vals[0])
    return f"{fmt.format(st.mean(vals))} ± {fmt.format(st.stdev(vals))}"


rows = [
    ("seeds", lambda s: None, None),
    ("generations completed", lambda s: s["generations_completed"], "{:.0f}"),
    ("search time (min)", lambda s: s["search_time_s"] / 60, "{:.1f}"),
    ("held-out KL  (main metric, lower=better)", lambda s: s.get("final_heldout_kl"), "{:.4f}"),
    ("final KL, full calib set", lambda s: s.get("final_full_calib_kl"), "{:.4f}"),
    ("final FineWeb-Edu ppl", lambda s: s.get("final_ppl_eval_fineweb_edu"), "{:.2f}"),
    ("final WikiText-2 ppl", lambda s: s.get("final_ppl_eval_wikitext2"), "{:.2f}"),
    ("final C4 ppl", lambda s: s.get("final_ppl_eval_c4"), "{:.2f}"),
    ("restarts", lambda s: s.get("restarts"), "{:.1f}"),
    ("final pick came from archive", lambda s: (1.0 if s.get("final_choice_from_archive") else 0.0) if "final_choice_from_archive" in s else None, "{:.0%}"),
    ("annealing: worse moves accepted", lambda s: s.get("anneal_accepted_worse"), "{:.1f}"),
    ("annealing: better moves accepted", lambda s: s.get("anneal_accepted_better"), "{:.1f}"),
    ("mean population diversity", lambda s: s.get("mean_population_diversity"), "{:.1f}"),
    ("prefix-cache skip rate (%)", lambda s: 100 * s["layer_forward_skip_rate"], "{:.1f}"),
    ("surrogate spearman (stage 1)", lambda s: s.get("surrogate_mean_spearman_stage1"), "{:.2f}"),
    ("surrogate pick survival rate (%)", lambda s: 100 * s["surrogate_exploit_survival_rate"] if s.get("surrogate") else None, "{:.1f}"),
    ("false-rejection rate (%)", lambda s: 100 * s["surrogate_false_rejection_rate"] if s.get("surrogate") else None, "{:.1f}"),
]
names = list(runs)
width = max(22, *(len(n) + 2 for n in names))
print(f"{'':44s}" + "".join(f"{n:>{width}s}" for n in names))
for label, fn, fmt in rows:
    if fmt is None:
        cells = [str(len(runs[n])) for n in names]
    else:
        cells = [ms([fn(r["summary"]) for r in runs[n]], fmt) for n in names]
    print(f"{label:44s}" + "".join(f"{c:>{width}s}" for c in cells))
print("\nHeld-out KL is measured on data the search never sees; prefer it over calibration KL when they disagree.")
print("Survival rates are for stage 1, where a fixed number of the evaluated offspring survive (e.g. 4 of 32).")
print("Compare picks vs. rejected: a surrogate no better than random gives both about survivors/offspring (12.5%).")
print("Pick survival is capped near survivors/picks (4/27 = 14.8%) when rejected candidates never survive,")
print("so the informative number is how far false-rejection falls below 12.5%.")

out_dir = os.path.dirname(os.path.abspath(sys.argv[1]))
with open(os.path.join(out_dir, "curves.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "seed", "generation", "cumulative_search_time_s", "train_fitness", "population_diversity", "heldout_kl", "restart"])
    for n in names:
        for r in runs[n]:
            for t in r["trajectory"]:
                w.writerow([n, r["args"]["seed"], t["generation"], t["cumulative_search_time_s"], t["train_fitness"], t["population_diversity"], t.get("heldout_kl", ""), int(t.get("restart", False))])
print(f"Per-generation curves: {os.path.join(out_dir, 'curves.csv')}")
