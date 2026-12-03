"""Where the time went in the quantization / sparsity runs: weight loading vs model computation, per variant."""
import glob, json, os, re, statistics as st, sys
from collections import defaultdict
folder = sys.argv[1]
runs = defaultdict(list)
for p in glob.glob(os.path.join(folder, "*_seed*.json")):
    runs[re.sub(r"_seed\d+\.json$", "", os.path.basename(p))].append(json.load(open(p))["summary"])
keys = [("weight loading (s)", "weight_load_time_s", "{:.0f}"), ("model computation (s)", "model_compute_time_s", "{:.0f}"),
        ("loading share of selection", None, "{:.0%}"), ("disk read (GB)", "disk_GB_read", "{:.1f}"),
        ("weight-cache hit rate", "weight_cache_hit_rate", "{:.0%}"), ("prefix-cache skip rate", "layer_forward_skip_rate", "{:.0%}"),
        ("final mean level (sanity)", "final_mean_level", "{:.3f}"),
        ("search wall-clock (min)", "search_wall_time_s", "{:.1f}", 1 / 60), ("grad surrogate refreshes", "grad_refreshes", "{:.1f}"),
        ("grad refresh time (s)", "grad_refresh_time_s", "{:.0f}"), ("grad predictor fits", "grad_regression_fits", "{:.0f}")]
names = sorted(runs)
print("\nTime split (means over seeds)")
print(f"{'':30s}" + "".join(f"{n:>22s}" for n in names))
for row in keys:
    label, k, fmt = row[:3]
    mult = row[3] if len(row) > 3 else 1
    cells = []
    for n in names:
        if k is None:
            v = st.mean(s["weight_load_time_s"] / max(1e-9, s["selection_time_s"]) for s in runs[n])
        else:
            vals = [s.get(k) for s in runs[n] if s.get(k) is not None]
            v = st.mean(vals) * mult if vals else None
        cells.append(fmt.format(v) if v is not None else "-")
    print(f"{label:30s}" + "".join(f"{c:>22s}" for c in cells))
print("Search wall-clock includes the gradient refreshes (only their forward+backward is charged to the forward budget).")
print("If loading is a large share, prefix caching saves little wall-clock time here; the CPU weight cache is what helps.")
