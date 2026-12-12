"""
Per-seed (paired) comparison between variants: which method wins on the same seed?

    python scripts/paired_compare.py runs/pop_surrogate_v2_10min
"""
import glob, itertools, json, math, os, re, statistics as st, sys

folder = sys.argv[1] if len(sys.argv) > 1 else "runs/pop_surrogate_v2_10min"
r = {}
for p in glob.glob(os.path.join(folder, "*_seed*.json")):
    if os.path.basename(p).startswith("noise_"):
        continue
    v, s = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(p)).groups()
    r.setdefault(v, {})[int(s)] = json.load(open(p))["summary"]
variants = sorted(r)

# rough two-sided p-value of a paired t-test (t distribution via a normal approximation with small-sample correction)
def t_pvalue(t, df):
    x = df / (df + t * t)
    # regularized incomplete beta I_x(df/2, 1/2) by continued fraction
    a, b = df / 2, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        d = 1 / d if abs(d) > 1e-30 else 1e30
        c = 1 + num / c if abs(c) > 1e-30 else 1e30
        f *= c * d
    return min(1.0, front * (f - 1))

for a, b in itertools.combinations(variants, 2):
    seeds = sorted(set(r[a]) & set(r[b]))
    if len(seeds) < 2:
        continue
    print(f"\n{a} vs {b} ({len(seeds)} paired seeds; negative = {a} better)")
    for key, name in [("final_heldout_kl", "held-out KL"), ("final_ppl_eval_fineweb_edu", "FineWeb-Edu"), ("final_ppl_eval_wikitext2", "WikiText-2"), ("final_ppl_eval_c4", "C4")]:
        if any(r[a][s].get(key) is None or r[b][s].get(key) is None for s in seeds):
            continue
        d = [100 * (r[a][s][key] / r[b][s][key] - 1) for s in seeds]
        m, sd = st.mean(d), st.stdev(d)
        t = m / (sd / math.sqrt(len(d))) if sd > 0 else float("inf")
        p = t_pvalue(abs(t), len(d) - 1) if sd > 0 else 0.0
        print(f"  {name:12s} per seed " + " ".join(f"{x:+5.1f}" for x in d)
              + f" | mean {m:+.1f}% | wins {sum(x < 0 for x in d)}/{len(d)} | paired t p = {p:.2f}")
