"""
FastEvo (Akash's speedups) vs FastEvo + our surrogate / restarts / archive, paper setting, with references.

    python scripts/compare_fastevo_dr.py --dr_runs ~/fastevo-dr/runs --budget 45 \
        --ours runs/paper_45min --akash_runs ~/fastevo-akash/runs

Rows:
  F, FD, FDR (new)     Akash's FastEvo code, 45-min budget: plain / + ridge surrogate / + surrogate, restarts, archive
  our A, D, DR         our code without his speedups, same budget, GPU and held-out set (runs/paper_45min)
  Akash base / fast    his 160-generation runs (no held-out KL recorded; perplexities only)
Within the new runs, comparisons are paired by seed. Across codebases the random streams differ,
so those comparisons use an unpaired Welch t-test on the means.
"""
import argparse, glob, json, math, os, statistics as st

KEYS = [("heldout", "held-out KL"), ("fineweb", "FineWeb-Edu"), ("wikitext2", "WikiText-2"), ("c4", "C4")]


def t_pvalue(t, df):
    x = df / (df + t * t)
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


def records(path):
    out = [json.loads(l) for l in open(path)]
    return out, next((r for r in out if r.get("event") == "final"), None)


def load_fastevo(root, tag, with_heldout=True):
    runs = {}
    for p in glob.glob(os.path.join(root, tag, "*", "sparsity_0.375", "seed_*", "log.jsonl")):
        recs, f = records(p)
        if not f:
            continue
        seed = int(p.split("seed_")[1].split("/")[0])
        ho = [r["heldout_kl"] for r in recs if r.get("event") == "heldout"]
        runs[seed] = {"heldout": f.get("heldout_kl"), "fineweb": f.get("ppl_eval/fineweb_edu"),
                      "wikitext2": f.get("ppl_eval/wikitext2"), "c4": f.get("ppl_eval/c4"),
                      "calib": f.get("full_train_ppl"), "minutes": f["search_time_s"] / 60,
                      "gens": f.get("generations_completed", f.get("gen")), "restarts": f.get("restarts"),
                      "from_archive": f.get("final_from_archive"), "spearman": f.get("surrogate_mean_spearman_stage1"),
                      "best_seen": min(ho) if ho else None}
    return runs


def load_ours(folder, name):
    runs = {}
    for p in glob.glob(os.path.join(folder, f"{name}_seed*.json")):
        s = json.load(open(p))["summary"]
        seed = int(p.rsplit("seed", 1)[1].split(".")[0])
        runs[seed] = {"heldout": s.get("final_heldout_kl"), "fineweb": s.get("final_ppl_eval_fineweb_edu"),
                      "wikitext2": s.get("final_ppl_eval_wikitext2"), "c4": s.get("final_ppl_eval_c4"),
                      "calib": None, "minutes": s["search_time_s"] / 60, "gens": s.get("generations_completed"),
                      "restarts": s.get("restarts"), "from_archive": s.get("final_choice_from_archive"),
                      "spearman": s.get("surrogate_mean_spearman_stage1"), "best_seen": None}
    return runs


def ms(vals, fmt):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return fmt.format(vals[0])
    return f"{fmt.format(st.mean(vals))} ± {fmt.format(st.stdev(vals))}"


ap = argparse.ArgumentParser()
ap.add_argument("--dr_runs", required=True)
ap.add_argument("--budget", default="45")
ap.add_argument("--ours", default=None)
ap.add_argument("--akash_runs", default=None)
a = ap.parse_args()

groups = {}
for v in ("F", "FD", "FDR", "FR"):
    r = load_fastevo(a.dr_runs, f"fdr_{v}_{a.budget}min")
    if r:
        groups[{"F": "FastEvo", "FD": "FastEvo+surr", "FDR": "FastEvo+DR", "FR": "FastEvo+restarts"}[v]] = r
if a.ours and os.path.isdir(a.ours):
    for name, label in (("A_pop1", "our A"), ("D_pop1_surr", "our D"), ("DR_pop1_surr_restart", "our DR")):
        r = load_ours(a.ours, name)
        if r:
            groups[label] = r
if a.akash_runs and os.path.isdir(a.akash_runs):
    for tag, label in (("akash_base_paper", "Akash base 160g"), ("akash_fast_paper", "Akash fast 160g")):
        r = load_fastevo(a.akash_runs, tag)
        if r:
            groups[label] = r

rows = [("seeds", None, None), ("generations", "gens", "{:.0f}"), ("search time (min)", "minutes", "{:.1f}"),
        ("held-out KL (main)", "heldout", "{:.4f}"), ("best held-out seen", "best_seen", "{:.4f}"),
        ("FineWeb-Edu ppl", "fineweb", "{:.2f}"), ("WikiText-2 ppl", "wikitext2", "{:.2f}"), ("C4 ppl", "c4", "{:.2f}"),
        ("restarts", "restarts", "{:.1f}"), ("final pick from archive", "from_archive", "{:.0%}"),
        ("surrogate Spearman (stage 1)", "spearman", "{:.2f}")]
names = list(groups)
W = 17
print(f"paper setting, Mistral-7B-v0.3, 37.5% of sublayers; new runs: {a.budget}-min budget\n")
print(f"{'':30s}" + "".join(f"{n:>{W}s}" for n in names))
for label, key, fmt in rows:
    cells = []
    for n in names:
        if key is None:
            cells.append(str(len(groups[n])))
        else:
            vals = [(float(x[key]) if isinstance(x[key], bool) else x[key]) for x in groups[n].values() if x.get(key) is not None]
            cells.append(ms(vals, fmt))
    print(f"{label:30s}" + "".join(f"{c:>{W}s}" for c in cells))


def paired(x, y, label):
    seeds = sorted(set(groups[x]) & set(groups[y]))
    print(f"\n{y} vs {x} (paired by seed, {len(seeds)} seeds; negative = {y} better)")
    for key, name in KEYS:
        d = [100 * (groups[y][s][key] / groups[x][s][key] - 1) for s in seeds
             if groups[x][s].get(key) is not None and groups[y][s].get(key) is not None]
        if len(d) < 2:
            continue
        m, sd = st.mean(d), st.stdev(d)
        p = t_pvalue(abs(m / (sd / math.sqrt(len(d)))), len(d) - 1) if sd > 0 else (1.0 if m == 0 else 0.0)
        print(f"  {name:12s} per seed " + " ".join(f"{v:+5.1f}" for v in d)
              + f" | mean {m:+.1f}% | better on {sum(v < 0 for v in d)}/{len(d)} | p = {p:.2f}")


def welch(x, y):
    print(f"\n{y} vs {x} (different code: unpaired, Welch t-test on means; negative = {y} better)")
    for key, name in KEYS:
        A = [r[key] for r in groups[x].values() if r.get(key) is not None]
        B = [r[key] for r in groups[y].values() if r.get(key) is not None]
        if len(A) < 2 or len(B) < 2:
            continue
        ma, mb, va, vb = st.mean(A), st.mean(B), st.variance(A), st.variance(B)
        se = math.sqrt(va / len(A) + vb / len(B))
        df = se ** 4 / ((va / len(A)) ** 2 / (len(A) - 1) + (vb / len(B)) ** 2 / (len(B) - 1)) if se > 0 else 1
        p = t_pvalue(abs((mb - ma) / se), df) if se > 0 else (1.0 if ma == mb else 0.0)
        print(f"  {name:12s} {ma:.4g} -> {mb:.4g} | {100 * (mb / ma - 1):+.1f}% | p = {p:.2f}")


for x, y in (("FastEvo", "FastEvo+surr"), ("FastEvo", "FastEvo+DR"), ("FastEvo+surr", "FastEvo+DR"),
             ("FastEvo", "FastEvo+restarts")):
    if x in groups and y in groups:
        paired(x, y, None)
for x, y in (("our DR", "FastEvo+DR"), ("our A", "FastEvo"), ("Akash base 160g", "FastEvo+DR"), ("Akash fast 160g", "FastEvo")):
    if x in groups and y in groups:
        welch(x, y)
print("\nHeld-out KL: 32K unseen FineWeb-Edu tokens, same set in our and Akash's code. Akash's 160-generation runs "
      "recorded no held-out KL. 'best held-out seen' is the minimum over the run's periodic checks (optimistic).")
