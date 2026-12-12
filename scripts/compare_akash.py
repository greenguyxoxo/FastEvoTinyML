"""
Base EvoPress vs Akash's FastEvo, paired by seed (both runs of a seed ran on the same GPU).

    python scripts/compare_akash.py ~/fastevo-akash/runs [--sparsity 0.375] [--model Mistral-7B-v0.3]

Reads runs/akash_{base,fast}_{setting}/<model>/sparsity_<s>/seed_<k>/log.jsonl ('final' record).
Per setting: per-seed search time and test perplexities, then paired speedup and quality differences.
"""
import argparse, glob, json, math, os
import numpy as np

DATASETS = ["fineweb_edu", "wikitext2", "c4"]


def final(path):
    for line in open(path):
        r = json.loads(line)
        if r.get("event") == "final":
            return r
    return None


def ttest_p(d):
    d = np.asarray(d, float)
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan")
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return t_pvalue(abs(t), len(d) - 1)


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



def short(cfg):
    return "".join({"none": ".", "attn": "a", "mlp": "m", "attn+mlp": "X"}[c] for c in cfg)


def sublayers(cfg):
    return {(i, s) for i, c in enumerate(cfg) for s in ("attn", "mlp") if s in c}


ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("--sparsity", default="0.375")
ap.add_argument("--model", default="Mistral-7B-v0.3")
a = ap.parse_args()

settings = sorted({os.path.basename(p).split("_", 2)[2] for p in glob.glob(os.path.join(a.runs, "akash_*_*"))})
if not settings:
    raise SystemExit(f"no akash_* runs in {a.runs}")
for st in settings:
    res = {}
    for m in ("base", "fast"):
        for p in glob.glob(os.path.join(a.runs, f"akash_{m}_{st}", a.model, f"sparsity_{a.sparsity}", "seed_*", "log.jsonl")):
            f = final(p)
            if f:
                seed = int(p.split("seed_")[1].split("/")[0])
                gpu_file = os.path.join(os.path.dirname(p), "gpu.txt")
                f["_gpu"] = open(gpu_file).read().strip() if os.path.exists(gpu_file) else "?"
                res[(m, seed)] = f
    seeds = sorted({s for (_, s) in res})
    print(f"\n#################### setting: {st}  (sparsity {a.sparsity}, {a.model}) ####################")
    print(f"{'method':6s} {'seed':>4s} {'search min':>10s} " + " ".join(f"{d:>11s}" for d in DATASETS)
          + f" {'calib ppl':>9s}  config (block 0 first)                 gpu")
    for s in seeds:
        for m in ("base", "fast"):
            f = res.get((m, s))
            if not f:
                print(f"{m:6s} {s:4d}   (missing)")
                continue
            ppl = " ".join(f"{f.get('ppl_eval/' + d, float('nan')):11.2f}" for d in DATASETS)
            print(f"{m:6s} {s:4d} {f['search_time_s'] / 60:10.1f} {ppl} {f.get('full_train_ppl', float('nan')):9.2f}  "
                  f"{short(f['parent'])}  {f['_gpu']}")
    pairs = [s for s in seeds if ("base", s) in res and ("fast", s) in res]
    if not pairs:
        print("no complete seed pairs yet")
        continue
    B = [res[("base", s)] for s in pairs]
    F = [res[("fast", s)] for s in pairs]
    sp = [b["search_time_s"] / f["search_time_s"] for b, f in zip(B, F)]
    print(f"\npaired over {len(pairs)} seeds (fast vs base; perplexity change: negative = FastEvo better)")
    print(f"  search time      base {np.mean([b['search_time_s'] for b in B]) / 60:5.1f} min   "
          f"fast {np.mean([f['search_time_s'] for f in F]) / 60:5.1f} min   speedup {np.mean(sp):.2f}x "
          f"(range {min(sp):.2f}-{max(sp):.2f})")
    for key, label in [(f"ppl_eval/{d}", d) for d in DATASETS] + [("full_train_ppl", "calibration")]:
        d = [100 * (f[key] / b[key] - 1) for b, f in zip(B, F) if key in b and key in f]
        if d:
            wins = sum(x < 0 for x in d)
            print(f"  {label:12s} per seed " + " ".join(f"{x:+5.1f}" for x in d)
                  + f" | mean {np.mean(d):+.1f}% | FastEvo better on {wins}/{len(d)} | paired t p = {ttest_p(d):.2f}")
    diff = [len(sublayers(b["parent"]) ^ sublayers(f["parent"])) // 2 for b, f in zip(B, F)]
    same = sum(x == 0 for x in diff)
    print(f"  final configs    identical on {same}/{len(pairs)} seeds; otherwise differ in "
          f"{', '.join(str(x) for x in diff)} swapped sublayers (base vs fast, per seed)")
    gpus = sorted({f["_gpu"] for f in B + F})
    print(f"  GPUs used: {', '.join(gpus)}  (each seed's pair ran on one GPU)")
print("\nconfig legend: . kept, a attention dropped, m MLP dropped, X both dropped")
