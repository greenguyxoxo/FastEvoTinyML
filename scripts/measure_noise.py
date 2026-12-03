"""
Check 2: is the plateau a measurement-noise limit?

Takes the near-equal configurations a run cycled between (most frequent parents in the
last part of its trajectory, plus the final pick from the log) and measures:

  * "truth":  KL on the FULL calibration set and on held-out data (deterministic)
  * "noise":  KL on R random minibatches of the sizes the search uses (2K and 8K tokens),
              drawn exactly like selection() does, with all configs scored on the SAME
              minibatch each time (paired, as in selection)

For every pair of configs it reports how often one random minibatch ranks them the same
way as the full calibration set ("selection accuracy"). ~50% = the search cannot tell
them apart; the plateau is then a noise limit, not (only) a property of the landscape.

    python scripts/measure_noise.py runs/pop_surrogate_v2_20min/C_pop4_surr_seed0.json
    python scripts/measure_noise.py runs/pop_surrogate_v2_20min/*_seed0.json --repeats 20

Model / data settings are read from the run's JSON, so the data matches the search.
Run on a GPU node (~10-20 min for 6 configs).
"""

import argparse
import itertools
import json
import os
import random
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from evo_drop_search import load_states
from src.data_utils import get_data
from src.model_utils import dummy_initialize, get_attn_layer_name, get_layers, get_mlp_layer_name

VALID = {"none", "attn", "mlp", "attn+mlp"}


def to_state(drop_config):
    return {
        "attn": [c in ("attn", "attn+mlp") for c in drop_config],
        "mlp": [c in ("mlp", "attn+mlp") for c in drop_config],
    }


def final_from_log(log_path, n_blocks):
    """Parse the 'Final configuration:' block that evo_drop_search.py prints."""
    if not os.path.exists(log_path):
        return None
    lines = open(log_path, errors="ignore").read().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == "Final configuration:":
            block = [l.strip() for l in lines[i + 1 : i + 1 + n_blocks]]
            if len(block) == n_blocks and all(b in VALID for b in block):
                return block
    return None


def pick_configs(stats, log_path, last_frac, max_configs):
    traj = stats["trajectory"]
    tail = traj[int(len(traj) * (1 - last_frac)) :]
    counts = Counter(tuple(t["parent"]) for t in tail)
    configs = [list(c) for c, _ in counts.most_common(max_configs)]
    labels = [f"parent x{counts[tuple(c)]}" for c in configs]
    final = stats["summary"].get("final_config") or final_from_log(log_path, len(traj[-1]["parent"]))
    if final is not None:
        if final in configs:
            labels[configs.index(final)] += " (final pick)"
        else:
            configs.append(final)
            labels.append("final pick (archive)")
    return configs, labels


@torch.no_grad()
def kl_sums(model, layers, states, seqs, device):
    """Sum of per-token KL(dense || pruned) and token count, for each state, over seqs.
    Same quantity as src.metrics.compute_kl_div (token-weighted mean, last position excluded)."""
    sums = [0.0] * len(states)
    count = 0
    dense = {"attn": [False] * len(layers), "mlp": [False] * len(layers)}
    for x in seqs:
        x = x.to(device)
        load_states(model, layers, dense, False)
        t = model(x).logits[:, :-1].float()
        n = t.shape[1]
        count += n
        t_logp = t.log_softmax(-1)
        del t
        for k, s in enumerate(states):
            load_states(model, layers, s, False)
            p = model(x).logits[:, :-1].float()
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                sums[k] += F.kl_div(
                    p[:, i:j].log_softmax(-1).reshape(-1, p.shape[-1]),
                    t_logp[:, i:j].reshape(-1, p.shape[-1]),
                    log_target=True,
                    reduction="sum",
                ).item()
            del p
        del t_logp
    return sums, count


def sample_minibatch(data, num_tokens, rng):
    """Identical to the sampling loop in evo_drop_search.selection()."""
    out, ids, used = [], [], 0
    while used < num_tokens:
        i = rng.randint(0, len(data) - 1)
        if i in ids:
            continue
        ids.append(i)
        if used + data[i].shape[1] > num_tokens:
            out.append(data[i][:, : num_tokens - used])
            used = num_tokens
        else:
            out.append(data[i])
            used += data[i].shape[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stats_paths", nargs="+", help="Run JSON(s) written with --stats_path")
    ap.add_argument("--repeats", type=int, default=10, help="Random minibatches per size")
    ap.add_argument("--tokens", type=int, nargs="+", default=None, help="Minibatch sizes (default: the run's --tokens_per_selection)")
    ap.add_argument("--max_configs", type=int, default=6, help="Most frequent recent parents to include per run")
    ap.add_argument("--last_frac", type=float, default=0.5, help="Fraction of the trajectory (from the end) to take parents from")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--neighbors", type=int, default=0,
                    help="Also score N random single-swap neighbours of the first run's final pick (typical move size, for annealing)")
    ap.add_argument("--out", type=str, default=None, help="Output JSON (default: noise_<run>.json next to the first input)")
    a = ap.parse_args()

    runs = [(p, json.load(open(p))) for p in a.stats_paths]
    args0 = runs[0][1]["args"]
    if args0.get("drop_two_consecutive"):
        sys.exit("drop_two_consecutive runs are not supported by this script")

    # Configs: union over runs (comparing runs' plateaus with each other is informative too)
    configs, labels = [], []
    for path, stats in runs:
        name = os.path.basename(path).replace(".json", "")
        cs, ls = pick_configs(stats, path.replace(".json", ".log"), a.last_frac, a.max_configs)
        for c, l in zip(cs, ls):
            if c not in configs:
                configs.append(c)
                labels.append(f"{name}: {l}")
    # Random single-swap neighbours of the first run's final pick: one attn or mlp sublayer swapped in/out
    n_base = len(configs)
    if a.neighbors > 0:
        base_final = runs[0][1]["summary"].get("final_config")
        if base_final is None:
            sys.exit("--neighbors needs a run JSON with summary.final_config (runs from the v3 code)")
        base = to_state(base_final)
        rng_n = random.Random(a.seed + 1)
        made = 0
        while made < a.neighbors:
            t = rng_n.choice(["attn", "mlp"])
            on = [i for i in range(len(base[t])) if not base[t][i]]
            off = [i for i in range(len(base[t])) if base[t][i]]
            nb = {"attn": list(base["attn"]), "mlp": list(base["mlp"])}
            i_add, i_rem = rng_n.choice(on), rng_n.choice(off)
            nb[t][i_add], nb[t][i_rem] = True, False
            cfg = [("attn+mlp" if x and y else "attn" if x else "mlp" if y else "none") for x, y in zip(nb["attn"], nb["mlp"])]
            if cfg in configs:
                continue
            configs.append(cfg)
            labels.append(f"neighbour of final pick: {t} remove block {i_add}, restore block {i_rem}")
            made += 1
    states = [to_state(c) for c in configs]
    print(f"{len(configs)} configurations to compare:")
    for k, l in enumerate(labels):
        print(f"  [{k}] {l}")

    # Model + data exactly as in the run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args0["model_name_or_path"], device_map="auto", low_cpu_mem_usage=True,
        torch_dtype=getattr(torch, args0["dtype"]), attn_implementation=args0["attn_implementation"],
    ).eval()
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(args0.get("tokenizer_name") or args0["model_name_or_path"], use_fast=args0["use_fast_tokenizer"])
    seq_len = args0["calibration_sequence_length"]
    calib = get_data(args0["calibration_data"], args0["calibration_tokens"], seq_len, tok, train=True)
    heldout = None
    if args0.get("heldout_tokens", 0):
        heldout = get_data(args0["calibration_data"], args0["heldout_tokens"], seq_len, tok, train=False)
    layers = get_layers(model)
    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))

    # Truth
    print("Scoring on the full calibration set...")
    s, n = kl_sums(model, layers, states, calib, device)
    full = [x / n for x in s]
    held = [None] * len(states)
    if heldout is not None:
        print("Scoring on held-out data...")
        s, n = kl_sums(model, layers, states, heldout, device)
        held = [x / n for x in s]

    # Noise: R paired minibatches per size
    sizes = a.tokens or args0["tokens_per_selection"]
    rng = random.Random(a.seed)
    mb = {}
    for size in sizes:
        mb[size] = []
        for r in range(a.repeats):
            batch = sample_minibatch(calib, size, rng)
            s, n = kl_sums(model, layers, states, batch, device)
            mb[size].append([x / n for x in s])
            print(f"  {size} tokens, minibatch {r + 1}/{a.repeats}")

    # ---------------- report ----------------
    order = sorted(range(len(states)), key=lambda k: full[k])
    print("\nPer configuration (sorted by full-calibration KL):")
    hdr = f"{'':4s}{'full calib KL':>15s}{'held-out KL':>13s}" + "".join(f"{f'{sz} tok: mean ± sd':>24s}" for sz in sizes)
    print(hdr)
    for k in order:
        row = f"[{k}] {full[k]:15.4f}{(held[k] if held[k] is not None else float('nan')):13.4f}"
        for sz in sizes:
            v = [rep[k] for rep in mb[sz]]
            row += f"{st.mean(v):>15.4f} ± {st.stdev(v):.4f}"
        print(row)

    pairs = []
    for i, j in itertools.combinations(range(len(states)), 2):
        gap = full[j] - full[i]  # >0: i truly better (on full calibration set)
        rec = {"i": i, "j": j, "true_gap": gap, "true_gap_rel": gap / min(full[i], full[j]),
               "heldout_agrees": None if held[i] is None else ((held[j] - held[i]) * gap > 0)}
        for sz in sizes:
            d = [rep[j] - rep[i] for rep in mb[sz]]
            rec[f"{sz}_diff_sd"] = st.stdev(d)
            rec[f"{sz}_snr"] = abs(gap) / st.stdev(d) if st.stdev(d) > 0 else float("inf")
            rec[f"{sz}_accuracy"] = sum((x > 0) == (gap > 0) for x in d) / len(d)
        pairs.append(rec)

    print("\nPairs: can one minibatch tell them apart? (accuracy 50% = coin flip, 100% = always right)")
    print(f"{'pair':>8s}{'true gap':>12s}{'held-out agrees':>17s}" + "".join(f"{f'{sz}: acc  (gap/noise)':>24s}" for sz in sizes))
    for p in sorted(pairs, key=lambda p: abs(p["true_gap"])):
        row = f"{p['i']:>3d} vs {p['j']:<2d}{100 * abs(p['true_gap_rel']):>11.2f}%{str(p['heldout_agrees']):>17s}"
        for sz in sizes:
            row += f"{100 * p[f'{sz}_accuracy']:>13.0f}%  ({p[f'{sz}_snr']:.2f})"
        print(row)

    print("\nSummary")
    for sz in sizes:
        accs = [p[f"{sz}_accuracy"] for p in pairs]
        hard = [p for p in pairs if p[f"{sz}_accuracy"] < 0.8]
        print(f"  {sz}-token minibatch: median pairwise accuracy {100 * st.median(accs):.0f}%; "
              f"{len(hard)}/{len(pairs)} pairs ranked correctly less than 80% of the time")
    if a.neighbors > 0:
        f0 = next(k for k, l in enumerate(labels) if "final pick" in l and not l.startswith("neighbour"))
        nbs = [k for k, l in enumerate(labels) if l.startswith("neighbour")]
        deltas = [full[k] - full[f0] for k in nbs]
        print(f"\n  Single-swap moves from the final pick ([{f0}], full-calibration KL {full[f0]:.4f}):")
        print(f"    true change in KL: median {st.median(deltas):+.4f}, range {min(deltas):+.4f} to {max(deltas):+.4f}; "
              f"{sum(d < 0 for d in deltas)}/{len(deltas)} neighbours are better")
        for sz in sizes:
            sds = [p[f"{sz}_diff_sd"] for p in pairs if {p["i"], p["j"]} & {f0} and ({p["i"], p["j"]} - {f0}) <= set(nbs)]
            print(f"    noise of one {sz}-token comparison (sd of the measured difference): median {st.median(sds):.4f}")
        print("    For annealing: a temperature well below that noise sd makes acceptance mostly noise-driven;")
        print("    compare it with the typical true change above to set the starting temperature.")
    if held[0] is not None:
        agree = sum(bool(p["heldout_agrees"]) for p in pairs)
        print(f"  Held-out KL agrees with full-calibration ranking on {agree}/{len(pairs)} pairs")
    print("  Reading: if most near-equal pairs sit near 50-70% at the stage-2 size, the search cannot resolve them,")
    print("  so the plateau is (at least partly) a noise limit; more stage-2 tokens would sharpen it.")
    print("  If accuracy is high but the plateau persists, the configs truly are near-equal or locally optimal.")

    out = a.out or os.path.join(os.path.dirname(a.stats_paths[0]), "noise_" + os.path.basename(a.stats_paths[0]))
    json.dump({"configs": configs, "labels": labels, "n_run_configs": n_base, "full_calib_kl": full, "heldout_kl": held,
               "minibatch_kl": {str(k): v for k, v in mb.items()}, "pairs": pairs, "seed": a.seed}, open(out, "w"), indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
