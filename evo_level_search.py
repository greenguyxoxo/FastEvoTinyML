"""
EvoPress search over per-layer compression LEVELS (quantization bit-widths or sparsity levels),
with the FastEvo additions developed for depth pruning:

  prefix caching (exact) · online surrogate pre-screen · restarts on stall · simulated annealing
  · periodic archive + final pick on the full calibration set · held-out KL · compute/time budgets

It reads a database made by quant.py (files <layer>/<bits>.pth) or prune.py (files <layer>/<level>.pth)
and keeps the original EvoPress move: one layer one level down, another one level up, within a group
(quantization: groups of same-size layers so the average bit-width is unchanged; sparsity: one group,
because every level step changes the same absolute number of weights).

Single parent (population 1) throughout: the depth experiments showed 4 parents did not help.
Weight loading and model computation are timed separately and reported in the summary.
"""

import argparse
import copy
import json
import math
import os
import random
import time
from collections import OrderedDict

import numpy as np
import torch
from tqdm import trange
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common_utils import fix_seed
from src.data_utils import get_data
from src.metrics import compute_kl_div, compute_perplexity
from src.model_utils import get_layers, group_layers, layer_order_fn
from src.prefix_cache import PrefixCacheStats, cached_fitnesses
from src.surrogate import OnlineSurrogate, spearman
from src.grad_surrogate import GradientSurrogate


# --------------------------------------------------------------------------- #
# Search space
# --------------------------------------------------------------------------- #
class LevelSpace:
    def __init__(self, model, weights_path, space, target_level, group_rule):
        names = [n for n in os.listdir(weights_path) if os.path.isdir(os.path.join(weights_path, n))]
        self.names = sorted(names, key=layer_order_fn)
        self.n = len(self.names)
        self.block_of = [int(n.split(".")[2]) for n in self.names]
        self.num_blocks = len(get_layers(model))
        self.levels = []
        for n in self.names:
            lv = sorted(int(f[:-4]) for f in os.listdir(os.path.join(weights_path, n)) if f.endswith(".pth") and f[:-4].lstrip("-").isdigit())
            self.levels.append(set(lv))
        self.numel = [model.get_submodule(n).weight.numel() for n in self.names]
        idx_of = {n: i for i, n in enumerate(self.names)}
        rule = group_rule if group_rule else ("size" if space == "quant" else "none")
        self.groups = [[idx_of[n] for n in g] for g in group_layers(model, self.names, rule)]
        self.uniform = [target_level] * self.n
        missing = [self.names[i] for i in range(self.n) if target_level not in self.levels[i]]
        if missing:
            raise ValueError(f"Level {target_level} missing for {len(missing)} layers, e.g. {missing[:3]}")

    def swap(self, cfg):
        """One original-EvoPress move: in a random group (weighted by size), one layer down a level, another up."""
        g = random.choices(self.groups, weights=[len(x) for x in self.groups])[0]
        decr = [i for i in g if cfg[i] - 1 in self.levels[i]]
        incr = [i for i in g if cfg[i] + 1 in self.levels[i]]
        if not decr or not incr:
            return
        i, j = random.choice(decr), random.choice(incr)
        if i == j:
            return
        cfg[i] -= 1
        cfg[j] += 1

    def mutate(self, cfg):
        child = list(cfg)
        for _ in range(min(random.randint(1, 3), random.randint(1, 3))):
            self.swap(child)
        return child

    def random_config(self, swaps):
        cfg = list(self.uniform)
        for _ in range(swaps):
            self.swap(cfg)
        return cfg

    def first_diff(self, c, r):
        for i in range(self.n):
            if c[i] != r[i]:
                return self.block_of[i]
        return self.num_blocks

    def mean_level(self, cfg):
        return sum(l * w for l, w in zip(cfg, self.numel)) / sum(self.numel)


def level_features(cfg):
    return np.asarray(cfg, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Weight loading with an LRU cache in CPU memory, timed
# --------------------------------------------------------------------------- #
class WeightLoader:
    def __init__(self, model, space, weights_path, cache_gb):
        self.model, self.space, self.path = model, space, weights_path
        self.modules = [model.get_submodule(n) for n in space.names]
        self.state = [None] * space.n  # None = original (dense) weights
        self.cache = OrderedDict()
        self.cache_bytes, self.cache_limit = 0, int(cache_gb * 1e9)
        self.load_time = 0.0
        self.disk_bytes = 0
        self.hits = self.misses = 0

    def _get(self, i, level):
        key = (i, level)
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        t = torch.load(os.path.join(self.path, self.space.names[i], f"{level}.pth"), map_location="cpu")
        t = t.to(self.modules[i].weight.dtype)
        nbytes = t.numel() * t.element_size()
        self.disk_bytes += nbytes
        if self.cache_limit > 0:
            self.cache[key] = t
            self.cache_bytes += nbytes
            while self.cache_bytes > self.cache_limit and self.cache:
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= old.numel() * old.element_size()
        return t

    @torch.no_grad()
    def load(self, cfg):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i, level in enumerate(cfg):
            if self.state[i] != level:
                w = self._get(i, level)
                self.modules[i].weight.data.copy_(w)
                self.state[i] = level
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.load_time += time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# Selection (same minibatch sampling as evo_drop_search.selection)
# --------------------------------------------------------------------------- #
def sample_minibatch(calibration_data, target_logits, num_tokens):
    mb, tl, ids, used = [], [], [], 0
    while used < num_tokens:
        i = random.randint(0, len(calibration_data) - 1)
        if i in ids:
            continue
        ids.append(i)
        if used + calibration_data[i].shape[1] > num_tokens:
            mb.append(calibration_data[i][:, : num_tokens - used])
            tl.append(target_logits[i][:, : num_tokens - used])
            used = num_tokens
        else:
            mb.append(calibration_data[i])
            tl.append(target_logits[i])
            used += calibration_data[i].shape[1]
    return mb, tl


def selection(model, layers, loader, space, candidates, num_survive, calibration_data, target_logits, num_tokens,
              reference=None, prefix_cache=False, stats=None, stage_tag="", record=None):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    mb, tl = sample_minibatch(calibration_data, target_logits, num_tokens)
    if prefix_cache and reference is not None:
        fitnesses = cached_fitnesses(
            model=model, layers=layers, candidates=candidates, reference=reference, minibatch=mb,
            target_logits_minibatch=tl, fitness_fn="kl", invert_fitness=False, drop_two_consecutive=False,
            load_states_fn=lambda m, l, c, d: loader.load(c), stats=stats, stage_tag=stage_tag,
            first_diff_fn=space.first_diff,
        )
    else:
        fitnesses = []
        for c in candidates:
            loader.load(c)
            fitnesses.append(compute_kl_div(model, mb, tl))
        if stats is not None:
            n = len(layers) * len(mb) * len(candidates)
            stats.layer_forwards_executed += n
            stats.layer_forwards_baseline += n
            stats.candidates_evaluated += len(candidates)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if stats is not None:
        stats.selection_time_s += time.perf_counter() - t0
    if record is not None:
        record.append((list(candidates), list(fitnesses), num_tokens))
    best = np.argsort(fitnesses)[:num_survive]
    return [candidates[i] for i in best], [fitnesses[i] for i in best]


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--space", choices=["quant", "sparse"], required=True)
    p.add_argument("--weights_path", type=str, required=True, help="Database folder (one subfolder per layer)")
    p.add_argument("--target_level", type=int, default=None, help="quant: target bits (default 3); sparse: 0")
    p.add_argument("--group_rule", choices=["size", "name", "none"], default=None)
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--tokenizer_name", type=str, default=None)
    p.add_argument("--use_fast_tokenizer", action="store_true")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--attn_implementation", default="sdpa")
    p.add_argument("--calibration_data", default="fineweb_edu")
    p.add_argument("--calibration_tokens", type=int, default=131072)
    p.add_argument("--calibration_sequence_length", type=int, default=2048)
    p.add_argument("--heldout_tokens", type=int, default=32768)
    p.add_argument("--heldout_every", type=int, default=10)
    p.add_argument("--eval_datasets", nargs="+", default=["wikitext2", "c4"])
    p.add_argument("--eval_tokens", type=int, default=524288)
    p.add_argument("--eval_sequence_length", type=int, default=2048)
    p.add_argument("--offspring", type=int, default=32)
    p.add_argument("--survivors_per_selection", type=int, nargs="+", default=[2, 1])
    p.add_argument("--tokens_per_selection", type=int, nargs="+", default=[2048, 8192])
    p.add_argument("--initially_generated", type=int, default=64, help="Random configs per fresh restart")
    p.add_argument("--initial_tokens", type=int, default=2048)
    p.add_argument("--random_swaps", type=int, default=None, help="Swaps from uniform to build a random config (default: number of layers / 4)")
    p.add_argument("--generations", type=int, default=100000)
    p.add_argument("--forward_budget", type=int, default=None)
    p.add_argument("--time_budget_min", type=float, default=None)
    p.add_argument("--prefix_cache", action="store_true")
    p.add_argument("--weight_cache_gb", type=float, default=24.0, help="CPU memory for recently used layer versions (0 = off)")
    p.add_argument("--surrogate", action="store_true")
    p.add_argument("--surrogate_pool", type=int, default=128)
    p.add_argument("--surrogate_explore", type=float, default=0.15)
    p.add_argument("--surrogate_alpha", type=float, default=1.0)
    p.add_argument("--surrogate_min_samples", type=int, default=64)
    p.add_argument("--surrogate_type", choices=["ridge", "grad"], default="ridge",
                   help="ridge: regression on measured scores; grad: first-order prediction from one gradient pass at the parent")
    p.add_argument("--grad_tokens", type=int, default=4096, help="grad surrogate: calibration tokens per gradient refresh")
    p.add_argument("--grad_refresh_every", type=int, default=10, help="grad surrogate: generations between refreshes")
    p.add_argument("--grad_mode", choices=["first", "prior", "regression"], default="regression",
                   help="grad surrogate predictor (scripts/check_grad_surrogate.py picks it on the real model)")
    p.add_argument("--restart_patience", type=int, default=0, help="Fresh restart when the fixed-slice score has not improved for this many generations (0 = off)")
    p.add_argument("--anneal", action="store_true")
    p.add_argument("--anneal_p0", type=float, default=0.3, help="Start: probability of accepting a typical worse move")
    p.add_argument("--anneal_p1", type=float, default=0.02, help="End: probability of accepting a typical worse move")
    p.add_argument("--anneal_cool_frac", type=float, default=0.6)
    p.add_argument("--anneal_window", type=int, default=30, help="Recent worse moves used to estimate the typical move size")
    p.add_argument("--archive_every", type=int, default=10)
    p.add_argument("--progress_tokens", type=int, default=16384)
    p.add_argument("--final_top", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats_path", type=str, default=None)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    assert len(args.survivors_per_selection) == len(args.tokens_per_selection) and args.survivors_per_selection[-1] == 1
    if args.target_level is None:
        args.target_level = 3 if args.space == "quant" else 0
    fix_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype) if args.dtype != "auto" else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, device_map="auto" if device == "cuda" else None, low_cpu_mem_usage=True,
        torch_dtype=dtype, attn_implementation=args.attn_implementation,
    ).eval()
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path, use_fast=args.use_fast_tokenizer)
    layers = get_layers(model)

    space = LevelSpace(model, args.weights_path, args.space, args.target_level, args.group_rule)
    if args.random_swaps is None:
        args.random_swaps = max(1, space.n // 4)
    print(f"{args.space}: {space.n} layers in {len(space.groups)} group(s), {space.num_blocks} blocks, target level {args.target_level}")

    # Data and dense targets (computed before any compressed weight is loaded)
    seq = args.calibration_sequence_length
    calibration_data = get_data(args.calibration_data, args.calibration_tokens, seq, tokenizer, train=True)
    heldout_data = get_data(args.calibration_data, args.heldout_tokens, seq, tokenizer, train=False) if args.heldout_tokens else None
    eval_sets = [get_data(name, args.eval_tokens, args.eval_sequence_length, tokenizer, train=False) for name in args.eval_datasets]
    with torch.no_grad():
        target_logits = [model(x.to(device)).logits.cpu() for x in calibration_data]
        heldout_targets = [model(x.to(device)).logits.cpu() for x in heldout_data] if heldout_data else None

    loader = WeightLoader(model, space, args.weights_path, args.weight_cache_gb)

    _rng = random.Random(12345)
    progress_data, progress_targets, used = [], [], 0
    for i in _rng.sample(range(len(calibration_data)), len(calibration_data)):
        if used >= args.progress_tokens:
            break
        x = calibration_data[i][:, : args.progress_tokens - used]
        progress_data.append(x)
        progress_targets.append(target_logits[i][:, : x.shape[1]])
        used += x.shape[1]

    def kl_on(cfg, data, targets):
        loader.load(cfg)
        return compute_kl_div(model, data, targets)

    stats = PrefixCacheStats()
    if args.surrogate and args.surrogate_type == "grad":
        surrogate = GradientSurrogate(model, space, loader, calibration_data, target_logits,
                                      grad_tokens=args.grad_tokens, refresh_every=args.grad_refresh_every,
                                      mode=args.grad_mode)
    else:
        surrogate = OnlineSurrogate(alpha=args.surrogate_alpha, min_samples=args.surrogate_min_samples, features_fn=level_features)
    use_grad = args.surrogate and args.surrogate_type == "grad"
    surrogate_time = progress_time = heldout_time = 0.0
    sur_totals = {"explore_eval": 0, "explore_surv": 0, "exploit_eval": 0, "exploit_surv": 0, "spearman": []}
    anneal_totals = {"proposals": 0, "accepted_better": 0, "accepted_worse": 0, "rejected": 0}
    worse_deltas = []
    archive, archive_scores, restarts, trajectory = [], {}, [], []
    ep_best, ep_best_gen = float("inf"), 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    wall0 = time.perf_counter()

    def search_time():
        return stats.selection_time_s + surrogate_time + progress_time

    def fresh_population():
        cands = []
        while len(cands) < args.initially_generated:
            c = space.random_config(args.random_swaps)
            if c not in cands:
                cands.append(c)
        rec = []
        pop, fits = selection(model, layers, loader, space, cands, 1, calibration_data, target_logits,
                              args.initial_tokens, stats=stats, record=rec)
        if not use_grad:
            for c, f, _ in rec:
                surrogate.add_batch(c, f)
        return pop[0], fits[0]

    # Start: the uniform configuration, as original EvoPress does for an integer target
    parent, parent_fit = list(space.uniform), float("nan")

    for gen_id in range(args.generations):
        # ---- offspring (surrogate pre-screen from a larger pool)
        pool_size = max(args.surrogate_pool, args.offspring) if args.surrogate else args.offspring
        pool, tries = [], 0
        while len(pool) < pool_size and tries < pool_size * 50:
            tries += 1
            c = space.mutate(parent)
            if c != parent and c not in pool:
                pool.append(c)
        sur_info, flags, preds = {"active": False}, [False] * len(pool), None
        if use_grad and surrogate.needs_refresh(gen_id):
            # stored measurements keep the features they had when measured; the coefficients (how much the
            # first-order and curvature terms are worth) carry over to the new anchor
            nseq, dt = surrogate.refresh(parent, gen_id)
            surrogate_time += dt
            # charge forward + backward (~2 forwards) of every block for every sequence to the budget
            stats.layer_forwards_executed += 3 * len(layers) * nseq
            print(f"[grad-surrogate] gen {gen_id + 1}: refreshed from {nseq} sequences in {dt:.1f}s")
        if args.surrogate:
            t = time.perf_counter()
            offspring, flags, preds, sur_info = surrogate.screen(pool, args.offspring, args.surrogate_explore)
            surrogate_time += time.perf_counter() - t
        else:
            offspring = pool[: args.offspring]
        screened = list(offspring)

        # ---- staged selection, parent joins the last stage
        gen_record, cands = [], list(offspring)
        nst = len(args.survivors_per_selection)
        for sid, (keep, ntok) in enumerate(zip(args.survivors_per_selection, args.tokens_per_selection)):
            if sid == nst - 1 and parent not in cands:
                cands.append(parent)
            cands, fits = selection(model, layers, loader, space, cands, keep, calibration_data, target_logits, ntok,
                                    reference=[parent], prefix_cache=args.prefix_cache, stats=stats,
                                    stage_tag=f"gen {gen_id + 1} stage {sid + 1}", record=gen_record)
        new_parent, new_fit = cands[0], fits[0]

        # ---- annealing: Metropolis step between the best offspring and the parent of the last stage
        anneal_info = None
        if args.anneal:
            fc, ff, _ = gen_record[-1]
            p_idx = fc.index(parent)
            others = [i for i in range(len(fc)) if i != p_idx]
            if others:
                b = min(others, key=lambda i: ff[i])
                delta = ff[b] - ff[p_idx]
                if args.forward_budget:
                    frac = stats.layer_forwards_executed / (args.forward_budget * args.anneal_cool_frac)
                elif args.time_budget_min:
                    frac = search_time() / (60 * args.time_budget_min * args.anneal_cool_frac)
                else:
                    frac = (gen_id + 1) / (args.generations * args.anneal_cool_frac)
                p_acc = args.anneal_p0 * (args.anneal_p1 / args.anneal_p0) ** min(1.0, frac)
                anneal_totals["proposals"] += 1
                if delta < 0:
                    outcome = "better"
                    new_parent, new_fit = fc[b], ff[b]
                    T = None
                else:
                    worse_deltas.append(delta)
                    typical = float(np.median(worse_deltas[-args.anneal_window:]))
                    T = typical / math.log(1 / p_acc) if typical > 0 else 1e-12
                    if random.random() < math.exp(-delta / T):
                        outcome = "worse"
                        new_parent, new_fit = fc[b], ff[b]
                    else:
                        outcome = "rejected"
                        new_parent, new_fit = parent, ff[p_idx]
                anneal_totals[{"better": "accepted_better", "worse": "accepted_worse", "rejected": "rejected"}[outcome]] += 1
                anneal_info = {"T": T, "p_accept_typical": p_acc, "delta": delta, "outcome": outcome}
                if outcome == "worse":
                    print(f"[anneal] gen {gen_id + 1}: accepted a worse move (delta=+{delta:.4f}, T={T:.4f})")

        # ---- surrogate diagnostics + learning
        gen_sur = {"active": sur_info["active"]}
        if sur_info["active"]:
            c1, f1, _ = gen_record[0]
            surv1 = gen_record[1][0] if nst > 1 else [new_parent]
            fit_of = {str(c): f for c, f in zip(c1, f1)}
            rho = spearman(list(preds), [fit_of[str(c)] for c in screened])
            ex = [c for c, e in zip(screened, flags) if e]
            ep = [c for c, e in zip(screened, flags) if not e]
            sur_totals["explore_eval"] += len(ex)
            sur_totals["explore_surv"] += sum(c in surv1 for c in ex)
            sur_totals["exploit_eval"] += len(ep)
            sur_totals["exploit_surv"] += sum(c in surv1 for c in ep)
            if rho == rho:
                sur_totals["spearman"].append(rho)
            gen_sur["spearman_stage1"] = rho
            if "mode" in sur_info:
                gen_sur["mode"] = sur_info["mode"]
        for c, f, _ in gen_record:
            surrogate.add_batch(c, f)
        if args.surrogate:
            t = time.perf_counter()
            surrogate.fit()
            surrogate_time += time.perf_counter() - t

        parent, parent_fit = new_parent, new_fit
        trajectory.append({
            "generation": gen_id + 1, "parent": list(parent), "train_fitness": float(parent_fit),
            "block_forwards": stats.layer_forwards_executed, "cumulative_search_time_s": search_time(),
            "population_diversity": 0.0, "surrogate": gen_sur, "anneal": anneal_info,
            "mean_level": space.mean_level(parent),
        })

        # ---- held-out KL (measurement only)
        if heldout_data and ((gen_id + 1) % args.heldout_every == 0 or gen_id == 0):
            t = time.perf_counter()
            trajectory[-1]["heldout_kl"] = kl_on(parent, heldout_data, heldout_targets)
            heldout_time += time.perf_counter() - t
            print(f"[heldout] gen {gen_id + 1}: held-out KL of parent = {trajectory[-1]['heldout_kl']:.4f}")

        # ---- archive + stall detection on the fixed calibration slice
        checked = False
        if args.archive_every > 0 and (gen_id + 1) % args.archive_every == 0:
            t = time.perf_counter()
            score = kl_on(parent, progress_data, progress_targets)
            progress_time += time.perf_counter() - t
            checked = True
            if str(parent) not in archive_scores:
                archive.append(list(parent))
            archive_scores[str(parent)] = score
            trajectory[-1]["progress_score"] = score
            if score < ep_best * (1 - 1e-4):
                ep_best, ep_best_gen = score, gen_id + 1
        if args.restart_patience > 0 and checked and (gen_id + 1 - ep_best_gen) >= args.restart_patience:
            parent, parent_fit = fresh_population()
            if use_grad:
                surrogate.last_refresh_gen = None  # new region: refresh before the next screen
            elif args.surrogate:
                surrogate.fit()
            restarts.append(gen_id + 1)
            trajectory[-1]["restart"] = True
            ep_best, ep_best_gen = float("inf"), gen_id + 1
            print(f"[restart] gen {gen_id + 1}: no improvement on the fixed slice for {args.restart_patience} generations -> fresh start")

        print(f"gen {gen_id + 1}: fitness {parent_fit:.4f}, mean level {space.mean_level(parent):.3f}, "
              f"forwards {stats.layer_forwards_executed}, load {loader.load_time:.0f}s / select {stats.selection_time_s:.0f}s")

        if args.forward_budget is not None and stats.layer_forwards_executed >= args.forward_budget:
            print(f"Forward budget of {args.forward_budget} reached after {gen_id + 1} generations.")
            break
        if args.time_budget_min is not None and search_time() >= 60 * args.time_budget_min:
            print(f"Time budget of {args.time_budget_min} min reached after {gen_id + 1} generations.")
            break

    # ---- final pick: best archived (by fixed-slice score) + current parent, on the full calibration set
    t = time.perf_counter()
    shortlist = sorted(archive, key=lambda c: archive_scores.get(str(c), float("inf")))[: args.final_top]
    finals = []
    for c in shortlist + [parent]:
        if c not in finals:
            finals.append(c)
    calib_kls = [kl_on(c, calibration_data, target_logits) for c in finals] if len(finals) > 1 else [None]
    best_idx = int(np.argmin(calib_kls)) if len(finals) > 1 else 0
    best = finals[best_idx]
    final_selection_time = time.perf_counter() - t

    loader.load(best)
    summary = {
        "space": args.space,
        "generations_completed": len(trajectory),
        "population_size": 1,
        "surrogate": args.surrogate,
        "prefix_cache": args.prefix_cache,
        "anneal": args.anneal,
        "search_time_s": search_time(),
        "search_wall_time_s": time.perf_counter() - wall0,
        "selection_time_s": stats.selection_time_s,
        "weight_load_time_s": loader.load_time,
        "model_compute_time_s": stats.selection_time_s - loader.load_time,
        "disk_GB_read": loader.disk_bytes / 1e9,
        "weight_cache_hit_rate": loader.hits / max(1, loader.hits + loader.misses),
        **stats.summary(),
        "forward_budget": args.forward_budget,
        "restarts": len(restarts),
        "restart_generations": restarts,
        "final_candidates": len(finals),
        "final_choice_from_archive": best_idx < len(shortlist),
        "final_config": best,
        "final_mean_level": space.mean_level(best),
        "archive_configs": shortlist,
        "final_selection_time_s": final_selection_time,
        "heldout_eval_time_s": heldout_time,
        "mean_population_diversity": 0.0,
        "peak_gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
    }
    if args.surrogate:
        summary.update({
            "surrogate_time_s": surrogate_time,
            "surrogate_mean_spearman_stage1": float(np.mean(sur_totals["spearman"])) if sur_totals["spearman"] else None,
            "surrogate_false_rejection_rate": sur_totals["explore_surv"] / max(1, sur_totals["explore_eval"]),
            "surrogate_exploit_survival_rate": sur_totals["exploit_surv"] / max(1, sur_totals["exploit_eval"]),
            "surrogate_type": args.surrogate_type,
        })
        if use_grad:
            summary.update({"grad_refreshes": surrogate.refreshes, "grad_refresh_time_s": surrogate.refresh_time,
                            "grad_sequences_used": surrogate.sequences_used, "grad_regression_fits": surrogate.fits,
                            "grad_last_coefficients": None if surrogate.w is None else [float(x) for x in surrogate.w],
                            "grad_feature_names": ["first_order"] + [f"curv_{t}" for t in surrogate.kinds],
                            "grad_lambda_fallbacks_last": surrogate.lambda_fallbacks, "grad_mode": args.grad_mode})
        else:
            summary["surrogate_samples"] = surrogate.n_samples
    if args.anneal:
        summary.update({f"anneal_{k}": v for k, v in anneal_totals.items()})
        summary["anneal_median_worse_delta"] = float(np.median(worse_deltas)) if worse_deltas else None

    print("Final configuration (level per layer):")
    for name, level in zip(space.names, best):
        print(f"  {name}: {level}")
    summary["final_full_calib_kl"] = calib_kls[best_idx] if calib_kls[best_idx] is not None else kl_on(best, calibration_data, target_logits)
    summary["final_heldout_kl"] = kl_on(best, heldout_data, heldout_targets) if heldout_data else None
    loader.load(best)
    for name, data in zip(args.eval_datasets, eval_sets):
        ppl = compute_perplexity(model, data)
        summary[f"final_ppl_eval_{name}"] = ppl
        print(f"{name}: {ppl:.2f}")
    print("=" * 30 + " search summary " + "=" * 30)
    for k, v in summary.items():
        if k not in ("final_config", "archive_configs"):
            print(f"  {k}: {v}")
    if args.stats_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats_path)), exist_ok=True)
        with open(args.stats_path, "w") as f:
            json.dump({"args": vars(args), "summary": summary, "trajectory": trajectory, "per_stage": stats.per_stage,
                       "layer_names": space.names}, f, indent=1)
        print(f"Wrote stats to {args.stats_path}")


if __name__ == "__main__":
    main()
