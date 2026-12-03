import argparse
import random
import os
import copy
import math
import json
import time
import numpy as np
from tqdm import trange
from typing import List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    import wandb

    has_wandb = True
except ModuleNotFoundError:
    has_wandb = False

from src.data_utils import get_data
from src.common_utils import fix_seed
from src.model_utils import (
    get_layers,
    get_attn_layer_name,
    get_mlp_layer_name,
    make_dummy_forward,
    dummy_initialize,
    restore_forward,
)
from src.metrics import compute_perplexity, compute_kl_div
from src.prefix_cache import PrefixCacheStats, cached_fitnesses
from src.surrogate import OnlineSurrogate, spearman


def get_layer_drop_config(removed_state) -> List[str]:
    num_blocks = len(removed_state["attn"])
    drop_config = ["none"] * num_blocks
    for i in range(num_blocks):
        if removed_state["attn"][i] and removed_state["mlp"][i]:
            drop_config[i] = "attn+mlp"
        elif removed_state["attn"][i]:
            drop_config[i] = "attn"
        elif removed_state["mlp"][i]:
            drop_config[i] = "mlp"
    return drop_config


def get_legal_mask(legal_to_drop_path, num_blocks):
    if legal_to_drop_path is None:
        legal_to_drop = {"attn": [True] * num_blocks, "mlp": [True] * num_blocks}
        return legal_to_drop

    with open(legal_to_drop_path, "r") as file:
        lines = file.readlines()
    lines = [line.strip() for line in lines]

    assert (
        len(lines) == num_blocks
    ), "Number of blocks in model and legal_to_drop file do not match (If two_consecutive is set, number of blocks should be half of the model)"

    legal_to_drop = {"attn": [False] * len(lines), "mlp": [False] * len(lines)}
    for i in range(len(lines)):
        if lines[i] == "attn+mlp":
            legal_to_drop["attn"][i] = True
            legal_to_drop["mlp"][i] = True
        elif lines[i] == "attn":
            legal_to_drop["attn"][i] = True
        elif lines[i] == "mlp":
            legal_to_drop["mlp"][i] = True
    return legal_to_drop


# check if only blocks are dropped that are allowed to be dropped
def is_valid_state(removed_state, legal_to_drop):
    for subblock_type in ["attn", "mlp"]:
        for i in range(len(legal_to_drop[subblock_type])):
            if not legal_to_drop[subblock_type][i] and removed_state[subblock_type][i]:
                return False
    return True


def load_states(model, layers, removed_state, drop_two_consecutive):
    removed_state = copy.deepcopy(removed_state)
    if drop_two_consecutive:  # decompress: duplicate every entry
        removed_state["attn"] = [removed_state["attn"][i // 2] for i in range(2 * len(removed_state["attn"]))]
        removed_state["mlp"] = [removed_state["mlp"][i // 2] for i in range(2 * len(removed_state["mlp"]))]

    for subblock_type in ["attn", "mlp"]:
        for j in range(len(removed_state[subblock_type])):
            if subblock_type == "attn":
                subblock = getattr(layers[j], get_attn_layer_name(model))
            else:
                subblock = getattr(layers[j], get_mlp_layer_name(model))
            if removed_state[subblock_type][j]:
                make_dummy_forward(subblock, subblock_type)
            else:
                restore_forward(subblock)


def compute_fitness(model, data, fitness_fn, invert_fitness, target_logits: Optional[torch.Tensor] = None) -> float:
    sign = 1
    if invert_fitness:
        sign = -1

    if fitness_fn == "ppl":
        return sign * compute_perplexity(model, data)
    else:
        return sign * compute_kl_div(model, data, target_logits)


def selection(
    model,
    layers,
    candidates,
    num_survive: int,
    calibration_data,
    num_tokens: int,
    drop_two_consecutive: bool,
    invert_fitness: bool,
    fitness_fn: str = "ppl",
    target_logits: Optional[List[torch.Tensor]] = None,
    reference: Optional[dict] = None,  # parent config; enables prefix caching when set
    prefix_cache: bool = False,
    cache_offload: bool = False,
    verify_cache: bool = False,
    stats: Optional[PrefixCacheStats] = None,
    stage_tag: str = "",
    skip_prefix: bool = True,
    record: Optional[list] = None,  # if given, append (candidates, fitnesses, num_tokens) for ALL candidates
):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    calibration_minibatch = []
    minibatch_ids = []
    target_logits_minibatch = []
    tokens_used = 0
    while tokens_used < num_tokens:  # generate minibatch with exactly num_tokens tokens
        minibatch_id = random.randint(0, len(calibration_data) - 1)
        if minibatch_id in minibatch_ids:  # avoid duplicates
            continue
        minibatch_ids.append(minibatch_id)
        if tokens_used + calibration_data[minibatch_id].shape[1] > num_tokens:
            calibration_minibatch.append(calibration_data[minibatch_id][:, : num_tokens - tokens_used])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id][:, : num_tokens - tokens_used])
            tokens_used = num_tokens
        else:
            calibration_minibatch.append(calibration_data[minibatch_id])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id])
            tokens_used += calibration_data[minibatch_id].shape[1]

    if len(target_logits_minibatch) == 0:
        target_logits_minibatch = None
    def full_forward_fitness(candidate):
        load_states(model, layers, candidate, drop_two_consecutive)
        return compute_fitness(model, calibration_minibatch, fitness_fn, invert_fitness, target_logits_minibatch)

    if prefix_cache and reference is not None:
        fitnesses = cached_fitnesses(
            model=model,
            layers=layers,
            candidates=candidates,
            reference=reference,
            minibatch=calibration_minibatch,
            target_logits_minibatch=target_logits_minibatch,
            fitness_fn=fitness_fn,
            invert_fitness=invert_fitness,
            drop_two_consecutive=drop_two_consecutive,
            load_states_fn=load_states,
            offload=cache_offload,
            stats=stats,
            verify_fn=full_forward_fitness if verify_cache else None,
            stage_tag=stage_tag,
            skip_prefix=skip_prefix,
        )
    else:
        fitnesses = [full_forward_fitness(candidate) for candidate in candidates]
        if stats is not None:  # count block forwards so baseline and cached runs are comparable
            n = len(layers) * len(calibration_minibatch) * len(candidates)
            stats.layer_forwards_executed += n
            stats.layer_forwards_baseline += n
            stats.candidates_evaluated += len(candidates)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    if stats is not None:
        stats.selection_time_s += elapsed
    if record is not None:
        record.append((list(candidates), list(fitnesses), num_tokens))
    # Keep only best
    best_ids = np.argsort(fitnesses)[:num_survive]
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]


def parse_args():
    parser = argparse.ArgumentParser()
    # Model params
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="The name or path to the model being pruned",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="The name or path to the tokenizer. By default use model tokenizer.",
    )
    # Data params
    parser.add_argument(
        "--calibration_data",
        type=str,
        required=True,
        help="The name or dataset or path used for calibration.",
    )
    parser.add_argument("--calibration_tokens", type=int, required=True, help="Number of tokens for calibration.")
    parser.add_argument(
        "--calibration_sequence_length", type=int, required=True, help="Length of calibration sequences."
    )
    parser.add_argument(
        "--eval_datasets",
        nargs="+",
        type=str,
        default=["fineweb_edu", "wikitext2", "c4"],
        help="Datasets used for evaluation",
    )
    parser.add_argument("--no_eval", action="store_true", help="Whether to skip evaluation")
    parser.add_argument("--eval_every", default=1, type=int, help="Eval every # generations.")
    parser.add_argument("--eval_tokens", default=524288, type=int, help="Number of tokens for evaluation.")
    parser.add_argument("--eval_sequence_length", default=None, type=int, help="Length of evaluation sequences.")
    # Sparsification params
    parser.add_argument("--sparsity", type=float, required=True, help="Fraction of layers to drop.")
    # Logging params
    parser.add_argument("--log_wandb", default=False, action="store_true", help="Whether to log to W&B")
    # Evolutionary Search params
    parser.add_argument("--fitness_fn", choices=["ppl", "kl"], default="kl", help="Fitness function.")
    parser.add_argument("--generations", required=True, type=int, help="Number of generations in evolutionary search")
    parser.add_argument("--offspring", type=int, required=True, help="Number of offspring generated in each generation")
    parser.add_argument("--population_size", type=int, default=1, help="Population size in evolutionary search")
    parser.add_argument(
        "--initially_generated",
        type=int,
        required=True,
        help="Number of search points generated in the beginning; fittest are selected for the initial population",
    )
    parser.add_argument(
        "--initial_tokens",
        type=int,
        required=True,
        help="Number of calibration tokens used for the initial generation",
    )
    parser.add_argument(
        "--survivors_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of survivors after each stage of selection",
    )
    parser.add_argument(
        "--tokens_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of calibration tokens at each stage of selection",
    )
    # Evolutionary Search ablation params
    parser.add_argument(
        "--invert_fitness", action="store_true", help="Whether to invert the fitness function (search for worst)"
    )
    parser.add_argument("--max_mutations", type=int, default=3, help="Maximum number of mutations in offspring")
    parser.add_argument(
        "--legal_to_drop_path",
        type=str,
        default=None,
        help="Path to legal_to_drop file. A block can only be dropped if it is dropped in legal_to_drop configuration.",
    )
    parser.add_argument("--drop_entire_block", action="store_true", help="Whether to drop entire block (attn+mlp).")
    parser.add_argument(
        "--drop_two_consecutive",
        action="store_true",
        help="Only drop pairs of consecutive blocks (first and second, third and fourth,...). Can only be set when entire blocks are dropped.",
    )
    # Prefix caching (FastEvo Route 1)
    parser.add_argument(
        "--prefix_cache", action="store_true", help="Reuse the parent's activations for layers before the first mutated layer."
    )
    parser.add_argument(
        "--prefix_cache_offload", action="store_true", help="Keep cached hidden states on CPU instead of GPU."
    )
    parser.add_argument(
        "--verify_prefix_cache",
        action="store_true",
        help="Also score every candidate with the original full forward and report the max fitness difference (slow, for checking).",
    )
    parser.add_argument(
        "--prefix_cache_no_skip",
        action="store_true",
        help="Control run: use the prefix-cache code path but start every candidate at layer 0 (isolates the caching effect).",
    )
    # Surrogate pre-screen + budget
    parser.add_argument(
        "--surrogate",
        action="store_true",
        help="Generate --surrogate_pool offspring per generation; an online surrogate picks --offspring of them for evaluation.",
    )
    parser.add_argument("--surrogate_pool", type=int, default=128, help="Offspring generated per generation before screening.")
    parser.add_argument(
        "--surrogate_explore",
        type=float,
        default=0.15,
        help="Fraction of evaluated offspring drawn at random from the surrogate-rejected pool.",
    )
    parser.add_argument("--surrogate_alpha", type=float, default=1.0, help="Ridge regularization of the surrogate.")
    parser.add_argument(
        "--surrogate_min_samples", type=int, default=64, help="Evaluations needed before the surrogate starts screening."
    )
    parser.add_argument(
        "--forward_budget",
        type=int,
        default=None,
        help="Stop after this many block (layer) forwards. GPU-independent alternative to --time_budget_min: equal work for every variant on any GPU.",
    )
    parser.add_argument(
        "--time_budget_min",
        type=float,
        default=None,
        help="Stop after this many minutes of search (selection + surrogate). Use with a large --generations for equal-compute comparisons.",
    )
    # Held-out evaluation and restarts
    parser.add_argument(
        "--heldout_tokens",
        type=int,
        default=0,
        help="Tokens of held-out data (same dataset, train=False split) for held-out KL. 0 disables.",
    )
    parser.add_argument(
        "--heldout_every", type=int, default=10, help="Measure held-out KL of the best parent every N generations (not counted in the time budget)."
    )
    parser.add_argument(
        "--restart_patience",
        type=int,
        default=0,
        help="If the best parent is unchanged for this many generations, archive it and restart from perturbed copies. 0 disables.",
    )
    parser.add_argument("--restart_swaps", type=int, default=4, help="Random swaps applied to the archived best to form each restart parent.")
    parser.add_argument(
        "--restart_mode",
        choices=["perturb", "fresh"],
        default="perturb",
        help="perturb: restart from copies of the best with --restart_swaps swaps. fresh: new random initial population (like the start of the search).",
    )
    parser.add_argument(
        "--stall_mode",
        choices=["best", "score"],
        default="best",
        help="best: stalled when the best parent is unchanged for --restart_patience generations. "
        "score: stalled when the best parent's KL on a FIXED calibration slice has not improved for --restart_patience generations (checked every --archive_every).",
    )
    parser.add_argument(
        "--archive_every",
        type=int,
        default=0,
        help="Every N generations, score the best parent on the fixed calibration slice and keep it in the archive for the final pick. 0 disables.",
    )
    parser.add_argument(
        "--anneal",
        action="store_true",
        help="Simulated-annealing acceptance in the final stage (population 1): the best offspring replaces the parent if better, "
        "or with probability exp(-delta/T) if worse; delta = fitness difference on the same final-stage minibatch.",
    )
    parser.add_argument("--anneal_t0", type=float, default=0.06, help="Starting temperature (fitness units, e.g. KL).")
    parser.add_argument("--anneal_tend", type=float, default=0.015, help="Final temperature (about the noise level).")
    parser.add_argument(
        "--anneal_cool_frac",
        type=float,
        default=0.6,
        help="Fraction of the time budget (or of --generations without a budget) over which T cools geometrically from t0 to tend; T stays at tend afterwards.",
    )
    parser.add_argument("--progress_tokens", type=int, default=16384, help="Size of the fixed calibration slice used for progress checks.")
    parser.add_argument(
        "--final_top", type=int, default=5, help="Archive entries (best by fixed-slice score) compared on the full calibration set at the end."
    )
    parser.add_argument(
        "--stats_path", type=str, default=None, help="Write per-generation trajectory, timing and cache stats to this JSON file."
    )
    # Misc params
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="dtype to load the model.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Attention implementation: eager, sdpa, or flash_attention_2",
    )
    parser.add_argument("--use_fast_tokenizer", action="store_true", help="Whether to use fast tokenizer.")
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    # Save params
    parser.add_argument("--save_dir", type=str, help="Where to save sparse model.")
    parser.add_argument("--drop_config_dir", type=str, help="Where to save layer drop config.")

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    # Sanity checks
    assert len(args.survivors_per_selection) == len(
        args.tokens_per_selection
    ), "Lists for selection survivors and tokens must have same length"
    assert args.survivors_per_selection[-1] == args.population_size, "Last stage should have population_size survivor"
    if args.drop_two_consecutive:
        assert args.drop_entire_block, "Can't drop two consecutive without dropping entire block"
        assert args.legal_to_drop_path == None, "Not implemented"
    # Get device and dtype
    assert torch.cuda.is_available()
    print(args.generations)
    device = f"cuda"
    dtype = getattr(torch, args.dtype)
    # Fix seed
    fix_seed(args.seed)
    # Init W&B logger
    if args.log_wandb:
        assert has_wandb, "`wandb` not installed, try pip install `wandb`"
        wandb.init(config=args)
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    print(model.config.model_type)
    print(model)
    model.config.use_cache = False  # do not use cache
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name or args.model_name_or_path, use_fast=args.use_fast_tokenizer
    )
    # Load calibration data
    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings
    calibration_data = get_data(
        args.calibration_data,
        args.calibration_tokens,
        args.calibration_sequence_length,
        tokenizer,
        train=True,
    )
    # Load evaluation data
    args.sequence_length = args.eval_sequence_length or model.config.max_position_embeddings
    eval_datasets = []
    for eval_dataset_name in args.eval_datasets:
        eval_datasets.append(
            get_data(
                eval_dataset_name,
                args.eval_tokens,  # ignored for WikiText2 and C4
                args.eval_sequence_length,
                tokenizer,
                train=False,
            )
        )

    target_logits = []
    if args.fitness_fn == "kl":
        # Compute target logits (calibration)
        for i in trange(0, len(calibration_data), desc="Computing target logits (calib)", leave=False):
            with torch.no_grad():
                target_logits.append(model(calibration_data[i].to(device)).logits.cpu())

    # Held-out data: same source, disjoint split (fineweb_edu train=False is the other half of the dataset)
    heldout_data, heldout_targets = None, None
    if args.heldout_tokens > 0:
        heldout_data = get_data(
            args.calibration_data, args.heldout_tokens, args.calibration_sequence_length, tokenizer, train=False
        )
        heldout_targets = []
        for x in heldout_data:
            with torch.no_grad():
                heldout_targets.append(model(x.to(device)).logits.cpu())

    layers = get_layers(model)
    blocks_to_remove = int(args.sparsity * len(layers))
    print(f"Removing {blocks_to_remove} blocks")
    total_blocks = len(layers)

    if args.drop_two_consecutive:
        assert total_blocks % 2 == 0 and blocks_to_remove % 2 == 0, "Number of total and removed blocks must be even"
        total_blocks = total_blocks // 2  # view two consecutive blocks as one block
        blocks_to_remove = blocks_to_remove // 2

    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))

    def heldout_kl(cfg):
        load_states(model, layers, cfg, args.drop_two_consecutive)
        return compute_kl_div(model, heldout_data, heldout_targets)

    def full_calib_fitness(cfg):
        load_states(model, layers, cfg, args.drop_two_consecutive)
        if args.fitness_fn == "kl":
            return compute_kl_div(model, calibration_data, target_logits)
        return compute_perplexity(model, calibration_data)

    def perturb(cfg, n_swaps):
        """Apply n random swaps (same operator as mutation) to a copy of cfg."""
        while True:
            new = copy.deepcopy(cfg)
            for _ in range(n_swaps):
                t = random.choice(["attn", "mlp"])
                on = [i for i in range(total_blocks) if not new[t][i]]
                off = [i for i in range(total_blocks) if new[t][i]]
                new[t][random.choice(on)] = True
                new[t][random.choice(off)] = False
            if args.drop_entire_block:
                new["mlp"] = copy.deepcopy(new["attn"])
            if is_valid_state(new, legal_mask) and new != cfg:
                return new

    legal_mask = get_legal_mask(
        args.legal_to_drop_path, total_blocks
    )  # mask of blocks that can be dropped (all blocks by default)

    def random_initial_candidates():
        """Random configurations with the target sparsity (used at the start and for fresh restarts)."""
        cands = []
        while len(cands) < args.initially_generated:
            removed_state = {"attn": [False] * total_blocks, "mlp": [False] * total_blocks}

            attn_legal_ind = [i for i in range(total_blocks) if legal_mask["attn"][i]]
            attn_remove_ind = random.sample(attn_legal_ind, blocks_to_remove)
            for ind in attn_remove_ind:
                removed_state["attn"][ind] = True

            mlp_legal_ind = [i for i in range(total_blocks) if legal_mask["mlp"][i]]
            mlp_remove_ind = random.sample(mlp_legal_ind, blocks_to_remove)
            for ind in mlp_remove_ind:
                removed_state["mlp"][ind] = True

            if args.drop_entire_block:
                removed_state["mlp"] = copy.deepcopy(removed_state["attn"])

            if removed_state in cands:  # avoid duplicates
                continue
            if not is_valid_state(removed_state, legal_mask):
                continue
            cands.append(removed_state)
        return cands

    initial_population_candidates = random_initial_candidates()

    # Fixed calibration slice for progress checks (same tokens every time -> no minibatch noise)
    _rng = random.Random(12345)
    progress_ids = _rng.sample(range(len(calibration_data)), len(calibration_data))
    progress_data, progress_targets, _used = [], [], 0
    for i in progress_ids:
        if _used >= args.progress_tokens:
            break
        x = calibration_data[i][:, : args.progress_tokens - _used]
        progress_data.append(x)
        if args.fitness_fn == "kl":
            progress_targets.append(target_logits[i][:, : x.shape[1]])
        _used += x.shape[1]

    def progress_score(cfg):
        load_states(model, layers, cfg, args.drop_two_consecutive)
        if args.fitness_fn == "kl":
            return compute_kl_div(model, progress_data, progress_targets)
        return compute_perplexity(model, progress_data)

    stats = PrefixCacheStats()
    trajectory = []
    surrogate = OnlineSurrogate(
        alpha=args.surrogate_alpha, min_samples=args.surrogate_min_samples, log_target=not args.invert_fitness
    )
    surrogate_time = 0.0
    archive = []  # best configs saved at restarts / periodic checks
    archive_scores = {}  # str(cfg) -> fixed-slice score
    progress_time = 0.0
    ep_best, ep_best_gen = float("inf"), 0  # best fixed-slice score in the current episode (reset at restarts)
    restarts = []
    stall, last_best = 0, None
    heldout_time = 0.0
    anneal_totals = {"proposals": 0, "accepted_better": 0, "accepted_worse": 0, "rejected": 0}
    if args.anneal and args.population_size != 1:
        raise ValueError("--anneal requires --population_size 1")
    sur_totals = {"explore_eval": 0, "explore_surv": 0, "exploit_eval": 0, "exploit_surv": 0, "spearman": []}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    search_start = time.perf_counter()

    population, train_fitnesses = selection(
        model=model,
        layers=layers,
        candidates=initial_population_candidates,
        num_survive=args.population_size,
        calibration_data=calibration_data,
        invert_fitness=args.invert_fitness,
        drop_two_consecutive=args.drop_two_consecutive,
        num_tokens=args.initial_tokens,
        fitness_fn=args.fitness_fn,
        target_logits=target_logits,
        stats=stats,  # initial population is random: no parent to share a prefix with, so no caching
        record=(init_record := []),
    )
    for cands, fits, _ in init_record:
        surrogate.add_batch(cands, fits)
    if args.surrogate:
        t = time.perf_counter()
        surrogate.fit()
        surrogate_time += time.perf_counter() - t

    log_dict = {}

    for gen_id in range(args.generations):
        print(f"Generation {gen_id + 1}/{args.generations}")
        print(f"Train fitness {train_fitnesses[0]:.2e}")

        for parent in population:
            print(f"Parent: attn: {[int(ele) for ele in parent['attn']]} mlp: {[int(ele) for ele in parent['mlp']]}")

        load_states(model, layers, population[0], args.drop_two_consecutive)
        log_dict["train_fitness"] = train_fitnesses[0]
        # Evaluate current search point
        if gen_id % args.eval_every == 0 and not args.no_eval:
            for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
                ppl_eval = compute_perplexity(model, eval_dataset)
                print(f"{eval_dataset_name}: {ppl_eval:.2f}")
                log_dict[f"ppl_eval/{eval_dataset_name}"] = ppl_eval

            full_train_ppl = compute_perplexity(model, calibration_data)
            print(f"full train ppl: {full_train_ppl:.2e}")
            log_dict["full_train_ppl"] = full_train_ppl

        if args.log_wandb:
            wandb.log(log_dict)

        offspring_list = []
        pool_size = max(args.surrogate_pool, args.offspring) if args.surrogate else args.offspring

        # Generate offspring by Mutation
        while len(offspring_list) < pool_size:
            offspring = copy.deepcopy(random.choice(population))

            # Mutation
            num_flips = min(
                random.randint(1, args.max_mutations), random.randint(1, args.max_mutations)
            )  # bias towards lower values
            for _ in range(num_flips):
                remove_type = random.randint(0, 1)  # 0 remove attention, 1 remove mlp
                if remove_type == 0:
                    subblock_type = "attn"
                else:
                    subblock_type = "mlp"

                remove_ind = random.randint(0, total_blocks - 1)
                while offspring[subblock_type][remove_ind]:
                    remove_ind = random.randint(0, total_blocks - 1)

                add_ind = random.randint(0, total_blocks - 1)
                while not offspring[subblock_type][add_ind]:
                    add_ind = random.randint(0, total_blocks - 1)

                offspring[subblock_type][remove_ind] = True
                offspring[subblock_type][add_ind] = False

            if args.drop_entire_block:
                offspring["mlp"] = copy.deepcopy(offspring["attn"])

            if offspring in offspring_list or offspring in population:  # avoid duplicates
                continue

            if not is_valid_state(offspring, legal_mask):
                continue

            offspring_list.append(offspring)

        # Surrogate pre-screen: keep args.offspring of the pool
        sur_info = {"active": False}
        explore_flags, sur_preds = [False] * len(offspring_list), None
        if args.surrogate:
            t = time.perf_counter()
            offspring_list, explore_flags, sur_preds, sur_info = surrogate.screen(
                offspring_list, args.offspring, args.surrogate_explore
            )
            surrogate_time += time.perf_counter() - t
        screened = list(offspring_list)

        old_parent_for_anneal = copy.deepcopy(population[0])

        # Selection in multiple steps
        reference = population  # each candidate resumes from the population member it shares the longest prefix with
        layer_forwards_before = stats.layer_forwards_executed
        gen_sel_time_before = stats.selection_time_s
        gen_record = []
        num_stages = len(args.survivors_per_selection)
        for stage_id, (num_survive, num_tokens) in enumerate(
            zip(args.survivors_per_selection, args.tokens_per_selection)
        ):
            if stage_id == num_stages - 1:
                for i in range(
                    len(population)
                ):  # Elitist EA: Add search points in current generation to final selection step
                    if population[i] not in offspring_list:
                        offspring_list.append(population[i])

            offspring_list, train_fitnesses = selection(
                model=model,
                layers=layers,
                candidates=offspring_list,
                num_survive=num_survive,
                calibration_data=calibration_data,
                drop_two_consecutive=args.drop_two_consecutive,
                invert_fitness=args.invert_fitness,
                num_tokens=num_tokens,
                fitness_fn=args.fitness_fn,
                target_logits=target_logits,
                reference=reference,
                prefix_cache=args.prefix_cache or args.prefix_cache_no_skip,
                skip_prefix=not args.prefix_cache_no_skip,
                cache_offload=args.prefix_cache_offload,
                verify_cache=args.verify_prefix_cache,
                stats=stats,
                stage_tag=f"gen {gen_id + 1} stage {stage_id + 1}",
                record=gen_record,
            )

        population = offspring_list

        # Simulated annealing: replace the greedy pick of the final stage by a Metropolis step
        anneal_info = None
        if args.anneal:
            fin_cands, fin_fits, _ = gen_record[-1]
            old_parent = old_parent_for_anneal
            if old_parent in fin_cands:
                p_idx = fin_cands.index(old_parent)
                off = [i for i in range(len(fin_cands)) if i != p_idx]
                if off:
                    b_idx = min(off, key=lambda i: fin_fits[i])
                    delta = fin_fits[b_idx] - fin_fits[p_idx]
                    elapsed = stats.selection_time_s + surrogate_time + progress_time
                    if args.forward_budget:
                        frac = stats.layer_forwards_executed / (args.forward_budget * args.anneal_cool_frac)
                    elif args.time_budget_min:
                        frac = elapsed / (60 * args.time_budget_min * args.anneal_cool_frac)
                    else:
                        frac = (gen_id + 1) / (args.generations * args.anneal_cool_frac)
                    T = args.anneal_t0 * (args.anneal_tend / args.anneal_t0) ** min(1.0, frac)
                    anneal_totals["proposals"] += 1
                    if delta < 0:
                        accept, kind = True, "better"
                        anneal_totals["accepted_better"] += 1
                    elif random.random() < math.exp(-delta / T):
                        accept, kind = True, "worse"
                        anneal_totals["accepted_worse"] += 1
                    else:
                        accept, kind = False, "rejected"
                        anneal_totals["rejected"] += 1
                    if accept:
                        population, train_fitnesses = [fin_cands[b_idx]], [fin_fits[b_idx]]
                    else:
                        population, train_fitnesses = [fin_cands[p_idx]], [fin_fits[p_idx]]
                    anneal_info = {"T": T, "delta": delta, "outcome": kind}
                    if kind == "worse":
                        print(f"[anneal] gen {gen_id + 1}: T={T:.4f} accepted a worse move (delta=+{delta:.4f})")

        # Surrogate: diagnostics on stage 1 (before learning from it), then learn from every evaluation
        gen_sur = {"active": sur_info["active"]}
        stage1_cands, stage1_fits, _ = gen_record[0]
        if sur_info["active"]:
            survivors1 = gen_record[1][0] if num_stages > 1 else population
            fit_of = {str(c): f for c, f in zip(stage1_cands, stage1_fits)}
            rho = spearman(list(sur_preds), [fit_of[str(c)] for c in screened])
            ex = [c for c, e in zip(screened, explore_flags) if e]
            ep = [c for c, e in zip(screened, explore_flags) if not e]
            ex_s = sum(c in survivors1 for c in ex)
            ep_s = sum(c in survivors1 for c in ep)
            sur_totals["explore_eval"] += len(ex)
            sur_totals["explore_surv"] += ex_s
            sur_totals["exploit_eval"] += len(ep)
            sur_totals["exploit_surv"] += ep_s
            if rho == rho:
                sur_totals["spearman"].append(rho)
            gen_sur.update({"spearman_stage1": rho, "explore_survived": ex_s, "explore_evaluated": len(ex),
                            "exploit_survived": ep_s, "exploit_evaluated": len(ep), "pool": sur_info["pool"]})
            print(f"[surrogate] gen {gen_id + 1}: pool {sur_info['pool']} -> eval {len(screened)} | "
                  f"spearman(pred, stage-1 KL) = {rho:.2f} | stage-1 survivors: exploit {ep_s}/{len(ep)}, explore {ex_s}/{len(ex)}")
        for cands, fits, _ in gen_record:
            surrogate.add_batch(cands, fits)
        if args.surrogate:
            t = time.perf_counter()
            surrogate.fit()
            surrogate_time += time.perf_counter() - t

        # Population diversity: mean pairwise number of differing sublayers
        pairs = [(a, b) for i, a in enumerate(population) for b in population[i + 1 :]]
        diversity = (
            sum(sum(x != y for x, y in zip(a["attn"] + a["mlp"], b["attn"] + b["mlp"])) for a, b in pairs) / len(pairs)
            if pairs
            else 0.0
        )

        trajectory.append(
            {
                "generation": gen_id + 1,
                "parent": get_layer_drop_config(population[0]),
                "train_fitness": float(train_fitnesses[0]),
                "selection_time_s": stats.selection_time_s - gen_sel_time_before,
                "block_forwards": stats.layer_forwards_executed - layer_forwards_before,
                "cumulative_search_time_s": stats.selection_time_s + surrogate_time + progress_time,
                "population_diversity": diversity,
                "surrogate": gen_sur,
                "anneal": anneal_info,
            }
        )
        log_dict["search/selection_time_s"] = stats.selection_time_s
        log_dict["search/layer_forward_skip_rate"] = stats.skip_rate

        layer_drop_config = get_layer_drop_config(population[0])
        if args.drop_config_dir:
            os.makedirs(args.drop_config_dir, exist_ok=True)
            with open(os.path.join(args.drop_config_dir, "layer_drop_config.txt"), "w") as f:
                for line in layer_drop_config:
                    f.write(line + "\n")

        # Held-out KL of the current best (measurement only: excluded from the time budget)
        if heldout_data is not None and ((gen_id + 1) % args.heldout_every == 0 or gen_id == 0):
            t = time.perf_counter()
            trajectory[-1]["heldout_kl"] = heldout_kl(population[0])
            heldout_time += time.perf_counter() - t
            print(f"[heldout] gen {gen_id + 1}: held-out KL of best parent = {trajectory[-1]['heldout_kl']:.4f}")

        # Periodic check on the fixed calibration slice: archive the best, track progress of this episode
        checked = False
        if args.archive_every > 0 and (gen_id + 1) % args.archive_every == 0:
            t = time.perf_counter()
            score = progress_score(population[0])
            progress_time += time.perf_counter() - t
            checked = True
            key = str(population[0])
            if key not in archive_scores:
                archive.append(copy.deepcopy(population[0]))
            archive_scores[key] = score
            trajectory[-1]["progress_score"] = score
            if score < ep_best * (1 - 1e-4):
                ep_best, ep_best_gen = score, gen_id + 1

        # Stall detection
        if population[0] == last_best:
            stall += 1
        else:
            stall, last_best = 0, copy.deepcopy(population[0])
        if args.stall_mode == "best":
            stalled = stall >= args.restart_patience
        else:
            stalled = checked and (gen_id + 1 - ep_best_gen) >= args.restart_patience

        if args.restart_patience > 0 and stalled:
            key = str(population[0])
            if key not in archive_scores:
                t = time.perf_counter()
                archive_scores[key] = progress_score(population[0])
                progress_time += time.perf_counter() - t
                archive.append(copy.deepcopy(population[0]))
            if args.restart_mode == "fresh":
                population, train_fitnesses = selection(
                    model=model,
                    layers=layers,
                    candidates=random_initial_candidates(),
                    num_survive=args.population_size,
                    calibration_data=calibration_data,
                    invert_fitness=args.invert_fitness,
                    drop_two_consecutive=args.drop_two_consecutive,
                    num_tokens=args.initial_tokens,
                    fitness_fn=args.fitness_fn,
                    target_logits=target_logits,
                    stats=stats,
                    record=(re_record := []),
                )
                for cands, fits, _ in re_record:
                    surrogate.add_batch(cands, fits)
                if args.surrogate:
                    t = time.perf_counter()
                    surrogate.fit()
                    surrogate_time += time.perf_counter() - t
            else:
                new_pop = []
                while len(new_pop) < args.population_size:
                    cand = perturb(population[0], args.restart_swaps)
                    if cand not in new_pop and cand not in archive:
                        new_pop.append(cand)
                population = new_pop
                train_fitnesses = [float("nan")] * len(population)
            restarts.append(gen_id + 1)
            trajectory[-1]["restart"] = True
            print(f"[restart] gen {gen_id + 1}: stalled ({args.stall_mode} mode) -> archived best "
                  f"({len(archive)} in archive), {args.restart_mode} restart")
            stall, last_best = 0, None
            ep_best, ep_best_gen = float("inf"), gen_id + 1

        if args.forward_budget is not None and stats.layer_forwards_executed >= args.forward_budget:
            print(f"Forward budget of {args.forward_budget} block forwards reached after {gen_id + 1} generations.")
            break
        if args.time_budget_min is not None and stats.selection_time_s + surrogate_time + progress_time >= 60 * args.time_budget_min:
            print(f"Time budget of {args.time_budget_min} min reached after {gen_id + 1} generations.")
            break

    # Final choice: archived bests + current parents, compared on the FULL calibration set (deterministic).
    t = time.perf_counter()
    final_candidates = []
    ranked_archive = sorted(archive, key=lambda c: archive_scores.get(str(c), float("inf")))[: args.final_top]
    for c in ranked_archive + population:
        if c not in final_candidates:
            final_candidates.append(c)
    archive = ranked_archive  # indices below refer to this shortlist
    if len(final_candidates) > 1:
        cand_fits = [full_calib_fitness(c) for c in final_candidates]
        best_idx = int(np.argmin(cand_fits))
    else:
        cand_fits, best_idx = [None], 0
    best_cfg = final_candidates[best_idx]
    final_selection_time = time.perf_counter() - t
    print(f"Final selection: {len(final_candidates)} candidates ({len(archive)} archived), chose "
          f"{'archived #' + str(best_idx + 1) if best_idx < len(archive) else 'a current parent'}")
    layer_drop_config = get_layer_drop_config(best_cfg)
    # Load the chosen configuration before saving / evaluating (upstream evaluated whichever candidate was scored last)
    load_states(model, layers, best_cfg, args.drop_two_consecutive)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        # Save model
        torch.save(model, os.path.join(args.save_dir, "final_model.pth"))
        # Save layer drop config
        with open(os.path.join(args.save_dir, "layer_drop_config.txt"), "w") as f:
            for line in layer_drop_config:
                f.write(line + "\n")

    search_time = time.perf_counter() - search_start
    sur_summary = {}
    if args.surrogate:
        sur_summary = {
            "surrogate_time_s": surrogate_time,
            "surrogate_mean_spearman_stage1": float(np.mean(sur_totals["spearman"])) if sur_totals["spearman"] else None,
            # explore candidates are a uniform sample of rejected ones -> unbiased false-rejection estimate
            "surrogate_false_rejection_rate": sur_totals["explore_surv"] / max(1, sur_totals["explore_eval"]),
            "surrogate_exploit_survival_rate": sur_totals["exploit_surv"] / max(1, sur_totals["exploit_eval"]),
            "surrogate_samples": surrogate.n_samples,
        }
    summary = {
        "generations_completed": len(trajectory),
        "population_size": args.population_size,
        "surrogate": args.surrogate,
        "prefix_cache": args.prefix_cache,
        "prefix_cache_no_skip": args.prefix_cache_no_skip,
        "search_wall_time_s": search_time,  # includes periodic eval unless --no_eval
        **stats.summary(),
        "search_time_s": stats.selection_time_s + surrogate_time + progress_time,
        "progress_check_time_s": progress_time,
        "forward_budget": args.forward_budget,
        "anneal": args.anneal,
        **({f"anneal_{k}": v for k, v in anneal_totals.items()} if args.anneal else {}),
        "restarts": len(restarts),
        "restart_generations": restarts,
        "final_candidates": len(final_candidates),
        "final_choice_from_archive": best_idx < len(archive),
        "final_choice_is_last_best_parent": best_cfg == population[0],
        "final_config": layer_drop_config,
        "archive_configs": [get_layer_drop_config(c) for c in archive],
        "final_selection_time_s": final_selection_time,
        "heldout_eval_time_s": heldout_time,
        "mean_population_diversity": float(np.mean([t["population_diversity"] for t in trajectory])) if trajectory else 0.0,
        **sur_summary,
        "peak_gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
    }

    print("Final configuration:")
    for line in layer_drop_config:
        print(line)

    # Final evaluation
    for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
        ppl_eval = compute_perplexity(model, eval_dataset)
        print(f"{eval_dataset_name}: {ppl_eval:.2f}")
        log_dict[f"ppl_eval/{eval_dataset_name}"] = ppl_eval

    full_train_ppl = compute_perplexity(model, calibration_data)
    print(f"full train ppl: {full_train_ppl:.2e}")
    log_dict["full_train_ppl"] = full_train_ppl
    if args.log_wandb:
        wandb.log(log_dict)

    # Deterministic quality metrics: KL of the final config on the whole calibration set and on held-out data
    summary["final_full_calib_kl"] = compute_kl_div(model, calibration_data, target_logits) if args.fitness_fn == "kl" else None
    summary["final_heldout_kl"] = heldout_kl(best_cfg) if heldout_data is not None else None
    summary["final_full_train_ppl"] = full_train_ppl
    for k, v in log_dict.items():
        if k.startswith("ppl_eval/"):
            summary["final_" + k.replace("/", "_")] = v
    print("=" * 30 + " search summary " + "=" * 30)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if args.stats_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats_path)), exist_ok=True)
        with open(args.stats_path, "w") as f:
            json.dump({"args": vars(args), "summary": summary, "trajectory": trajectory, "per_stage": stats.per_stage}, f, indent=2)
        print(f"Wrote stats to {args.stats_path}")


if __name__ == "__main__":
    main()
