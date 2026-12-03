"""
Exactness test for prefix caching: a tiny random Llama, no download needed.

    python -m tests.test_prefix_cache            # CPU or GPU, ~seconds

Scores the same offspring with the original full-forward path and with the
prefix cache, on the same minibatch, and checks the fitnesses match.
"""

import copy
import random

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import evo_drop_search as eds
from src.model_utils import dummy_initialize, get_attn_layer_name, get_layers, get_mlp_layer_name
from src.prefix_cache import PrefixCacheStats


def mutate(parent, total_blocks, max_mutations, entire_block):
    child = copy.deepcopy(parent)
    for _ in range(random.randint(1, max_mutations)):
        t = random.choice(["attn", "mlp"])
        on = [i for i in range(total_blocks) if not child[t][i]]
        off = [i for i in range(total_blocks) if child[t][i]]
        child[t][random.choice(on)] = True
        child[t][random.choice(off)] = False
    if entire_block:
        child["mlp"] = copy.deepcopy(child["attn"])
    return child


def run_case(fitness_fn, drop_two_consecutive, entire_block, device, dtype):
    torch.manual_seed(0)
    random.seed(0)
    cfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    model.config.use_cache = False
    layers = get_layers(model)
    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))

    calib = [torch.randint(0, 256, (1, 64)) for _ in range(6)]
    target_logits = None
    if fitness_fn == "kl":
        with torch.no_grad():
            target_logits = [model(x.to(device)).logits.cpu() for x in calib]

    total = len(layers) // 2 if drop_two_consecutive else len(layers)
    k = 2 if drop_two_consecutive else 3
    parent = {"attn": [False] * total, "mlp": [False] * total}
    for i in random.sample(range(total), k):
        parent["attn"][i] = True
    for i in random.sample(range(total), k):
        parent["mlp"][i] = True
    if entire_block:
        parent["mlp"] = copy.deepcopy(parent["attn"])
    cands = [mutate(parent, total, 3, entire_block) for _ in range(10)] + [parent]

    common = dict(
        model=model, layers=layers, candidates=cands, num_survive=len(cands), calibration_data=calib,
        num_tokens=150, drop_two_consecutive=drop_two_consecutive, invert_fitness=False,
        fitness_fn=fitness_fn, target_logits=target_logits,
    )
    random.seed(123)
    base_c, base_f = eds.selection(**common)
    stats = PrefixCacheStats()
    random.seed(123)  # same minibatch
    cache_c, cache_f = eds.selection(**common, reference=parent, prefix_cache=True, stats=stats, stage_tag="test")

    base = dict(zip(map(str, base_c), base_f))
    cached = dict(zip(map(str, cache_c), cache_f))
    max_diff = max(abs(base[key] - cached[key]) for key in base)
    same_order = [str(c) for c in base_c] == [str(c) for c in cache_c]
    print(f"  {fitness_fn:3s} two_consec={drop_two_consecutive!s:5s} block={entire_block!s:5s} "
          f"max|diff|={max_diff:.3e} same_ranking={same_order} skip={100 * stats.skip_rate:.1f}%")
    assert same_order and max_diff <= 1e-6 * max(1.0, max(abs(v) for v in base.values())), "MISMATCH"


def run_multi_parent_case(device, dtype):
    """Population of 4 parents; offspring of different parents; parents themselves among candidates."""
    torch.manual_seed(0)
    random.seed(1)
    cfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    model.config.use_cache = False
    layers = get_layers(model)
    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))
    calib = [torch.randint(0, 256, (1, 64)) for _ in range(6)]
    with torch.no_grad():
        target_logits = [model(x.to(device)).logits.cpu() for x in calib]
    total = len(layers)
    parents = []
    while len(parents) < 4:
        p = {"attn": [False] * total, "mlp": [False] * total}
        for i in random.sample(range(total), 3):
            p["attn"][i] = True
        for i in random.sample(range(total), 3):
            p["mlp"][i] = True
        if p not in parents:
            parents.append(p)
    cands = [mutate(random.choice(parents), total, 3, False) for _ in range(12)] + parents
    common = dict(
        model=model, layers=layers, candidates=cands, num_survive=len(cands), calibration_data=calib,
        num_tokens=150, drop_two_consecutive=False, invert_fitness=False, fitness_fn="kl", target_logits=target_logits,
    )
    random.seed(7)
    base_c, base_f = eds.selection(**common)
    stats = PrefixCacheStats()
    random.seed(7)
    cache_c, cache_f = eds.selection(**common, reference=parents, prefix_cache=True, stats=stats, stage_tag="multi-parent")
    base = dict(zip(map(str, base_c), base_f))
    max_diff = max(abs(base[str(c)] - f) for c, f in zip(cache_c, cache_f))
    same_order = [str(c) for c in base_c] == [str(c) for c in cache_c]
    print(f"  multi-parent (4 refs) max|diff|={max_diff:.3e} same_ranking={same_order} skip={100 * stats.skip_rate:.1f}%")
    assert same_order and max_diff <= 1e-6 * max(1.0, max(abs(v) for v in base.values())), "MISMATCH"


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"device={device} dtype={dtype}")
    for fitness_fn in ["kl", "ppl"]:
        for two, block in [(False, False), (False, True), (True, True)]:
            run_case(fitness_fn, two, block, device, dtype)
    run_multi_parent_case(device, dtype)
    print("PASS: prefix-cached fitness matches full forward")
