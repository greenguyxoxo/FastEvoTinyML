"""
Prefix caching for EvoPress candidate evaluation (FastEvo, Route 1).

Idea
----
Within one selection stage, every candidate is scored on the same calibration
minibatch. Offspring differ from their parent in only a few blocks, so every
transformer block *before* the first block whose drop-state differs computes
exactly the same activations as in the parent.

We therefore:
  1. run the reference config (the parent) once through the model, layer by
     layer, and keep the hidden state at the needed layer boundaries;
  2. for each candidate, find its first differing layer k, load its drop
     state, and resume the forward pass from the cached hidden state at k.

Layers [0, k) are skipped, so the fitness is bit-identical to a full forward
(use --verify_prefix_cache to check this on your setup).

Only the boundaries that some candidate needs are stored, which keeps memory
use proportional to the number of distinct first-diff layers.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from src.common_utils import to
from src.model_utils import Catcher, CatcherExit, get_lm_logits


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
@dataclass
class PrefixCacheStats:
    """Counters accumulated over the whole search (and per generation)."""

    layer_forwards_executed: int = 0  # block forwards actually run (incl. reference pass)
    layer_forwards_baseline: int = 0  # block forwards the uncached search would have run
    candidates_evaluated: int = 0
    candidates_with_hit: int = 0  # candidates that skipped >= 1 block
    selection_time_s: float = 0.0  # wall-clock spent inside selection()
    peak_cache_bytes: int = 0
    max_verify_abs_diff: float = 0.0
    verify_checks: int = 0
    per_stage: List[dict] = field(default_factory=list)

    @property
    def skip_rate(self) -> float:
        if self.layer_forwards_baseline == 0:
            return 0.0
        return 1.0 - self.layer_forwards_executed / self.layer_forwards_baseline

    @property
    def hit_rate(self) -> float:
        if self.candidates_evaluated == 0:
            return 0.0
        return self.candidates_with_hit / self.candidates_evaluated

    def summary(self) -> dict:
        return {
            "layer_forwards_executed": self.layer_forwards_executed,
            "layer_forwards_baseline": self.layer_forwards_baseline,
            "layer_forward_skip_rate": self.skip_rate,
            "candidate_hit_rate": self.hit_rate,
            "candidates_evaluated": self.candidates_evaluated,
            "selection_time_s": self.selection_time_s,
            "peak_cache_GB": self.peak_cache_bytes / 1e9,
            "verify_checks": self.verify_checks,
            "max_verify_abs_diff": self.max_verify_abs_diff,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def first_diff_layer(candidate: dict, reference: dict, num_layers: int, drop_two_consecutive: bool) -> int:
    """Index of the first *model* layer whose drop state differs (num_layers if identical)."""
    n = len(candidate["attn"])
    for i in range(n):
        if candidate["attn"][i] != reference["attn"][i] or candidate["mlp"][i] != reference["mlp"][i]:
            return 2 * i if drop_two_consecutive else i
    return num_layers


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _layer_device(layer) -> torch.device:
    try:
        return next(layer.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.no_grad()
def _capture_layer0_inputs(model, layers, minibatch: List[torch.Tensor]):
    """Run embeddings only and capture (hidden_states, kwargs) entering layer 0 for every sequence.

    The model is called exactly as compute_kl_div / compute_perplexity call it (model(input_ids)),
    so position embeddings, masks, etc. are identical to the uncached path.
    """
    device = next(model.parameters()).device
    layers[0] = Catcher(layers[0])
    try:
        for seq in minibatch:
            try:
                model(seq.to(device))
            except CatcherExit:
                pass
        inputs, kwargs = layers[0].inputs, layers[0].input_kwargs
    finally:
        layers[0] = layers[0].module
    # Re-running a layer must not see keys/values from earlier runs: drop any KV-cache object
    # (present when model.config.use_cache is True) and disable caching for the replayed calls.
    for kw in kwargs:
        for key in ("past_key_value", "past_key_values"):
            if key in kw:
                kw[key] = None
        if "use_cache" in kw:
            kw["use_cache"] = False
    return inputs, kwargs


@torch.no_grad()
def _run_layers(layers, hidden: torch.Tensor, kwargs: dict, start: int, end: int) -> torch.Tensor:
    for idx in range(start, end):
        layer = layers[idx]
        dev = _layer_device(layer)
        out = layer(hidden.to(dev), **to(kwargs, device=dev))
        hidden = out[0] if isinstance(out, (tuple, list)) else out
    return hidden


_LOGITS_DTYPE_CACHE: Dict[int, torch.dtype] = {}


@torch.no_grad()
def _model_logits_dtype(model, sample: torch.Tensor) -> torch.dtype:
    """Some transformers versions upcast logits to fp32 inside forward(); match whatever model() does."""
    key = id(model)
    if key not in _LOGITS_DTYPE_CACHE:
        device = next(model.parameters()).device
        _LOGITS_DTYPE_CACHE[key] = model(sample[:, :8].to(device)).logits.dtype
    return _LOGITS_DTYPE_CACHE[key]


# The two accumulators below replicate src/metrics.py line for line so the
# numbers match the uncached path exactly.
class _KLAccumulator:
    def __init__(self):
        self.running = 0
        self.tokens = 0

    def add(self, lm_logits: torch.Tensor, targets: torch.Tensor):
        targets = targets.to(lm_logits.device)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_targets = targets[:, :-1, :]
        for i in range(0, shift_logits.shape[1], 1024):
            j = min(i + 1024, shift_logits.shape[1])
            lb = shift_logits[:, i:j, :]
            tb = shift_targets[:, i:j, :]
            loss = F.kl_div(
                lb.reshape(-1, lb.size(-1)).log_softmax(dim=-1),
                tb.reshape(-1, tb.size(-1)).log_softmax(dim=-1),
                log_target=True,
                reduction="batchmean",
            )
            a = tb.numel() / (self.tokens + tb.numel())
            b = self.tokens / (self.tokens + tb.numel())
            self.running = a * loss + b * self.running
            self.tokens += tb.numel()

    def value(self) -> float:
        return self.running.item()


class _PPLAccumulator:
    def __init__(self):
        self.running = 0
        self.tokens = 0

    def add(self, lm_logits: torch.Tensor, input_ids: torch.Tensor):
        input_ids = input_ids.to(lm_logits.device)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        a = shift_labels.numel() / (self.tokens + shift_labels.numel())
        b = self.tokens / (self.tokens + shift_labels.numel())
        self.running = a * loss + b * self.running
        self.tokens += shift_labels.numel()

    def value(self) -> float:
        return self.running.exp().item()


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
@torch.no_grad()
def cached_fitnesses(
    model,
    layers,
    candidates: List[dict],
    reference,  # one config, or a list of configs (e.g. the whole population)
    minibatch: List[torch.Tensor],
    target_logits_minibatch: Optional[List[torch.Tensor]],
    fitness_fn: str,
    invert_fitness: bool,
    drop_two_consecutive: bool,
    load_states_fn,
    offload: bool = False,
    stats: Optional[PrefixCacheStats] = None,
    verify_fn=None,
    stage_tag: str = "",
    skip_prefix: bool = True,
    first_diff_fn=None,  # (candidate, reference) -> first block index whose weights differ; default: depth-pruning configs
) -> List[float]:
    """Score all candidates on `minibatch`, reusing a reference config's activations as a prefix.

    With several references, each candidate is assigned to the reference it shares the longest
    prefix with (its own parent, or itself if it is a population member). One reference pass is
    run per reference actually used.
    """
    _sync()
    t0 = time.perf_counter()
    num_layers = len(layers)
    sign = -1 if invert_fitness else 1
    logits_dtype = _model_logits_dtype(model, minibatch[0])
    references = reference if isinstance(reference, (list, tuple)) else [reference]

    # Assign each candidate to its best reference.
    assign, starts = [], []
    for c in candidates:
        if not skip_prefix:  # control: same code path, every candidate runs all layers, no reference pass
            assign.append(0)
            starts.append(0)
            continue
        if first_diff_fn is not None:
            ks = [first_diff_fn(c, r) for r in references]
        else:
            ks = [first_diff_layer(c, r, num_layers, drop_two_consecutive) for r in references]
        best = max(range(len(references)), key=lambda i: ks[i])
        assign.append(best)
        starts.append(ks[best])

    # 1) Inputs to layer 0 (embeddings) for every sequence, shared by all references.
    inputs0, kwargs = _capture_layer0_inputs(model, layers, minibatch)

    fitnesses = [None] * len(candidates)
    executed = 0
    peak_bytes = 0
    used_refs = sorted(set(assign))
    for r in used_refs:
        idx = [i for i, a in enumerate(assign) if a == r]
        needed = {starts[i] for i in idx}
        max_needed = max(needed)

        # 2) Reference forward, keeping hidden states only at boundaries some candidate needs.
        if max_needed > 0:
            load_states_fn(model, layers, references[r], drop_two_consecutive)
        cache: Dict[int, List[torch.Tensor]] = {k: [] for k in needed}
        for s, (h, kw) in enumerate(zip(inputs0, kwargs)):
            if 0 in cache:
                cache[0].append(h.cpu() if offload else h)
            for k in range(max_needed):
                h = _run_layers(layers, h, kw, k, k + 1)
                if (k + 1) in cache:
                    cache[k + 1].append(h.cpu() if offload else h)
        executed += max_needed * len(minibatch)
        peak_bytes = max(peak_bytes, sum(t.numel() * t.element_size() for ts in cache.values() for t in ts))

        # 3) Each candidate resumes from its first differing layer.
        for i in idx:
            k = starts[i]
            load_states_fn(model, layers, candidates[i], drop_two_consecutive)
            acc = _KLAccumulator() if fitness_fn == "kl" else _PPLAccumulator()
            for s, kw in enumerate(kwargs):
                h = _run_layers(layers, cache[k][s], kw, k, num_layers)
                logits = get_lm_logits(h, model).to(logits_dtype)
                if fitness_fn == "kl":
                    acc.add(logits, target_logits_minibatch[s])
                else:
                    acc.add(logits, minibatch[s])
                del logits, h
            fitnesses[i] = sign * acc.value()
            executed += (num_layers - k) * len(minibatch)

            if verify_fn is not None:  # slow: recompute with the original full forward
                diff = abs(verify_fn(candidates[i]) - fitnesses[i])
                if stats is not None:
                    stats.verify_checks += 1
                    stats.max_verify_abs_diff = max(stats.max_verify_abs_diff, diff)
        del cache
    del inputs0
    _sync()
    elapsed = time.perf_counter() - t0
    cache_bytes = peak_bytes

    if stats is not None:
        baseline = len(candidates) * num_layers * len(minibatch)
        hits = sum(1 for k in starts if k > 0)
        stats.layer_forwards_executed += executed
        stats.layer_forwards_baseline += baseline
        stats.candidates_evaluated += len(candidates)
        stats.candidates_with_hit += hits
        stats.peak_cache_bytes = max(stats.peak_cache_bytes, cache_bytes)
        record = {
            "stage": stage_tag,
            "candidates": len(candidates),
            "sequences": len(minibatch),
            "references": len(used_refs) if skip_prefix else 0,
            "skip_rate": 1 - executed / baseline,
            "hit_rate": hits / len(candidates),
            "mean_start_layer": sum(starts) / len(starts),
            "cache_GB": cache_bytes / 1e9,
            "time_s": elapsed,
        }
        stats.per_stage.append(record)
        print(
            f"[prefix-cache] {stage_tag}: {len(candidates)} cands x {len(minibatch)} seqs, "
            f"{record['references']} ref(s) | skipped {100 * record['skip_rate']:.1f}% of block forwards | "
            f"hit {100 * record['hit_rate']:.0f}% | mean start layer {record['mean_start_layer']:.1f}/{num_layers} | "
            f"cache {record['cache_GB']:.2f} GB | {elapsed:.2f}s"
        )
    return fitnesses
