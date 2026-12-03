"""
Correctness check for a quantization or sparsity database, before any search uses it.

Evaluates WikiText-2 perplexity of the dense model and of every UNIFORM configuration
(all layers at the same level) that the database supports, then checks:
  * every layer folder exists and has the target level
  * all perplexities are finite
  * quant:  perplexity falls as bits rise; the highest bit-width is within 25% of dense
  * sparse: perplexity rises with sparsity level; level 0 (the target sparsity) is within 3x of dense
Exits with status 1 on any failure, so a job chain can stop before the searches.

    python scripts/check_db.py --space quant  --weights_path DB/quant  --model_name_or_path mistralai/Mistral-7B-v0.3
    python scripts/check_db.py --space sparse --weights_path DB/sparse --model_name_or_path mistralai/Mistral-7B-v0.3
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import evo_level_search as els
from src.data_utils import get_data
from src.metrics import compute_perplexity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", choices=["quant", "sparse"], required=True)
    ap.add_argument("--weights_path", required=True)
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--target_level", type=int, default=None)
    ap.add_argument("--sequence_length", type=int, default=2048)
    ap.add_argument("--max_eval_seqs", type=int, default=64, help="WikiText-2 sequences used (64 x 2048 tokens)")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    target = a.target_level if a.target_level is not None else (3 if a.space == "quant" else 0)

    model = AutoModelForCausalLM.from_pretrained(a.model_name_or_path, device_map="auto", low_cpu_mem_usage=True,
                                                 torch_dtype=getattr(torch, a.dtype), attn_implementation=a.attn_implementation).eval()
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(a.model_name_or_path, use_fast=True)
    data = get_data("wikitext2", 0, a.sequence_length, tok, train=False)[: a.max_eval_seqs]

    problems = []
    try:
        space = els.LevelSpace(model, a.weights_path, a.space, target, None)
    except ValueError as e:
        print(f"FAIL: {e}")
        sys.exit(1)
    expected_layers = sum(1 for n, _ in model.named_modules() if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")))
    if space.n != expected_layers:
        problems.append(f"database has {space.n} layer folders, model has {expected_layers} linear layers")

    common = sorted(set.intersection(*space.levels))
    print(f"{space.n} layers; levels available in every layer: {common}; per-layer level counts range "
          f"{min(len(l) for l in space.levels)}-{max(len(l) for l in space.levels)}")

    results = {"dense": compute_perplexity(model, data)}
    print(f"  dense: WikiText-2 ppl {results['dense']:.3f}")
    loader = els.WeightLoader(model, space, a.weights_path, 0)
    for lvl in common:
        loader.load([lvl] * space.n)
        results[lvl] = compute_perplexity(model, data)
        print(f"  all layers at level {lvl}: WikiText-2 ppl {results[lvl]:.3f}")

    vals = [results[l] for l in common]
    if not all(math.isfinite(v) for v in [results["dense"]] + vals):
        problems.append("non-finite perplexity")
    if a.space == "quant":
        if any(vals[i] < vals[i + 1] * 0.999 for i in range(len(vals) - 1)):
            problems.append(f"perplexity does not fall as bits rise: {dict(zip(common, vals))}")
        if vals[-1] > 1.25 * results["dense"]:
            problems.append(f"{common[-1]}-bit perplexity {vals[-1]:.2f} is more than 25% above dense {results['dense']:.2f}")
    else:
        if any(vals[i] > vals[i + 1] * 1.001 for i in range(len(vals) - 1)):
            problems.append(f"perplexity does not rise with sparsity level: {dict(zip(common, vals))}")
        if 0 in results and results[0] > 3 * results["dense"]:
            problems.append(f"level-0 perplexity {results[0]:.2f} is more than 3x dense {results['dense']:.2f}")

    out = a.out or os.path.join(a.weights_path, "db_check.json")
    json.dump({"space": a.space, "ppl": {str(k): v for k, v in results.items()}, "levels_common": common,
               "problems": problems, "passed": not problems, "disk_GB": sum(
                   os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.weights_path) for f in fs) / 1e9},
              open(out, "w"), indent=2)
    if problems:
        print("FAIL:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print(f"PASS: {a.space} database looks correct (written to {out})")


if __name__ == "__main__":
    main()
