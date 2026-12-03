"""
Does the gradient surrogate predict REAL move effects on the real model? (gate before the search runs)

At a realistic parent (the final config of a finished run if available, else the uniform config):
  1. one gradient refresh on `--grad_tokens` calibration tokens (set A),
  2. `--n_moves` real EvoPress mutations (budget-preserving swaps) are measured on two disjoint
     held-out token sets B1 and B2 (`--measure_tokens` each, never used for the gradient),
  3. Spearman of each predictor against the measured change on B2:
       first       first-order term only
       prior       first order + self-calibrated curvature (no measurements)
       regression  8-coefficient regression, 2-fold: fit on half the moves measured on B1, predict the other half
     plus the noise ceiling Spearman(B1, B2): how well two independent measurements agree.
Writes <out>/grad_check.json with the best mode; exits 1 if the best Spearman is below --min_spearman
(the chained search runs are then cancelled).

    python scripts/check_grad_surrogate.py --space quant --weights_path DB --model_name_or_path M --out runs/levels
"""
import argparse, glob, json, os, random, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import evo_level_search as els
from src.data_utils import get_data
from src.grad_surrogate import GradientSurrogate
from src.metrics import compute_kl_div
from src.surrogate import spearman

ap = argparse.ArgumentParser()
ap.add_argument("--space", choices=["quant", "sparse"], required=True)
ap.add_argument("--weights_path", required=True)
ap.add_argument("--model_name_or_path", required=True)
ap.add_argument("--target_level", type=int, default=None)
ap.add_argument("--grad_tokens", type=int, default=4096)
ap.add_argument("--measure_tokens", type=int, default=16384)
ap.add_argument("--n_moves", type=int, default=60)
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--min_spearman", type=float, default=0.3)
ap.add_argument("--out", default="runs/levels")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
if args.target_level is None:
    args.target_level = 3 if args.space == "quant" else 0
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
t0 = time.time()

model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, device_map="auto", torch_dtype=torch.float16,
                                             low_cpu_mem_usage=True, attn_implementation="sdpa").eval()
model.config.use_cache = False
tok = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
space = els.LevelSpace(model, args.weights_path, args.space, args.target_level, None)
calib = get_data("fineweb_edu", args.grad_tokens, args.seq, tok, train=True)
held = get_data("fineweb_edu", 2 * args.measure_tokens, args.seq, tok, train=False)
B1, B2 = held[: len(held) // 2], held[len(held) // 2:]
dev = next(model.parameters()).device
with torch.no_grad():
    tA = [model(x.to(dev)).logits.cpu() for x in calib]
    t1 = [model(x.to(dev)).logits.cpu() for x in B1]
    t2 = [model(x.to(dev)).logits.cpu() for x in B2]
loader = els.WeightLoader(model, space, args.weights_path, 24.0)
sur = GradientSurrogate(model, space, loader, calib, tA, grad_tokens=args.grad_tokens, mode="regression")

finished = sorted(glob.glob(os.path.join(args.out, args.space, "A_pop1_seed*.json")))
if finished:
    parent = json.load(open(finished[0]))["summary"]["final_config"]
    src = finished[0]
else:
    parent = list(space.uniform)
    src = "uniform"
print(f"parent: {src}")

nseq, dt = sur.refresh(parent, 0)
print(f"gradient refresh: {nseq} sequences, {dt:.1f}s, lambda fallbacks {sur.lambda_fallbacks}/{space.n}")

moves = []
while len(moves) < args.n_moves:
    c = space.mutate(parent)
    if c != parent and c not in moves:
        moves.append(c)
loader.load(parent)
base1, base2 = compute_kl_div(model, B1, t1), compute_kl_div(model, B2, t2)
d1, d2 = [], []
for c in moves:
    loader.load(c)
    d1.append(compute_kl_div(model, B1, t1) - base1)
    d2.append(compute_kl_div(model, B2, t2) - base2)
loader.load(parent)

sur.mode = "first"; first = list(sur.predict(moves))
sur.mode = "prior"; prior = list(sur.predict(moves))
sur.mode = "regression"
half = len(moves) // 2
reg = [None] * len(moves)
for tr, te in [(range(half), range(half, len(moves))), (range(half, len(moves)), range(half))]:
    sur.groups, sur.w, sur.min_samples = [], None, 8
    sur.add_batch([moves[i] for i in tr], [base1 + d1[i] for i in tr])
    sur.fit()
    p = sur.predict([moves[i] for i in te])
    for j, i in enumerate(te):
        reg[i] = float(p[j])
res = {
    "parent_from": src, "parent_kl_B1": base1, "n_moves": len(moves),
    "spearman_first": spearman(first, d2), "spearman_prior": spearman(prior, d2),
    "spearman_regression_cv": spearman(reg, d2), "noise_ceiling_B1_vs_B2": spearman(d1, d2),
    "median_abs_move_effect": float(np.median(np.abs(d2))), "refresh_time_s": dt,
    "lambda_fallbacks": sur.lambda_fallbacks, "minutes": (time.time() - t0) / 60,
}
modes = {"first": res["spearman_first"], "prior": res["spearman_prior"], "regression": res["spearman_regression_cv"]}
best = max(modes, key=lambda m: modes[m] if modes[m] == modes[m] else -1)
res["best_mode"], res["best_spearman"] = best, modes[best]
res["passed"] = bool(modes[best] >= args.min_spearman)
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(os.path.join(args.out, f"grad_check_{args.space}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
print(f"\nHow to read: each predictor's Spearman vs measured effects on unseen tokens; the noise ceiling is the "
      f"best any predictor could show at this measurement size.")
print(f"{'PASS' if res['passed'] else 'FAIL'}: best predictor '{best}' (Spearman {modes[best]:.2f}, threshold {args.min_spearman})")
sys.exit(0 if res["passed"] else 1)
