"""
Checks for the gradient surrogate on a tiny random Llama with fake level databases (no download).

 1. The first-order term is exact: <G_i, W_k - W_p> equals the central finite-difference directional
    derivative of the KL. Ranking quality is only reported here: a random toy model's curvature is not
    representative, so scripts/check_grad_surrogate.py measures it on the real model before any run.
 2. The gradient pass leaves the model untouched (weights, requires_grad, no .grad left behind).
 3. End to end: evo_level_search.main runs with --surrogate --surrogate_type grad (data loading stubbed).

    python -m tests.test_grad_surrogate
"""
import json, os, random, re, sys, tempfile
import numpy as np
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

import evo_level_search as els
from src.grad_surrogate import GradientSurrogate
from src.metrics import compute_kl_div
from src.surrogate import spearman

tmp = tempfile.mkdtemp()
torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).save_pretrained(f"{tmp}/model")
base = AutoModelForCausalLM.from_pretrained(f"{tmp}/model")
for n, mod in base.named_modules():
    if re.match(r".*layers.*((q|k|v|o|gate|up|down)_proj)$", n):
        W = mod.weight.data
        for bits in [2, 3, 4, 5]:
            os.makedirs(f"{tmp}/quant/{n}", exist_ok=True)
            torch.save(W + torch.randn_like(W) * W.std() * 2.0 ** (-bits - 1), f"{tmp}/quant/{n}/{bits}.pth")
        for lvl in [-2, -1, 0, 1, 2]:
            os.makedirs(f"{tmp}/sparse/{n}", exist_ok=True)
            thr = W.abs().flatten().kthvalue(int(W.numel() * (0.3 + 0.05 * lvl))).values
            torch.save(torch.where(W.abs() > thr, W, torch.zeros_like(W)), f"{tmp}/sparse/{n}/{lvl}.pth")

for sp, target in [("quant", 3), ("sparse", 0)]:
    # float64 so the finite-difference check is limited by the method, not by rounding
    model = AutoModelForCausalLM.from_pretrained(f"{tmp}/model", torch_dtype=torch.float64).eval()
    model.config.use_cache = False
    space = els.LevelSpace(model, f"{tmp}/{sp}", sp, target, None)
    calib = [torch.randint(0, 256, (1, 128)) for _ in range(4)]
    with torch.no_grad():
        tl = [model(x).logits for x in calib]
    loader = els.WeightLoader(model, space, f"{tmp}/{sp}", 1.0)
    random.seed(1)
    parent = space.random_config(10)
    # grad on ALL calibration tokens, so prediction and measurement use the same data
    sur = GradientSurrogate(model, space, loader, calib, tl, grad_tokens=10 ** 9, refresh_every=5)
    fo = GradientSurrogate(model, space, loader, calib, tl, grad_tokens=10 ** 9, second_order=False)  # first order only
    loader.load(parent)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    sur.refresh(parent, 0)
    untouched = all(torch.equal(before[n], p) for n, p in model.named_parameters()) \
        and all(not p.requires_grad or p.grad is None for p in model.parameters())

    kl0 = compute_kl_div(model, calib, tl)
    # (a) single-layer moves
    singles, pred1, meas1 = [], [], []
    for i in range(space.n):
        for k in (parent[i] - 1, parent[i] + 1):
            if k in space.levels[i]:
                c = list(parent); c[i] = k
                singles.append(c)
    for c in singles:
        loader.load(c)
        meas1.append(compute_kl_div(model, calib, tl) - kl0)
    pred1 = list(sur.predict(singles))
    # (b) real mutations (1-3 swaps)
    random.seed(2)
    muts = []
    while len(muts) < 40:
        c = space.mutate(parent)
        if c != parent and c not in muts:
            muts.append(c)
    meas2 = []
    for c in muts:
        loader.load(c)
        meas2.append(compute_kl_div(model, calib, tl) - kl0)
    pred2 = list(sur.predict(muts))
    fo.refresh(parent, 0)
    r1_fo, r2_fo = spearman(list(fo.predict(singles)), meas1), spearman(list(fo.predict(muts)), meas2)
    r1, r2 = spearman(pred1, meas1), spearman(pred2, meas2)
    # regression on measured scores: learn from the single-layer moves, predict the (unseen) mutations
    sur.min_samples = 8
    sur.add_batch(singles, [kl0 + m for m in meas1])
    sur.fit()
    r_reg = spearman(list(sur.predict(muts)), meas2)
    rel = np.median([abs(p - m) / max(1e-12, abs(m)) for p, m in zip(pred1, meas1)])
    print(f"  {sp:6s} parent KL={kl0:.4f}  single-layer moves: Spearman {r1:.3f} (first order only {r1_fo:.3f}), "
          f"median rel. error {rel:.2f}  |  mutations: Spearman {r2:.3f} (first order only {r2_fo:.3f})  |  "
          f"lambda fallbacks {sur.lambda_fallbacks}/{space.n}  |  model untouched: {untouched}")
    print(f"         regression on measured single moves -> unseen mutations: Spearman {r_reg:.3f}  coef {np.round(sur.w, 5)}")
    # exactness of the first-order term: central finite difference along W_p -> W_k
    errs = []
    for (c, _) in list(zip(singles, meas1))[:8]:
        i = next(j for j in range(space.n) if c[j] != parent[j]); k = c[i]
        loader.load(parent)
        w_p = sur.params[i].data.clone(); d = loader._get(i, k) - w_p
        eps, kl = 0.2, []
        for sgn in (1, -1):
            sur.params[i].data.copy_(w_p + sgn * eps * d)
            kl.append(compute_kl_div(model, calib, tl))
        sur.params[i].data.copy_(w_p)
        fd = (kl[0] - kl[1]) / (2 * eps)
        errs.append(abs(fd - sur.lin[(i, k)]) / max(1e-12, abs(fd)))
    print(f"         first-order term vs finite difference: median relative error {np.median(errs):.1e}")
    assert untouched, "gradient pass changed the model"
    assert np.median(errs) < 0.05, "gradient term does not match the finite-difference derivative"

# ---- 3. end to end through main(), data loading stubbed with random tokens
def fake_get_data(name, tokens, seq, tok, train=True):
    g = torch.Generator().manual_seed(hash((name, train)) % 1000)
    return [torch.randint(0, 256, (1, seq), generator=g) for _ in range(max(1, tokens // seq))]

class FakeTok:
    pass

els.get_data = fake_get_data
els.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: FakeTok())
for sp in ["quant", "sparse"]:
    out = f"{tmp}/run_{sp}.json"
    sys.argv = ["evo_level_search.py", "--space", sp, "--weights_path", f"{tmp}/{sp}", "--model_name_or_path", f"{tmp}/model",
                "--dtype", "float32", "--calibration_tokens", "1024", "--calibration_sequence_length", "128",
                "--heldout_tokens", "256", "--eval_tokens", "256", "--eval_sequence_length", "128",
                "--offspring", "8", "--surrogate_pool", "24", "--tokens_per_selection", "128", "512",
                "--initial_tokens", "128", "--progress_tokens", "256", "--generations", "12",
                "--prefix_cache", "--surrogate", "--surrogate_type", "grad", "--grad_tokens", "256",
                "--grad_refresh_every", "5", "--archive_every", "4", "--restart_patience", "8", "--stats_path", out]
    els.main()
    s = json.load(open(out))["summary"]
    print(f"  {sp:6s} end-to-end: {s['generations_completed']} gens, {s['grad_refreshes']} refreshes, "
          f"Spearman {s['surrogate_mean_spearman_stage1']}, final mean level {s['final_mean_level']:.3f}")
    assert s["grad_refreshes"] >= 2
print("PASS: gradient surrogate")
