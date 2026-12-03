"""
Exactness of prefix caching for quantization / sparsity level configs (weights swapped per candidate).
Builds a tiny random Llama and fake level databases in a temp folder; no download needed.

    python -m tests.test_level_cache
"""
import os, random, re, tempfile
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

import evo_level_search as els
from src.model_utils import get_layers
from src.prefix_cache import PrefixCacheStats

tmp = tempfile.mkdtemp()
torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).save_pretrained(f"{tmp}/model")
base = AutoModelForCausalLM.from_pretrained(f"{tmp}/model")
for n, mod in base.named_modules():
    if re.match(r".*layers.*((q|k|v|o|gate|up|down)_proj)$", n):
        W = mod.weight.data
        for bits in [2, 3, 4]:
            os.makedirs(f"{tmp}/quant/{n}", exist_ok=True)
            torch.save(W + torch.randn_like(W) * W.std() * 2.0 ** (-bits), f"{tmp}/quant/{n}/{bits}.pth")
        for lvl in [-1, 0, 1]:
            os.makedirs(f"{tmp}/sparse/{n}", exist_ok=True)
            thr = W.abs().flatten().kthvalue(int(W.numel() * (0.5 + 0.1 * lvl))).values
            torch.save(torch.where(W.abs() > thr, W, torch.zeros_like(W)), f"{tmp}/sparse/{n}/{lvl}.pth")

for sp, target in [("quant", 3), ("sparse", 0)]:
    for use_cache in [False, True]:  # caching must be exact whatever model.config.use_cache says
        model = AutoModelForCausalLM.from_pretrained(f"{tmp}/model").eval()
        model.config.use_cache = use_cache
        layers = get_layers(model)
        space = els.LevelSpace(model, f"{tmp}/{sp}", sp, target, None)
        calib = [torch.randint(0, 256, (1, 96)) for _ in range(5)]
        with torch.no_grad():
            tl = [model(x).logits for x in calib]
        loader = els.WeightLoader(model, space, f"{tmp}/{sp}", 1.0)
        random.seed(1)
        parent = space.random_config(12)
        cands = [space.mutate(parent) for _ in range(10)] + [parent]
        random.seed(3); a, fa = els.selection(model, layers, loader, space, cands, len(cands), calib, tl, 250)
        st = PrefixCacheStats()
        random.seed(3); b, fb = els.selection(model, layers, loader, space, cands, len(cands), calib, tl, 250,
                                              reference=[parent], prefix_cache=True, stats=st, stage_tag="test")
        da = dict(zip(map(str, a), fa))
        diff = max(abs(da[str(c)] - f) for c, f in zip(b, fb))
        ok = diff <= 1e-6 and [str(x) for x in a] == [str(x) for x in b]
        print(f"  {sp:6s} use_cache={use_cache!s:5s} max|diff|={diff:.2e} same_ranking={ok} skip={100 * st.skip_rate:.1f}%")
        assert ok, "MISMATCH"
print("PASS: prefix caching is exact for level configs")
