"""
Gradient-based surrogate for level search (quantization bit-widths / sparsity levels).

Idea (first-order Taylor, as in the per-layer gradients of RCO, Helcig & Alistarh 2026):
at the parent configuration p, with weights W_i^{p_i} loaded, one forward+backward pass of the
calibration KL gives G_i = dKL/dW_i for every compressed linear layer. Switching layer i from
level p_i to level k then changes the KL by approximately

    s[i][k] = < G_i , W_i^k - W_i^{p_i} >

and a candidate's predicted change is the sum over the layers it changes (first order = additive).
One gradient pass therefore scores every possible move at once, from the model itself, instead of
learning a regression from noisy minibatch scores (the ridge surrogate, whose Spearman was ~0.02 in
quantization).

Cost per refresh: one forward+backward on `grad_tokens` tokens (charged to the forward budget as
3 block-forwards per block per sequence) + reading the +-1 level neighbours of every layer to take
the inner products. Gradients are accumulated per layer on the CPU, so GPU memory stays at
model + activations of one sequence. Entries further than one level from the refresh-time parent
are extrapolated from the +-1 entry; the terms are refreshed every few generations.

Why not first order alone: the loss is KL to the DENSE model, whose gradient vanishes at the dense
weights, so near it the curvature term is as large as the linear one (on a test model: Spearman 0.34
first order only). Each move therefore gets two terms per layer,

    lin  = < G_i , dW >                 (first order, includes cross-layer effects through G)
    quad = || X_i dW^T ||^2             (curvature in the metric of the layer's inputs X_i)

and a candidate is described by 8 numbers: the summed lin, and the summed quad per layer type
(q,k,v,o,gate,up,down). A small ridge regression on the measured selection scores (fixed effects per
selection call, recent `window` calls only) learns how to weigh them: 8 coefficients instead of the
224 per-layer coefficients the plain ridge surrogate had to learn from noise. Until it has
`min_samples` measurements, a self-calibrated prior is used: lin + lambda_i/2 * quad with
lambda_i = <G_i, W_p - W_dense> / ||X_i (W_p - W_dense)^T||^2 (exact for a block-diagonal quadratic KL).
"""

import random
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F


class GradientSurrogate:
    def __init__(self, model, space, loader, calibration_data, target_logits, grad_tokens=4096,
                 refresh_every=10, loss_scale=1024.0, second_order=True, window=40, min_samples=64, alpha=1e-3,
                 mode="regression"):
        self.model, self.space, self.loader = model, space, loader
        self.data, self.targets = calibration_data, target_logits
        self.grad_tokens = grad_tokens
        self.refresh_every = refresh_every
        self.loss_scale = loss_scale
        self.second_order = second_order
        assert mode in ("first", "prior", "regression")
        self.mode = mode  # first: lin only; prior: lin + lambda/2*quad; regression: learned weights (prior until fitted)
        if mode == "first":
            self.second_order = False
        self.lambda_fallbacks = 0
        self.kind_of = [n.split(".")[-1] for n in space.names]
        self.kinds = sorted(set(self.kind_of))
        self.kind_idx = {t: j for j, t in enumerate(self.kinds)}
        self.lin, self.quad = {}, {}
        self.groups, self.window, self.min_samples, self.alpha = [], window, min_samples, alpha
        self.w, self.fits, self.n_samples = None, 0, 0
        self.params = [m.weight for m in loader.modules]
        # dense (uncompressed) weights, kept on the CPU: the curvature term needs the error W - W_dense
        assert all(st is None for st in loader.state), "construct the surrogate before any compressed weight is loaded"
        self.dense = [p.detach().to("cpu", copy=True) for p in self.params]
        self.lambdas = None
        self.anchor = None        # parent config at the last refresh
        self.refreshes = 0
        self.refresh_time = 0.0
        self.sequences_used = 0
        self.last_refresh_gen = None
        self.ready = False

    # ------------------------------------------------------------------ gradient
    def _sample(self):
        ids, used = [], 0
        order = random.sample(range(len(self.data)), len(self.data))
        for i in order:
            if used >= self.grad_tokens:
                break
            ids.append(i)
            used += self.data[i].shape[1]
        return ids

    def _accumulate_grads(self, ids):
        """Per-layer gradient (mean KL per token) and layer inputs over the sampled sequences, kept on the CPU."""
        device = self.params[0].device
        acc = [None] * len(self.params)
        inputs = [[] for _ in self.params]
        handles = []

        def make_pre_hook(idx):
            def pre_hook(mod, args):
                x = args[0].detach()
                inputs[idx].append(x.reshape(-1, x.shape[-1])[:-1].to("cpu", torch.float16))  # last position has no target
            return pre_hook

        for idx, m in enumerate(self.loader.modules):
            handles.append(m.register_forward_pre_hook(make_pre_hook(idx)))
        scale = self.loss_scale

        def make_hook(idx):
            def hook(p):
                g = p.grad.detach().float().cpu()
                if acc[idx] is None:
                    acc[idx] = g
                else:
                    acc[idx].add_(g)
                p.grad = None
            return hook

        req = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)
        for idx, p in enumerate(self.params):
            p.requires_grad_(True)
            handles.append(p.register_post_accumulate_grad_hook(make_hook(idx)))
        total_tokens = 0
        try:
            with torch.enable_grad():
                for i in ids:
                    x = self.data[i].to(device)
                    t = self.targets[i].to(device)
                    logits = self.model(x).logits[:, :-1, :].float()
                    tgt = t[:, :-1, :].float()
                    n = logits.shape[1]
                    # KL(target || model), summed over tokens here; averaged after accumulation
                    loss = F.kl_div(logits.reshape(-1, logits.size(-1)).log_softmax(-1),
                                    tgt.reshape(-1, tgt.size(-1)).log_softmax(-1),
                                    log_target=True, reduction="sum")
                    (loss * scale / self.grad_tokens).backward()
                    total_tokens += n
                    del logits, tgt, loss
        finally:
            for h in handles:
                h.remove()
            for p, r in zip(self.model.parameters(), req):
                p.requires_grad_(r)
                p.grad = None
        # undo the scaling, normalise per token actually used
        norm = self.grad_tokens / (scale * max(1, total_tokens))
        for a in acc:
            if a is not None:
                a.mul_(norm)
        return acc, inputs

    @torch.no_grad()
    def refresh(self, parent, gen_id):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.loader.load(parent)
        ids = self._sample()
        acc, inputs = self._accumulate_grads(ids)
        if any(a is not None and not torch.isfinite(a).all() for a in acc):
            print("[grad-surrogate] non-finite gradient, retrying with a smaller loss scale")
            self.loss_scale /= 64
            acc, inputs = self._accumulate_grads(ids)
        device = self.params[0].device
        lin, quad, lam_raw = {}, {}, [None] * self.space.n
        for i in range(self.space.n):
            if acc[i] is None:
                continue
            G = acc[i].to(device)
            X = torch.cat(inputs[i]).to(device).float()
            w_cur = self.params[i].data.float()
            e_p = w_cur - self.dense[i].to(device).float()
            q_p = self._sqnorm(X, e_p)
            if q_p > 0:
                lam_raw[i] = float((G * e_p).sum()) / q_p
            for k in (parent[i] - 1, parent[i] + 1):
                if k in self.space.levels[i]:
                    d = self.loader._get(i, k).to(device, non_blocking=True).float() - w_cur
                    lin[(i, k)] = float((G * d).sum())
                    quad[(i, k)] = self._sqnorm(X, d)
                    del d
            del G, X, w_cur, e_p
            inputs[i] = None
        # prior curvature per layer (used until the regression has data): lambda_i = <G_i, e_p> / ||X e_p^T||^2,
        # exact for a block-diagonal quadratic KL; non-positive estimates fall back to the median of the layer type
        med = {}
        for t in self.kinds:
            v = [l for l, kk in zip(lam_raw, self.kind_of) if kk == t and l is not None and l > 0]
            med[t] = float(np.median(v)) if v else 0.0
        self.lambdas = [l if (l is not None and l > 0) else med[self.kind_of[i]] for i, l in enumerate(lam_raw)]
        self.lambda_fallbacks = sum(1 for l in lam_raw if not (l is not None and l > 0))
        self.lin, self.quad, self.anchor = lin, quad, list(parent)
        self.refreshes += 1
        self.sequences_used += len(ids)
        self.last_refresh_gen = gen_id
        self.ready = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        self.refresh_time += dt
        return len(ids), dt

    @staticmethod
    def _sqnorm(X, d, chunk=2048):
        """||X d^T||_F^2 summed over tokens (X: tokens x d_in, d: d_out x d_in)."""
        tot = 0.0
        for s in range(0, X.shape[0], chunk):
            tot += float((X[s:s + chunk] @ d.t()).pow(2).sum())
        return tot

    def needs_refresh(self, gen_id):
        return self.last_refresh_gen is None or gen_id - self.last_refresh_gen >= self.refresh_every

    # --------------------------------------------------------------- prediction
    def _terms(self, i, k):
        """(first-order, curvature) terms for moving layer i from the refresh-time level to level k."""
        a = self.anchor[i]
        if k == a:
            return 0.0, 0.0
        if (i, k) in self.lin:
            return self.lin[(i, k)], self.quad[(i, k)]
        # beyond +-1: extrapolate the +-1 entry (linear term linearly, curvature quadratically)
        key = (i, a + (1 if k > a else -1))
        if key not in self.lin:
            return 0.0, 0.0
        n = abs(k - a)
        return n * self.lin[key], n * n * self.quad[key]

    def features(self, c):
        """[sum of first-order terms, curvature sum per layer type] relative to the refresh-time parent."""
        f = np.zeros(1 + len(self.kinds))
        for i, (k, a) in enumerate(zip(c, self.anchor)):
            if k != a:
                l, q = self._terms(i, k)
                f[0] += l
                f[1 + self.kind_idx[self.kind_of[i]]] += q
        return f

    def prior(self, c):
        """Self-calibrated second-order prediction (no regression): sum of lin + lambda_i/2 * quad."""
        s = 0.0
        for i, (k, a) in enumerate(zip(c, self.anchor)):
            if k != a:
                l, q = self._terms(i, k)
                s += l + (0.5 * self.lambdas[i] * q if (self.second_order and self.mode != "first") else 0.0)
        return s

    # ------------------------------------------------- regression on measured scores
    def add_batch(self, candidates, fitnesses):
        """One selection call (same minibatch): features are frozen at measurement time."""
        if self.mode != "regression" or not self.ready or len(candidates) < 2:
            return
        X = np.stack([self.features(c) for c in candidates])
        y = np.asarray(fitnesses, dtype=np.float64)
        self.groups.append((X - X.mean(0, keepdims=True), y - y.mean()))
        self.groups = self.groups[-self.window:]
        self.n_samples += len(candidates)

    def fit(self):
        n = sum(len(y) for _, y in self.groups)
        if n < self.min_samples:
            self.w = None
            return
        X = np.concatenate([g[0] for g in self.groups])
        y = np.concatenate([g[1] for g in self.groups])
        sd = X.std(0)
        sd[sd == 0] = 1.0
        Z = X / sd
        w = np.linalg.solve(Z.T @ Z + self.alpha * len(y) * np.eye(Z.shape[1]), Z.T @ y)
        self.w = w / sd
        self.fits += 1

    def predict(self, candidates: List[list]) -> np.ndarray:
        """Predicted KL change relative to the refresh-time parent (lower = better); only differences matter."""
        if self.mode == "regression" and self.w is not None:
            return np.stack([self.features(c) for c in candidates]) @ self.w
        return np.array([self.prior(c) for c in candidates])

    def screen(self, pool, k, explore_frac):
        """Same interface as OnlineSurrogate.screen."""
        if len(pool) <= k or not self.ready:
            chosen = pool[:k]
            return chosen, [False] * len(chosen), None, {"active": False}
        preds = self.predict(pool)
        order = list(np.argsort(preds))
        n_explore = int(round(explore_frac * k))
        n_exploit = k - n_explore
        exploit_ids = order[:n_exploit]
        rejected = order[n_exploit:]
        explore_ids = random.sample(rejected, min(n_explore, len(rejected)))
        ids = list(exploit_ids) + list(explore_ids)
        chosen = [pool[i] for i in ids]
        flags = [False] * len(exploit_ids) + [True] * len(explore_ids)
        mode = "regression" if (self.mode == "regression" and self.w is not None) else ("first" if self.mode == "first" else "prior")
        return chosen, flags, preds[ids], {"active": True, "pool": len(pool), "rejected": len(pool) - n_exploit, "mode": mode}
