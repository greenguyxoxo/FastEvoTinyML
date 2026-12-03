"""
Online surrogate pre-screen for EvoPress (FastEvo, Route 1).

Each generation, a larger pool of offspring is generated. The surrogate predicts
their fitness from the drop configuration alone (no forward pass) and keeps the
`offspring` most promising for normal (prefix-cached) evaluation. A random
`explore_frac` of the evaluation slots goes to candidates the surrogate rejected,
so its mistakes still produce training data and can be measured.

Model
-----
Ridge regression on the binary drop mask (one feature per attn / mlp sublayer),
predicting log-fitness. Every fitness measured during the search is a training
point. Scores from different selection calls use different random minibatches,
so each call has its own offset ("this minibatch is harder"). We remove it by
centering features and targets within each call (a fixed-effects regression):
the model only learns *relative* differences between configs, which is all a
ranking needs.

The model is refit from scratch each generation. It has ~64 parameters and at
most a few thousand rows, so fitting takes milliseconds.
"""

import math
import random
from typing import List, Optional

import numpy as np


def config_features(cfg: dict) -> np.ndarray:
    return np.array([float(x) for x in cfg["attn"]] + [float(x) for x in cfg["mlp"]], dtype=np.float64)


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


class OnlineSurrogate:
    def __init__(self, alpha: float = 1.0, min_samples: int = 64, log_target: bool = True, features_fn=None):
        self.features_fn = features_fn or config_features
        self.alpha = alpha
        self.min_samples = min_samples
        self.log_target = log_target
        self.groups = []  # list of (X [n,d], y [n], weight) per selection call
        self.w: Optional[np.ndarray] = None
        self.n_samples = 0

    # ----------------------------------------------------------------- data
    def _target(self, f: float) -> float:
        # log: KL differences are multiplicative; disabled with --invert_fitness (negative fitness)
        if self.log_target:
            return math.log(max(f, 1e-12))
        return f

    def add_batch(self, candidates: List[dict], fitnesses: List[float], weight: float = 1.0):
        """One selection call = one group (same minibatch). Groups of size 1 carry no relative information."""
        if len(candidates) < 2:
            return
        X = np.stack([self.features_fn(c) for c in candidates])
        y = np.array([self._target(f) for f in fitnesses])
        self.groups.append((X, y, weight))
        self.n_samples += len(candidates)

    # ---------------------------------------------------------------- model
    @property
    def ready(self) -> bool:
        return self.n_samples >= self.min_samples

    def fit(self):
        if not self.groups:
            return
        Xs, ys, ws = [], [], []
        for X, y, wt in self.groups:
            Xs.append(X - X.mean(0, keepdims=True))
            ys.append(y - y.mean())
            ws.append(np.full(len(y), wt))
        X = np.concatenate(Xs)
        y = np.concatenate(ys)
        sw = np.sqrt(np.concatenate(ws))[:, None]
        Xw, yw = X * sw, y * sw[:, 0]
        d = X.shape[1]
        self.w = np.linalg.solve(Xw.T @ Xw + self.alpha * np.eye(d), Xw.T @ yw)

    def predict(self, candidates: List[dict]) -> np.ndarray:
        """Relative predicted (log-)fitness; lower = better. Only differences are meaningful."""
        X = np.stack([self.features_fn(c) for c in candidates])
        if self.w is None:
            return np.zeros(len(candidates))
        return X @ self.w

    # ------------------------------------------------------------ screening
    def screen(self, pool: List[dict], k: int, explore_frac: float):
        """Pick k of pool. Returns (chosen, is_explore flags, predictions for chosen, info)."""
        if len(pool) <= k or not self.ready:
            chosen = pool[:k]  # pool is generated in random order: same as no surrogate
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
        return chosen, flags, preds[ids], {"active": True, "pool": len(pool), "rejected": len(pool) - n_exploit}
