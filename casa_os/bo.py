"""Bayesian optimization of experiment conditions."""

from __future__ import annotations
import numpy as np


class SpaceBO:

    def __init__(self, param_space, seed=0, n_init=6, pool=1500):
        self.space = param_space
        self.rng = np.random.RandomState(seed)
        self.n_init = n_init
        self.pool = pool
        (self.X, self.y, self.P) = ([], [], [])
        self._gp = None
        self._dim = sum(
            (len(p["options"]) if p["type"] == "categorical" else 1 for p in param_space)
        )
        self._init_queue = [self._random() for _ in range(n_init)]

    def _random(self):
        p = {}
        for pr in self.space:
            if pr["type"] == "categorical":
                p[pr["name"]] = pr["options"][self.rng.randint(len(pr["options"]))]
            else:
                p[pr["name"]] = float(self.rng.uniform(float(pr["low"]), float(pr["high"])))
        return p

    def _encode(self, params):
        x = []
        for pr in self.space:
            if pr["type"] == "categorical":
                oh = [0.0] * len(pr["options"])
                oh[pr["options"].index(params[pr["name"]])] = 1.0
                x += oh
            else:
                (lo, hi) = (float(pr["low"]), float(pr["high"]))
                x.append((float(params[pr["name"]]) - lo) / (hi - lo + 1e-12))
        return np.array(x, dtype=float)

    def _fit(self):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern
        from sklearn.gaussian_process.kernels import ConstantKernel
        from sklearn.gaussian_process.kernels import WhiteKernel

        k = ConstantKernel(1.0, (0.01, 1000.0)) * Matern(
            length_scale=[0.5] * self._dim, nu=2.5, length_scale_bounds=(0.01, 100.0)
        ) + WhiteKernel(1.0, (0.001, 1000.0))
        gp = GaussianProcessRegressor(
            kernel=k,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=int(self.rng.randint(1 << 30)),
        )
        gp.fit(np.array(self.X), np.array(self.y))
        self._gp = gp

    def _ei(self, Xc, best):
        from scipy.stats import norm

        (mu, sd) = self._gp.predict(Xc, return_std=True)
        sd = np.maximum(sd, 1e-09)
        z = (mu - best) / sd
        return (mu - best) * norm.cdf(z) + sd * norm.pdf(z)

    def suggest(self):
        if self._init_queue:
            return self._init_queue.pop(0)
        if self._gp is None:
            return self._random()
        cand = [self._random() for _ in range(self.pool)]
        ei = self._ei(np.array([self._encode(p) for p in cand]), best=float(np.max(self.y)))
        return cand[int(np.argmax(ei))]

    def observe(self, params, y):
        self.X.append(self._encode(params))
        self.y.append(float(y))
        self.P.append(dict(params))
        if len(self.y) >= self.n_init:
            try:
                self._fit()
            except Exception:
                self._gp = None

    def recommend(self):
        if not self.P:
            return None
        if self._gp is not None:
            mu = self._gp.predict(np.array(self.X))
            return dict(self.P[int(np.argmax(mu))])
        return dict(self.P[int(np.argmax(self.y))])
