"""Bayesian optimization of the hardware-in-the-loop study."""

import numpy as np
from casa_os.bo import SpaceBO


class HILSpaceBO(SpaceBO):

    def __init__(self, param_space, seed=0, n_init=6, pool=1500):
        super().__init__(param_space, seed=seed, n_init=n_init, pool=pool)
        self.seed = int(seed)
        self.k_ask = 0
        self._stale = True

    def _random_from(self, rng):
        p = {}
        for pr in self.space:
            if pr["type"] == "categorical":
                p[pr["name"]] = pr["options"][rng.randint(len(pr["options"]))]
            else:
                p[pr["name"]] = float(rng.uniform(float(pr["low"]), float(pr["high"])))
        return p

    def _fit(self):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern
        from sklearn.gaussian_process.kernels import ConstantKernel
        from sklearn.gaussian_process.kernels import WhiteKernel

        k = ConstantKernel(1.0, (0.01, 1000.0)) * Matern(
            length_scale=[0.5] * self._dim, nu=2.5, length_scale_bounds=(0.01, 100.0)
        ) + WhiteKernel(1.0, (0.001, 1000.0))
        gp = GaussianProcessRegressor(
            kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=self.seed % (1 << 30)
        )
        gp.fit(np.array(self.X), np.array(self.y))
        self._gp = gp

    def observe(self, params, y):
        self.X.append(self._encode(params))
        self.y.append(float(y))
        self.P.append(dict(params))
        self._stale = True

    def _refresh(self):
        if self._stale and len(self.y) >= self.n_init:
            try:
                self._fit()
            except Exception:
                self._gp = None
        self._stale = False

    def suggest(self):
        k = self.k_ask
        self.k_ask += 1
        if self._init_queue:
            return self._init_queue.pop(0)
        self._refresh()
        rng = np.random.RandomState([self.seed % (1 << 31), k])
        if self._gp is None:
            return self._random_from(rng)
        cand = [self._random_from(rng) for _ in range(self.pool)]
        ei = self._ei(np.array([self._encode(p) for p in cand]), best=float(np.max(self.y)))
        return cand[int(np.argmax(ei))]

    def recommend(self):
        self._refresh()
        return super().recommend()
