"""SNES - Separable Natural Evolution Strategies (Schaul, Glasmachers & Schmidhuber 2011).

Note on high dimensions: the default step-size learning rate is (3 + ln d) / (5 sqrt d),
about 0.012 for d = 59k (SD 1.5 token embeddings). Over the tens of generations of a
typical budget the per-coordinate sigma changes by only a few percent (within +-6% after
15 generations of popsize 16 at d = 59k), so the search is effectively a
fixed-step-size ES around a moving mean and ``sigma0`` dominates the results (see the
note in ``cmaes.py``). Raise ``lr_sigma`` explicitly if adaptation should matter.
"""

from __future__ import annotations

import math

import numpy as np

from ..registry import OPTIMIZERS
from .base import Optimizer, default_popsize, rank_utilities


@OPTIMIZERS.register("snes")
class SNES(Optimizer):
    param_names = ("sigma0", "popsize", "lr_mean", "lr_sigma", "antithetic")

    def __init__(self, dim, x0=None, seed=0, sigma0=0.2, popsize=None, lr_mean=1.0, lr_sigma=None,
                 antithetic=False, **kw):
        super().__init__(dim, x0, seed, **kw)
        self.popsize = int(popsize or default_popsize(dim))
        self.antithetic = bool(antithetic)
        if self.antithetic and self.popsize % 2:
            self.popsize += 1
        self.lr_mean = float(lr_mean)
        self.lr_sigma = float(lr_sigma) if lr_sigma is not None else (3 + math.log(dim)) / (5 * math.sqrt(dim))
        self.mean = self.x0.copy()
        self.sigma = np.full(self.dim, float(sigma0))
        self.utilities = rank_utilities(self.popsize)
        self._s = None

    def ask(self):
        if self.antithetic:
            half = self.rng.standard_normal((self.popsize // 2, self.dim))
            self._s = np.concatenate([half, -half])
        else:
            self._s = self.rng.standard_normal((self.popsize, self.dim))
        return self.mean + self.sigma * self._s

    def tell(self, X, fitness):
        order = np.argsort(-np.asarray(fitness))
        u = np.empty(self.popsize)
        u[order] = self.utilities
        s = self._s
        self.mean = self.mean + self.lr_mean * self.sigma * (u @ s)
        self.sigma = self.sigma * np.exp(0.5 * self.lr_sigma * (u @ (s ** 2 - 1)))
        self._track(X, fitness)

    @property
    def center(self):
        return self.mean

    def info(self):
        return {"sigma_mean": float(self.sigma.mean())}
