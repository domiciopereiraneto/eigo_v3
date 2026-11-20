"""Simple search baselines: random sampling and zero-order (pivot neighbourhood) search."""

from __future__ import annotations

import numpy as np

from ..registry import OPTIMIZERS
from .base import Optimizer


@OPTIMIZERS.register("random", "random_search", "random_sampling")
class RandomSearch(Optimizer):
    """Independent samples around x0: normal N(x0, sigma^2 I) or uniform in x0 +/- sigma."""

    param_names = ("sigma", "popsize", "distribution")

    def __init__(self, dim, x0=None, seed=0, sigma=0.2, popsize=16, distribution="normal", **kw):
        super().__init__(dim, x0, seed, **kw)
        if distribution not in ("normal", "uniform"):
            raise ValueError("random: distribution must be normal | uniform")
        self.sigma, self.popsize, self.distribution = float(sigma), int(popsize), distribution

    def ask(self):
        shape = (self.popsize, self.dim)
        if self.distribution == "normal":
            return self.x0 + self.sigma * self.rng.standard_normal(shape)
        return self.x0 + self.rng.uniform(-self.sigma, self.sigma, shape)

    def tell(self, X, fitness):
        self._track(np.asarray(X), np.asarray(fitness))


@OPTIMIZERS.register("zero_order", "zo", "zero_order_search")
class ZeroOrderSearch(Optimizer):
    """Zero-order search (Ma et al. 2025, "Inference-time scaling for diffusion
    models beyond scaling denoising steps"), applied to embeddings.

    Keep a pivot; sample ``popsize`` neighbours ``pivot + step_size * u``; move the
    pivot to the best neighbour (``accept: always`` = unconditionally, as in the paper;
    ``improve`` = only if it beats the pivot). A generation whose best neighbour does
    not beat the pivot is a failure, after which the step shrinks by ``step_decay``
    (1.0 = fixed radius, as in the paper).

    ``neighborhood``: ``sphere`` (default, as in the paper: u uniform on the sphere of
    radius sqrt(d)) or ``gaussian`` (u ~ N(0, I), same expected norm). The paper's
    neighbourhood radius is therefore lambda = step_size * sqrt(d): every neighbour
    lies at distance exactly lambda from the pivot (sphere), or about lambda (gaussian).
    The first generation also evaluates the pivot itself so its fitness is known.
    """

    param_names = ("step_size", "popsize", "neighborhood", "accept", "step_decay", "min_step")

    def __init__(self, dim, x0=None, seed=0, step_size=0.1, popsize=8, neighborhood="sphere",
                 accept="always", step_decay=1.0, min_step=1e-4, **kw):
        super().__init__(dim, x0, seed, **kw)
        if neighborhood not in ("gaussian", "sphere") or accept not in ("improve", "always"):
            raise ValueError("zero_order: neighborhood gaussian|sphere, accept improve|always")
        self.step_size, self.popsize = float(step_size), int(popsize)
        self.neighborhood, self.accept = neighborhood, accept
        self.step_decay, self.min_step = float(step_decay), float(min_step)
        self.pivot = self.x0.copy()
        self.pivot_f = None

    def ask(self):
        u = self.rng.standard_normal((self.popsize, self.dim))
        if self.neighborhood == "sphere":
            u *= np.sqrt(self.dim) / np.linalg.norm(u, axis=1, keepdims=True)
        X = self.pivot + self.step_size * u
        if self.pivot_f is None:
            X = np.concatenate([self.pivot[None], X])
        return X

    def tell(self, X, fitness):
        X, fitness = np.asarray(X, dtype=np.float64), np.asarray(fitness, dtype=np.float64)
        if self.pivot_f is None:
            self.pivot_f = float(fitness[0])
            Xn, fn = X[1:], fitness[1:]
        else:
            Xn, fn = X, fitness
        i = int(np.argmax(fn))
        improved = fn[i] > self.pivot_f
        if not improved:
            self.step_size = max(self.min_step, self.step_size * self.step_decay)
        if self.accept == "always" or improved:
            self.pivot, self.pivot_f = Xn[i].copy(), float(fn[i])
        self._track(X, fitness)

    @property
    def center(self):
        return self.pivot

    def generation_sizes(self):
        return self.popsize + 1, self.popsize  # the first generation also evaluates the pivot

    def info(self):
        return {"step_size": self.step_size, "pivot_fitness": self.pivot_f}
