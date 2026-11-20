"""CMA-ES (full covariance, via pycma) and sep-CMA-ES (diagonal, own implementation).

Note on high dimensions: the learning rates of the step size (c_sigma ~ mu_eff / d) and
of the covariance (c_1, c_mu ~ 1/d^2, or ~ 1/d for sep-CMA-ES) shrink with the
dimension. For raw prompt embeddings (d ~ 10^4-10^5) and the short budgets used here
(tens of generations), sigma and C barely move from their initial values: the method
behaves like a (mu/mu_w, lambda)-ES with a fixed isotropic step size, and ``sigma0``
dominates the results. Example, sep-CMA-ES at d = 59,136 (SD 1.5), popsize 16:
c_sigma = 1.2e-4, c_1 = 1.1e-5, c_mu = 3.4e-5, so over 15 generations sigma can change
by at most a factor 1.002 and C stays at 1.000. Tune ``sigma0`` (and consider
``search_space.projection_dim``) rather than expecting the adaptation to correct it.

Bounds (``search_space.bound``): CMA-ES passes them to pycma (``BoundTransform``);
sep-CMA-ES evaluates the repaired (clipped) sample, updates with the unrepaired one and
penalises the fitness by ``bound_penalty * ||x - repair(x)||^2`` (Hansen et al. 2009).
In both cases ``ask`` returns feasible points, so nothing is clipped silently later.
"""

from __future__ import annotations

import math

import numpy as np

from ..registry import OPTIMIZERS
from .base import Optimizer, default_popsize


class _GeneratorRandn:
    """Picklable ``randn`` for pycma that draws from our own numpy Generator."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def __call__(self, *shape):
        return self.rng.standard_normal(shape)


@OPTIMIZERS.register("cmaes", "cma")
class CMAES(Optimizer):
    """Standard CMA-ES (Hansen & Ostermeier 2001) through pycma.

    Full covariance costs O(d^2) memory and O(d^2..d^3) time per generation, so
    it is limited to ``max_dim`` (use ``search_space.projection_dim`` or
    ``sep_cmaes`` for raw embedding dimensions).
    """

    param_names = ("sigma0", "popsize", "max_dim", "cma_options")
    handles_bounds = True

    def __init__(self, dim, x0=None, seed=0, sigma0=0.2, popsize=None, max_dim=4096, cma_options=None, **kw):
        super().__init__(dim, x0, seed, **kw)
        import cma

        if dim > max_dim:
            raise ValueError(f"Full CMA-ES on d={dim} needs a {dim}x{dim} covariance. Use sep_cmaes, set "
                             f"search_space.projection_dim, or raise optimizer.params.max_dim (now {max_dim}).")
        opts = {"popsize": popsize or default_popsize(dim), "seed": seed + 1, "verbose": -9,
                "randn": _GeneratorRandn(self.rng), "CMA_diagonal": False}
        if self.bound is not None:
            opts["bounds"] = [-self.bound, self.bound]
        opts.update(cma_options or {})
        self.es = cma.CMAEvolutionStrategy(self.x0.tolist(), float(sigma0), opts)
        self.popsize = self.es.popsize

    def ask(self):
        self._asked = np.asarray(self.es.ask(), dtype=np.float64)
        return self._asked

    def tell(self, X, fitness):
        self.es.tell([np.asarray(x) for x in X], (-np.asarray(fitness, dtype=np.float64)).tolist())
        self._track(X, fitness)

    @property
    def center(self):
        if self.bound is not None:  # phenotype of the mean (inside the bounds)
            return np.asarray(self.es.result.xfavorite, dtype=np.float64)
        return np.asarray(self.es.mean)

    def stop(self):
        return bool(self.es.stop())

    def info(self):
        return {"sigma": float(self.es.sigma)}


@OPTIMIZERS.register("sep_cmaes", "sepcma", "sep-cma-es")
class SepCMAES(Optimizer):
    """sep-CMA-ES (Ros & Hansen 2008): CMA-ES restricted to a diagonal covariance,
    with the learning rates scaled up by (d+2)/3. O(d) memory and time."""

    param_names = ("sigma0", "popsize", "bound_penalty")
    handles_bounds = True

    def __init__(self, dim, x0=None, seed=0, sigma0=0.2, popsize=None, bound_penalty=1.0, **kw):
        super().__init__(dim, x0, seed, **kw)
        self.bound_penalty = float(bound_penalty)
        self._raw = None
        n = self.dim
        self.lam = int(popsize or default_popsize(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mueff = 1.0 / np.sum(self.weights ** 2)
        mueff = self.mueff
        self.cs = (mueff + 2) / (n + mueff + 5)
        self.ds = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        factor = (n + 2) / 3.0
        self.c1 = min(1.0, c1 * factor)
        self.cmu = min(1.0 - self.c1, cmu * factor)
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.mean = self.x0.copy()
        self.sigma = float(sigma0)
        self.C = np.ones(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.popsize = self.lam

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.dim))
        X = self.mean + self.sigma * z * np.sqrt(self.C)
        if self.bound is None:
            return X
        self._raw = X  # unrepaired samples drive the update
        return np.clip(X, -self.bound, self.bound)

    def tell(self, X, fitness):
        X = np.asarray(X, dtype=np.float64)
        fitness = np.asarray(fitness, dtype=np.float64)
        evaluated, rank_f = X, fitness
        if self.bound is not None and self._raw is not None and self._raw.shape == X.shape:
            violation = np.sum((self._raw - X) ** 2, axis=1)
            rank_f = fitness - self.bound_penalty * violation
            X = self._raw
        order = np.argsort(-rank_f)[: self.mu]
        y = (X[order] - self.mean) / self.sigma
        yw = self.weights @ y
        self.mean = self.mean + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * yw / np.sqrt(self.C)
        gen = self.generation + 1
        ps_norm = np.linalg.norm(self.ps)
        hsig = ps_norm / math.sqrt(1 - (1 - self.cs) ** (2 * gen)) / self.chi_n < 1.4 + 2 / (self.dim + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = self.weights @ (y ** 2)
        self.C = ((1 - self.c1 - self.cmu + (1 - hsig) * self.c1 * self.cc * (2 - self.cc)) * self.C
                  + self.c1 * self.pc ** 2 + self.cmu * rank_mu)
        self.sigma *= math.exp(min(1.0, (self.cs / self.ds) * (ps_norm / self.chi_n - 1)))
        self._raw = None
        self._track(evaluated, fitness)

    @property
    def center(self):
        return self.mean if self.bound is None else np.clip(self.mean, -self.bound, self.bound)

    def stop(self):
        return not np.isfinite(self.sigma) or self.sigma * np.sqrt(self.C.max()) < 1e-12

    def info(self):
        return {"sigma": self.sigma, "mean_std": float(self.sigma * np.sqrt(self.C).mean())}
