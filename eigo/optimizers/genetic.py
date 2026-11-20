"""Real-valued genetic algorithm and CoSyNE.

Both are elitist and generational: after the first generation, ``ask`` only
returns the new (non-elite) individuals, so elites are never re-evaluated
(evaluations are deterministic given the fixed noise seeds).
"""

from __future__ import annotations

import numpy as np

from ..registry import OPTIMIZERS
from .base import Optimizer


def tournament(rng, fitness: np.ndarray, n: int, k: int) -> np.ndarray:
    """Indices of ``n`` tournament winners (size ``k``) from a population."""
    cand = rng.integers(0, len(fitness), size=(n, k))
    return cand[np.arange(n), np.argmax(fitness[cand], axis=1)]


def crossover(rng, a: np.ndarray, b: np.ndarray, kind: str, alpha: float = 0.5) -> np.ndarray:
    """Child genotypes from parent rows a, b (same shape (n, d))."""
    if kind == "uniform":
        return np.where(rng.random(a.shape) < 0.5, a, b)
    if kind == "one_point":
        cut = rng.integers(1, a.shape[1], size=(a.shape[0], 1)) if a.shape[1] > 1 else np.ones((a.shape[0], 1), int)
        return np.where(np.arange(a.shape[1])[None] < cut, a, b)
    if kind == "arithmetic":
        lam = rng.random((a.shape[0], 1))
        return lam * a + (1 - lam) * b
    if kind == "blend":  # BLX-alpha
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        span = hi - lo
        return rng.uniform(lo - alpha * span, hi + alpha * span)
    raise ValueError(f"Unknown crossover '{kind}' (uniform | one_point | arithmetic | blend)")


def gaussian_mutation(rng, X: np.ndarray, rate: float, std: float) -> np.ndarray:
    mask = rng.random(X.shape) < rate
    return X + mask * rng.normal(0.0, std, size=X.shape)


class _Elitist(Optimizer):
    def _init_population(self, popsize, init_std, include_x0):
        pop = self.x0 + init_std * self.rng.standard_normal((popsize, self.dim))
        if include_x0:
            pop[0] = self.x0
        return pop

    def _make_offspring(self, n: int) -> np.ndarray:
        raise NotImplementedError

    def ask(self):
        if self.fitness is None:  # first generation: evaluate everybody
            self._pending = self.population.copy()
        else:
            self._pending = self._make_offspring(self.popsize - self.n_elite)
        return self._pending

    def tell(self, X, fitness):
        X = np.asarray(X, dtype=np.float64)
        fitness = np.asarray(fitness, dtype=np.float64)
        if self.fitness is None:
            pop, fit = X, fitness
        else:
            elite = np.argsort(-self.fitness)[: self.n_elite]
            pop = np.concatenate([self.population[elite], X])
            fit = np.concatenate([self.fitness[elite], fitness])
        order = np.argsort(-fit)
        self.population, self.fitness = pop[order], fit[order]
        self._track(X, fitness)

    @property
    def center(self):
        return self.population[0] if self.fitness is not None else self.x0

    def info(self):
        if self.fitness is None:
            return {}
        return {"pop_diversity": float(self.population.std(axis=0).mean())}


@OPTIMIZERS.register("ga", "genetic")
class GeneticAlgorithm(_Elitist):
    """Generational real-coded GA: tournament selection, crossover, Gaussian
    mutation, ``elite`` best individuals copied unchanged."""

    param_names = ("popsize", "elite", "tournament_size", "crossover", "crossover_prob", "blend_alpha",
                   "mutation_rate", "mutation_std", "init_std", "include_x0")

    def __init__(self, dim, x0=None, seed=0, popsize=32, elite=2, tournament_size=3, crossover="uniform",
                 crossover_prob=0.9, blend_alpha=0.5, mutation_rate=0.1, mutation_std=0.1, init_std=0.2,
                 include_x0=False, **kw):
        super().__init__(dim, x0, seed, **kw)
        if not 0 <= elite < popsize:
            raise ValueError("ga: need 0 <= elite < popsize")
        self.popsize, self.n_elite = int(popsize), int(elite)
        self.tournament_size, self.crossover = int(tournament_size), crossover
        self.crossover_prob, self.blend_alpha = float(crossover_prob), float(blend_alpha)
        self.mutation_rate, self.mutation_std = float(mutation_rate), float(mutation_std)
        self.population = self._init_population(self.popsize, init_std, include_x0)
        self.fitness = None

    def _make_offspring(self, n):
        pa = self.population[tournament(self.rng, self.fitness, n, self.tournament_size)]
        pb = self.population[tournament(self.rng, self.fitness, n, self.tournament_size)]
        child = crossover(self.rng, pa, pb, self.crossover, self.blend_alpha)
        keep = self.rng.random((n, 1)) >= self.crossover_prob
        child = np.where(keep, pa, child)
        return gaussian_mutation(self.rng, child, self.mutation_rate, self.mutation_std)


@OPTIMIZERS.register("cosyne")
class CoSyNE(_Elitist):
    """CoSyNE - Cooperative Synapse NeuroEvolution (Gomez, Schmidhuber & Miikkulainen 2008).

    Each generation the top ``elite_ratio`` of the population is kept; the rest
    is replaced by offspring of the elite (crossover + mutation); then every
    coordinate (a "subpopulation") is permuted across the offspring rows, which
    recombines genes between individuals. ``permute_prob`` is the probability that
    an offspring entry takes part in its column's permutation (1.0 = permute all).
    Elites are never permuted, so their fitness stays valid without re-evaluation.
    """

    param_names = ("popsize", "elite_ratio", "tournament_size", "crossover", "mutation_rate", "mutation_std",
                   "init_std", "permute_prob", "include_x0")

    def __init__(self, dim, x0=None, seed=0, popsize=32, elite_ratio=0.25, tournament_size=2, crossover="one_point",
                 mutation_rate=0.3, mutation_std=0.1, init_std=0.2, permute_prob=1.0, include_x0=False, **kw):
        super().__init__(dim, x0, seed, **kw)
        self.popsize = int(popsize)
        self.n_elite = max(1, int(round(elite_ratio * self.popsize)))
        if self.n_elite >= self.popsize:
            raise ValueError("cosyne: elite_ratio leaves no offspring")
        if not 0.0 <= permute_prob <= 1.0:
            raise ValueError("cosyne: permute_prob must be in [0, 1]")
        self.tournament_size, self.crossover = int(tournament_size), crossover
        self.mutation_rate, self.mutation_std = float(mutation_rate), float(mutation_std)
        self.permute_prob = float(permute_prob)
        self.population = self._init_population(self.popsize, init_std, include_x0)
        self.fitness = None

    def _make_offspring(self, n):
        efit = self.fitness[: self.n_elite]
        elite = self.population[: self.n_elite]
        pa = elite[tournament(self.rng, efit, n, self.tournament_size)]
        pb = elite[tournament(self.rng, efit, n, self.tournament_size)]
        child = crossover(self.rng, pa, pb, self.crossover)
        child = gaussian_mutation(self.rng, child, self.mutation_rate, self.mutation_std)
        return self._permute(child)

    def _permute(self, child):
        n, d = child.shape
        if n < 2:
            return child
        marked = self.rng.random((n, d)) < self.permute_prob
        keys = self.rng.random((n, d))
        idx = np.broadcast_to(np.arange(n)[:, None], (n, d))
        # Per column: marked rows in index order (targets) receive the marked
        # rows in random order (sources); unmarked rows map to themselves.
        target = np.argsort(np.where(marked, idx, n + idx), axis=0, kind="stable")
        source = np.argsort(np.where(marked, keys, 2.0 + idx), axis=0, kind="stable")
        cols = np.broadcast_to(np.arange(d)[None], (n, d))
        out = np.empty_like(child)
        out[target, cols] = child[source, cols]
        return out
