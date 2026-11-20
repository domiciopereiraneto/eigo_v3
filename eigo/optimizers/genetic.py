"""Real-valued genetic algorithm, CoSyNE and an elitist CoSyNE variant.

``ga`` and ``cosyne_elitist`` are elitist and generational: after the first
generation ``ask`` only returns the new (non-elite) individuals, so elites are never
re-evaluated (evaluations are deterministic given the fixed noise seeds).
``cosyne`` follows Gomez et al. (2008): permutation also recombines the parents,
so the whole population is re-evaluated every generation.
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


def cauchy_mutation(rng, X: np.ndarray, rate: float, scale: float) -> np.ndarray:
    mask = rng.random(X.shape) < rate
    return X + mask * scale * rng.standard_cauchy(size=X.shape)


def permute_columns(rng, block: np.ndarray, prob) -> np.ndarray:
    """Independently per column, shuffle the entries marked with probability ``prob``
    (a scalar or an (n, 1) / (n, d) array) among themselves; unmarked entries stay."""
    n, d = block.shape
    if n < 2:
        return block.copy()
    marked = rng.random((n, d)) < prob
    keys = rng.random((n, d))
    idx = np.broadcast_to(np.arange(n)[:, None], (n, d))
    # Per column: marked rows in index order (targets) receive the marked rows in
    # random order (sources); unmarked rows map to themselves.
    target = np.argsort(np.where(marked, idx, n + idx), axis=0, kind="stable")
    source = np.argsort(np.where(marked, keys, 2.0 + idx), axis=0, kind="stable")
    cols = np.broadcast_to(np.arange(d)[None], (n, d))
    out = np.empty_like(block)
    out[target, cols] = block[source, cols]
    return out


class _Elitist(Optimizer):
    def _init_population(self, popsize, init_std, include_x0):
        pop = self.x0 + init_std * self.rng.standard_normal((popsize, self.dim))
        if include_x0:
            pop[0] = self.x0
        return pop

    def _make_offspring(self, n: int) -> np.ndarray:
        raise NotImplementedError

    def generation_sizes(self):
        return self.popsize, self.popsize - self.n_elite  # elites are not re-evaluated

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
        return {"pop_diversity": float(self.population.std(axis=0, ddof=1).mean())}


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


@OPTIMIZERS.register("cosyne_elitist")
class CoSyNEElitist(_Elitist):
    """Elitist CoSyNE variant (the pre-2.1 ``cosyne`` of eigo).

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
        return permute_columns(self.rng, child, self.permute_prob)


@OPTIMIZERS.register("cosyne")
class CoSyNE(Optimizer):
    """CoSyNE - Cooperative Synapse NeuroEvolution (Gomez, Schmidhuber & Miikkulainen 2008).

    The population is an (m, d) matrix whose column j is the subpopulation of weight j;
    row i is a complete genotype. Each generation (Algorithm 1 of the paper):

    1. evaluate all m genotypes (the whole population, every generation);
    2. sort by fitness; the top ``elite_ratio`` (25%) are the parents;
    3. parents produce as many offspring by 1-point crossover and Cauchy mutation
       (each weight mutated with probability ``mutation_rate`` = 0.3, scale
       ``mutation_scale``, alias ``mutation_std``); the offspring replace the worst rows, i.e. the worst
       weights of every subpopulation;
    4. every subpopulation is permuted among the non-offspring rows (elites
       included). Each weight joins its column's permutation with probability
       ``permute_prob``: a number in [0, 1], or ``"fitness"`` for
       p = 1 - (f - f_min) / (f_max - f_min) with f the fitness of the weight's
       genotype (the best genotype keeps its weights, the worst is fully permuted).
    """

    param_names = ("popsize", "elite_ratio", "mutation_rate", "mutation_scale", "mutation_std", "mutation",
                   "init_std", "permute_prob", "include_x0")

    def __init__(self, dim, x0=None, seed=0, popsize=32, elite_ratio=0.25, mutation_rate=0.3, mutation_scale=None,
                 mutation_std=None, mutation="cauchy", init_std=0.2, permute_prob="fitness", include_x0=False, **kw):
        super().__init__(dim, x0, seed, **kw)
        if mutation_scale is not None and mutation_std is not None:
            raise ValueError("cosyne: give mutation_scale or its alias mutation_std, not both")
        mutation_scale = next((v for v in (mutation_scale, mutation_std) if v is not None), 0.1)
        self.popsize = int(popsize)
        self.n_parents = max(2, int(round(elite_ratio * self.popsize)))
        if self.popsize - self.n_parents < 2:
            raise ValueError("cosyne: popsize too small for elite_ratio (need >= 2 non-offspring rows)")
        if mutation not in ("cauchy", "gaussian"):
            raise ValueError("cosyne: mutation must be cauchy | gaussian")
        if not (permute_prob == "fitness" or (isinstance(permute_prob, (int, float))
                                              and 0.0 <= float(permute_prob) <= 1.0)):
            raise ValueError("cosyne: permute_prob must be a number in [0, 1] or 'fitness'")
        self.mutation_rate, self.mutation_scale = float(mutation_rate), float(mutation_scale)
        self.mutation, self.permute_prob = mutation, permute_prob
        self.version = 2  # Gomez et al. 2008 (whole population re-evaluated)
        self.population = self.x0 + float(init_std) * self.rng.standard_normal((self.popsize, self.dim))
        if include_x0:
            self.population[0] = self.x0

    def ask(self):
        return self.population.copy()

    def _offspring(self, parents: np.ndarray, n: int) -> np.ndarray:
        kids = []
        while len(kids) < n:
            a, b = self.rng.choice(len(parents), size=2, replace=False)
            cut = int(self.rng.integers(1, self.dim)) if self.dim > 1 else 1
            pa, pb = parents[a], parents[b]
            kids.append(np.concatenate([pa[:cut], pb[cut:]]))
            kids.append(np.concatenate([pb[:cut], pa[cut:]]))
        child = np.stack(kids[:n])
        if self.mutation == "cauchy":
            return cauchy_mutation(self.rng, child, self.mutation_rate, self.mutation_scale)
        return gaussian_mutation(self.rng, child, self.mutation_rate, self.mutation_scale)

    def _permute(self, block: np.ndarray, prob=None) -> np.ndarray:
        """Per-column permutation of ``block`` (default probability: numeric
        ``permute_prob``, or 1.0 when it is fitness-based and no fitness is given)."""
        if prob is None:
            prob = 1.0 if self.permute_prob == "fitness" else float(self.permute_prob)
        return permute_columns(self.rng, block, prob)

    def tell(self, X, fitness):
        X = np.asarray(X, dtype=np.float64)
        fitness = np.asarray(fitness, dtype=np.float64)
        self._track(X, fitness)
        order = np.argsort(-fitness, kind="stable")
        pop, fit = X[order], fitness[order]
        n_off = self.n_parents
        kept, kept_f = pop[: self.popsize - n_off], fit[: self.popsize - n_off]
        offspring = self._offspring(pop[: self.n_parents], n_off)
        if self.permute_prob == "fitness":
            ok = np.isfinite(kept_f)  # failed renders (-inf) are always permuted
            prob = np.ones_like(kept_f)
            if ok.any():
                lo, hi = kept_f[ok].min(), kept_f[ok].max()
                if hi > lo:
                    prob[ok] = 1.0 - (kept_f[ok] - lo) / (hi - lo)
            prob = prob[:, None]
        else:
            prob = float(self.permute_prob)
        self.population = np.concatenate([self._permute(kept, prob), offspring])

    @property
    def center(self):
        return self.best_x if self.best_x is not None else self.x0

    def info(self):
        return {"pop_diversity": float(self.population.std(axis=0, ddof=1).mean())}

    def load_state_dict(self, state):
        if state.get("version") != 2:
            raise RuntimeError("This checkpoint was written by the pre-2.1 elitist CoSyNE. Set "
                               "optimizer.name: cosyne_elitist to resume it.")
        super().load_state_dict(state)
