"""Compute-matched baseline: best-of-N over initial noises with the prompt left unchanged."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..registry import OPTIMIZERS
from .base import Optimizer

# Sampled seeds start here, far above the small integers used for evaluation.seeds,
# evaluation.test_seeds and calibration seeds, so they never coincide in practice.
NOISE_SEED_LOW = 2 ** 20
NOISE_SEED_HIGH = 2 ** 31 - 1


@OPTIMIZERS.register("noise_best_of_n", "best_of_n")
class NoiseBestOfN(Optimizer):
    """Keep the prompt embedding fixed at x0 and render each candidate from a fresh
    initial noise; the result is the best (x0, noise) pair found.

    This is the "just resample the noise" baseline at the same number of evaluations as
    the embedding optimisers (``popsize`` candidates per generation). Each candidate
    gets ``len(evaluation.seeds)`` new seeds (its fitness is the mean over them). The
    returned genotype is x0, so on ``evaluation.test_seeds`` it scores exactly like the
    baseline: any gain on the search seeds is pure noise selection.
    """

    param_names = ("popsize",)

    def __init__(self, dim, x0=None, seed=0, popsize=16, **kw):
        super().__init__(dim, x0, seed, **kw)
        self.popsize = int(popsize)
        if self.popsize < 1:
            raise ValueError("noise_best_of_n: popsize must be >= 1")
        self.best_seeds: Optional[np.ndarray] = None
        self._seeds: Optional[np.ndarray] = None
        self._used: set = set()

    def ask(self):
        self._seeds = None
        return np.repeat(self.x0[None], self.popsize, axis=0)

    def candidate_seeds(self, n_seeds: int) -> np.ndarray:
        out = np.empty((self.popsize, n_seeds), dtype=np.int64)
        for i in range(self.popsize):
            for j in range(n_seeds):
                s = int(self.rng.integers(NOISE_SEED_LOW, NOISE_SEED_HIGH))
                while s in self._used:
                    s = int(self.rng.integers(NOISE_SEED_LOW, NOISE_SEED_HIGH))
                self._used.add(s)
                out[i, j] = s
        self._seeds = out
        return out

    def tell(self, X, fitness):
        fitness = np.asarray(fitness, dtype=np.float64)
        i = int(np.argmax(fitness))
        if fitness[i] > self.best_f and self._seeds is not None:
            self.best_seeds = self._seeds[i].copy()
        self._track(np.asarray(X), fitness)

    @property
    def center(self):
        return self.x0

    def info(self):
        return {}
