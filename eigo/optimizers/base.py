"""Optimiser interface (ask/tell, maximisation).

* ``ask()`` returns an (n, d) array of genotypes to evaluate (n may vary
  between calls, e.g. elitist methods only return new individuals).
* ``tell(X, f)`` receives those genotypes and their fitness (higher = better).
* All state lives in plain attributes (numpy arrays, numpy ``Generator``,
  picklable objects), so ``state_dict()`` / ``load_state_dict()`` give exact
  checkpoint/resume, including the random stream.

Gradient-based optimisers subclass ``GradientOptimizer`` instead.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np


class Optimizer:
    gradient_based = False
    #: parameter names accepted from config (validated to catch typos)
    param_names: tuple = ()

    def __init__(self, dim: int, x0: Optional[np.ndarray] = None, seed: int = 0, **params: Any):
        unknown = set(params) - set(self.param_names)
        if unknown:
            raise KeyError(f"{type(self).__name__}: unknown parameter(s) {sorted(unknown)}; "
                           f"valid: {sorted(self.param_names)}")
        self.dim = int(dim)
        self.x0 = np.zeros(self.dim) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.generation = 0
        self.best_x: Optional[np.ndarray] = None
        self.best_f = -np.inf

    # ----------------------------------------------------------- protocol
    def ask(self) -> np.ndarray:
        raise NotImplementedError

    def tell(self, X: np.ndarray, fitness: np.ndarray) -> None:
        raise NotImplementedError

    def _track(self, X: np.ndarray, fitness: np.ndarray) -> None:
        i = int(np.argmax(fitness))
        if fitness[i] > self.best_f:
            self.best_f = float(fitness[i])
            self.best_x = np.array(X[i], dtype=np.float64)
        self.generation += 1

    @property
    def center(self) -> np.ndarray:
        """Current search-distribution centre (the optimiser's point estimate)."""
        return self.best_x if self.best_x is not None else self.x0

    def stop(self) -> bool:
        return False

    def info(self) -> Dict[str, float]:
        """Scalars logged per generation (step size etc.)."""
        return {}

    # -------------------------------------------------------- checkpoints
    def state_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.__dict__)

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(copy.deepcopy(state))


class GradientOptimizer(Optimizer):
    """Optimisers that need d fitness / d genotype (backprop through the sampler)."""

    gradient_based = True


def rank_utilities(n: int) -> np.ndarray:
    """NES fitness-shaping utilities for ranks 0..n-1 (rank 0 = best), zero-sum."""
    ranks = np.arange(1, n + 1)
    u = np.maximum(0.0, np.log(n / 2 + 1) - np.log(ranks))
    return u / u.sum() - 1.0 / n


def default_popsize(dim: int) -> int:
    return 4 + int(3 * np.log(dim))
