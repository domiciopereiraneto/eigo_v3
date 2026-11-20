from typing import Optional

import numpy as np

from ..config import OptimizerConfig
from ..registry import OPTIMIZERS
from . import adamw, cmaes, genetic, search, snes  # noqa: F401  (registration)
from .base import GradientOptimizer, Optimizer


def build_optimizer(cfg: OptimizerConfig, dim: int, x0: Optional[np.ndarray] = None) -> Optimizer:
    return OPTIMIZERS.get(cfg.name)(dim=dim, x0=x0, seed=cfg.seed, **cfg.params)


__all__ = ["Optimizer", "GradientOptimizer", "build_optimizer", "OPTIMIZERS"]
