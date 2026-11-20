"""Combination of several objectives into one scalar fitness (maximised).

fitness = sum_i w_i * n_i(s_i) / sum_i |w_i|

normalisation n_i:
  range : (s - lo) / (hi - lo)  with [lo, hi] from the spec or the scorer default
  zscore: (s - mean) / std      with mean/std from the spec (required)
  none  : s
Negative weights minimise a score. Raw scores are always kept for reporting.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch

from ..config import ObjectivesConfig, ObjectiveSpec
from ..registry import OBJECTIVES
from .base import Objective, resolve_device


def objective_key(spec: ObjectiveSpec) -> str:
    if spec.name:
        return spec.name
    return f"{spec.type}_{spec.variant}" if spec.variant else spec.type


class ObjectiveSuite:
    def __init__(self, cfg: ObjectivesConfig, default_device: Optional[str] = None):
        if not cfg.items:
            raise ValueError("At least one objective is required")
        if cfg.normalization not in ("range", "zscore", "none"):
            raise ValueError("objectives.normalization must be range | zscore | none")
        self.cfg = cfg
        self.items: List[Tuple[str, Objective, ObjectiveSpec]] = []
        keys = set()
        for spec in cfg.items:
            key = objective_key(spec)
            if key in keys:
                raise ValueError(f"Duplicate objective name '{key}'; set a unique 'name'")
            keys.add(key)
            device = resolve_device(spec, cfg.device or default_device)
            obj = OBJECTIVES.get(spec.type)(spec, device, cfg.dtype)
            self.items.append((key, obj, spec))
        wsum = sum(abs(s.weight) for _, _, s in self.items)
        if wsum == 0:
            raise ValueError("Objective weights sum to zero")
        self.weight_sum = wsum
        self.score_time = 0.0
        for key, obj, spec in self.items:
            if cfg.normalization == "zscore" and (spec.mean is None or not spec.std):
                raise ValueError(f"zscore normalisation needs mean and std for objective '{key}'")

    @property
    def names(self) -> List[str]:
        return [k for k, _, _ in self.items]

    def normalize(self, key: str, values: torch.Tensor) -> torch.Tensor:
        spec = next(s for k, _, s in self.items if k == key)
        obj = next(o for k, o, _ in self.items if k == key)
        if self.cfg.normalization == "range":
            lo, hi = spec.range or obj.default_range
            return (values - lo) / (hi - lo)
        if self.cfg.normalization == "zscore":
            return (values - spec.mean) / spec.std
        return values

    def evaluate(self, images: torch.Tensor, prompt: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Returns (fitness (B,), raw scores {name: (B,)}). Differentiable if images require grad."""
        t0 = time.perf_counter()
        raw: Dict[str, torch.Tensor] = {}
        fitness = None
        out_device = images.device
        for key, obj, spec in self.items:
            s = obj.score(images, prompt).to(out_device)
            raw[key] = s
            term = spec.weight * self.normalize(key, s)
            fitness = term if fitness is None else fitness + term
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.score_time += time.perf_counter() - t0
        return fitness / self.weight_sum, raw

    def describe(self) -> Dict[str, object]:
        out = {"normalization": self.cfg.normalization, "items": {}}
        for key, obj, spec in self.items:
            out["items"][key] = {**obj.describe(), "weight": spec.weight,
                                 "range": list(spec.range or obj.default_range),
                                 "mean": spec.mean, "std": spec.std}
        return out
