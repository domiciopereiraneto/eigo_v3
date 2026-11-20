"""Combination of several objectives into one scalar fitness (maximised).

fitness = sum_i w_i * n_i(s_i) / sum_i |w_i|      (optimised objectives only)

normalisation n_i:
  zscore: (s - mean) / std      mean/std from the spec, or calibrated on the baseline
                                images of the prompt set (see experiment/calibration.py)
  range : (s - lo) / (hi - lo)  with [lo, hi] from the spec or the scorer default
  none  : s
Negative weights minimise a score. Objectives with ``eval_only: true`` or weight 0 are
held out: scored, logged and reported, but not part of the fitness (and never
differentiated). Raw scores are always kept for reporting.

Models are loaded once (``ObjectiveSuite.__init__``); weights, normalisation and
statistics can be changed per run with ``configure`` without reloading.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch

from ..config import ObjectivesConfig, ObjectiveSpec
from ..registry import OBJECTIVES
from .base import Objective, resolve_device

NORMALIZATIONS = ("zscore", "range", "none")


def objective_key(spec: ObjectiveSpec) -> str:
    if spec.name:
        return spec.name
    return f"{spec.type}_{spec.variant}" if spec.variant else spec.type


def model_signature(cfg: ObjectivesConfig) -> tuple:
    """What determines the loaded scorer models (not weights / normalisation / stats)."""
    return (cfg.device, cfg.dtype, tuple((objective_key(s), s.type, s.variant, s.model_id, s.device,
                                          repr(sorted(s.params.items()))) for s in cfg.items))


class ObjectiveSuite:
    def __init__(self, cfg: ObjectivesConfig, default_device: Optional[str] = None):
        if not cfg.items:
            raise ValueError("At least one objective is required")
        self.models: Dict[str, Objective] = {}
        keys = set()
        for spec in cfg.items:
            key = objective_key(spec)
            if key in keys:
                raise ValueError(f"Duplicate objective name '{key}'; set a unique 'name'")
            keys.add(key)
            device = resolve_device(spec, cfg.device or default_device)
            self.models[key] = OBJECTIVES.get(spec.type)(spec, device, cfg.dtype)
        self.signature = model_signature(cfg)
        self.score_time = 0.0
        self.configure(cfg, require_stats=False)

    # ------------------------------------------------------------ settings
    def configure(self, cfg: ObjectivesConfig, require_stats: bool = True) -> None:
        """Set weights / normalisation / statistics for the next run (same models)."""
        if model_signature(cfg) != self.signature:
            raise ValueError("objectives config does not match the loaded scorer models")
        if cfg.normalization not in NORMALIZATIONS:
            raise ValueError("objectives.normalization must be zscore | range | none")
        self.cfg = cfg
        self.items: List[Tuple[str, Objective, ObjectiveSpec]] = [
            (objective_key(s), self.models[objective_key(s)], s) for s in cfg.items]
        opt = [s for _, _, s in self.items if s.optimised]
        if not opt:
            raise ValueError("No optimised objective: every objective is eval_only or has weight 0")
        self.weight_sum = sum(abs(s.weight) for s in opt)
        if require_stats and cfg.normalization == "zscore":
            missing = self.missing_stats()
            if missing:
                raise ValueError(f"zscore normalisation needs mean and std for {missing} (calibrate on the "
                                 "baseline images, or set them in the config)")

    def missing_stats(self) -> List[str]:
        return [k for k, _, s in self.items
                if s.optimised and (s.mean is None or s.std is None or not s.std > 0)]

    @property
    def names(self) -> List[str]:
        return [k for k, _, _ in self.items]

    @property
    def eval_only_names(self) -> List[str]:
        return [k for k, _, s in self.items if not s.optimised]

    # ----------------------------------------------------------- reference
    @property
    def needs_reference(self) -> bool:
        return any(o.uses_reference for _, o, _ in self.items)

    def has_reference(self, prompt: str, seeds) -> bool:
        return all(o.has_reference(prompt, seeds) for _, o, _ in self.items if o.uses_reference)

    def set_reference(self, prompt: str, seeds, images: torch.Tensor) -> None:
        for _, o, _ in self.items:
            if o.uses_reference:
                o.set_reference(prompt, seeds, images)

    # ------------------------------------------------------------- scoring
    def normalize(self, key: str, values: torch.Tensor) -> torch.Tensor:
        spec = next(s for k, _, s in self.items if k == key)
        obj = self.models[key]
        if self.cfg.normalization == "range":
            lo, hi = spec.range or obj.default_range
            return (values - lo) / (hi - lo)
        if self.cfg.normalization == "zscore":
            if spec.mean is None or not spec.std:
                raise ValueError(f"zscore normalisation of '{key}' has no mean/std (not calibrated)")
            return (values - spec.mean) / spec.std
        return values

    def score(self, images: torch.Tensor, prompt: str, seeds=None) -> Dict[str, torch.Tensor]:
        """Raw scores {name: (B,)} of every objective (held-out ones without autograd)."""
        t0 = time.perf_counter()
        raw: Dict[str, torch.Tensor] = {}
        out_device = images.device
        for key, obj, spec in self.items:
            if spec.optimised:
                raw[key] = obj.score(images, prompt, seeds).to(out_device)
            else:
                with torch.no_grad():
                    raw[key] = obj.score(images.detach(), prompt, seeds).to(out_device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.score_time += time.perf_counter() - t0
        return raw

    def combine(self, raw: Dict[str, torch.Tensor]) -> torch.Tensor:
        fitness = None
        for key, _, spec in self.items:
            if not spec.optimised:
                continue
            term = spec.weight * self.normalize(key, raw[key])
            fitness = term if fitness is None else fitness + term
        return fitness / self.weight_sum

    def evaluate(self, images: torch.Tensor, prompt: str,
                 seeds=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Returns (fitness (B,), raw scores {name: (B,)}). Differentiable if images require grad."""
        raw = self.score(images, prompt, seeds)
        return self.combine(raw), raw

    def describe(self) -> Dict[str, object]:
        out = {"normalization": self.cfg.normalization, "items": {}}
        for key, obj, spec in self.items:
            out["items"][key] = {**obj.describe(), "weight": spec.weight, "eval_only": not spec.optimised,
                                 "range": list(spec.range or obj.default_range),
                                 "mean": spec.mean, "std": spec.std}
        return out
