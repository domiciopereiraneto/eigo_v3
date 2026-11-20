"""Genotype -> embeddings -> images -> scores, for batches of candidates."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from ..backends.base import DiffusionBackend, PromptEncoding
from ..objectives.combined import ObjectiveSuite
from ..search.prompt_embedding import PromptEmbeddingSpace
from ..utils import cuda_sync, images_to_uint8


@dataclass
class EvalBatch:
    fitness: np.ndarray  # (n,) mean over seeds
    raw: Dict[str, np.ndarray]  # name -> (n,) mean over seeds
    images: np.ndarray  # (n, S, H, W, 3) uint8
    time_generate: float
    time_score: float


class Evaluator:
    def __init__(self, backend: DiffusionBackend, suite: ObjectiveSuite, space: PromptEmbeddingSpace,
                 enc: PromptEncoding, seeds: List[int]):
        if not seeds:
            raise ValueError("evaluation.seeds must not be empty")
        self.backend, self.suite, self.space, self.enc = backend, suite, space, enc
        self.seeds = [int(s) for s in seeds]

    def _expand(self, comps: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        s = len(self.seeds)
        return {k: v.repeat_interleave(s, dim=0) for k, v in comps.items()} if s > 1 else comps

    def evaluate(self, X: np.ndarray) -> EvalBatch:
        """Gradient-free evaluation of an (n, d) genotype array."""
        n, S = len(X), len(self.seeds)
        bs = max(1, int(self.backend.cfg.batch_size))
        fit, raw_parts, imgs = [], {k: [] for k in self.suite.names}, []
        t_gen = t_score = 0.0
        per_chunk = max(1, bs // S)  # candidates per chunk (each rendered with all S seeds)
        with torch.no_grad():
            for i in range(0, n, per_chunk):
                j = min(n, i + per_chunk)
                comps = self._expand(self.space.decode(X[i:j]))  # candidate-major: c0s0, c0s1, c1s0, ...
                seeds = self.seeds * (j - i)
                t0 = time.perf_counter()
                images = self.backend.generate(comps, self.enc, seeds)
                cuda_sync()
                t1 = time.perf_counter()
                f, raw = self.suite.evaluate(images, self.enc.prompt)
                t2 = time.perf_counter()
                t_gen += t1 - t0
                t_score += t2 - t1
                fit.append(f.float().cpu().numpy())
                for k, v in raw.items():
                    raw_parts[k].append(v.float().cpu().numpy())
                imgs.append(images_to_uint8(images))
        fitness = np.concatenate(fit).reshape(n, S).mean(1).astype(np.float64)
        raw_m = {k: np.concatenate(v).reshape(n, S).mean(1).astype(np.float64) for k, v in raw_parts.items()}
        images = np.concatenate(imgs).reshape(n, S, *imgs[0].shape[1:])
        if not np.all(np.isfinite(fitness)):
            bad = int((~np.isfinite(fitness)).sum())
            fitness = np.where(np.isfinite(fitness), fitness, -np.inf)
            print(f"[eigo] warning: {bad} candidate(s) produced non-finite fitness; treated as -inf")
        return EvalBatch(fitness, raw_m, images, t_gen, t_score)

    def evaluate_differentiable(self, x: torch.Tensor):
        """x: (1, d) tensor requiring grad. Returns (fitness scalar tensor, EvalBatch of the same point)."""
        S = len(self.seeds)
        t0 = time.perf_counter()
        comps = self._expand(self.space.decode(x))
        images = self.backend.generate(comps, self.enc, self.seeds, grad=True)
        cuda_sync()
        t1 = time.perf_counter()
        f, raw = self.suite.evaluate(images, self.enc.prompt)
        t2 = time.perf_counter()
        fitness = f.mean()
        batch = EvalBatch(
            fitness=np.array([float(fitness.detach())]),
            raw={k: np.array([float(v.detach().mean())]) for k, v in raw.items()},
            images=images_to_uint8(images).reshape(1, S, *images.shape[2:], 3),
            time_generate=t1 - t0, time_score=t2 - t1)
        return fitness, batch
