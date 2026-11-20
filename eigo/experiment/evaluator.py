"""Genotype -> embeddings -> images -> scores, for batches of candidates."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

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
    """Renders genotypes with the given initial-noise ``seeds`` and scores them.

    Reference scorers (e.g. drift vs the baseline image) need the unmodified-prompt
    image of every seed used; it is taken from a zero genotype in the same batch when
    there is one, and rendered otherwise (once per prompt and seed).
    """

    def __init__(self, backend: DiffusionBackend, suite: ObjectiveSuite, space: PromptEmbeddingSpace,
                 enc: PromptEncoding, seeds: List[int]):
        if not seeds:
            raise ValueError("evaluation seeds must not be empty")
        self.backend, self.suite, self.space, self.enc = backend, suite, space, enc
        self.seeds = [int(s) for s in seeds]
        self.time_reference = 0.0

    def _expand(self, comps: Dict[str, torch.Tensor], s: int) -> Dict[str, torch.Tensor]:
        return {k: v.repeat_interleave(s, dim=0) for k, v in comps.items()} if s > 1 else comps

    def _ensure_reference(self, seeds: List[int], images: torch.Tensor, is_zero: List[bool]) -> None:
        """Make sure the suite has baseline references for ``seeds`` (one per image)."""
        if not self.suite.needs_reference or self.suite.has_reference(self.enc.prompt, seeds):
            return
        own = [i for i, z in enumerate(is_zero) if z]
        if own:  # baseline images already rendered in this batch
            self.suite.set_reference(self.enc.prompt, [seeds[i] for i in own], images[own].detach())
        missing = sorted({s for s in seeds if not self.suite.has_reference(self.enc.prompt, [s])})
        if missing:
            t0 = time.perf_counter()
            comps = self._expand(self.space.decode(self.space.zeros()[None]), len(missing))
            with torch.no_grad():
                ref = self.backend.generate(comps, self.enc, missing)
            self.suite.set_reference(self.enc.prompt, missing, ref)
            self.time_reference += time.perf_counter() - t0

    def evaluate(self, X: np.ndarray, seeds: Optional[np.ndarray] = None) -> EvalBatch:
        """Gradient-free evaluation of an (n, d) genotype array.

        ``seeds``: optional (n, S) per-candidate seeds (default: ``self.seeds`` for all).
        """
        X = np.asarray(X)
        n = len(X)
        seed_mat = (np.tile(np.asarray(self.seeds, dtype=np.int64), (n, 1)) if seeds is None
                    else np.asarray(seeds, dtype=np.int64).reshape(n, -1))
        S = seed_mat.shape[1]
        bs = max(1, int(self.backend.cfg.batch_size))
        fit, raw_parts, imgs = [], {k: [] for k in self.suite.names}, []
        t_gen = t_score = 0.0
        per_chunk = max(1, bs // S)  # candidates per chunk (each rendered with all its S seeds)
        with torch.no_grad():
            for i in range(0, n, per_chunk):
                j = min(n, i + per_chunk)
                comps = self._expand(self.space.decode(X[i:j]), S)  # candidate-major: c0s0, c0s1, c1s0, ...
                chunk_seeds = [int(v) for v in seed_mat[i:j].reshape(-1)]
                t0 = time.perf_counter()
                images = self.backend.generate(comps, self.enc, chunk_seeds)
                cuda_sync()
                t1 = time.perf_counter()
                zero = [bool(not np.any(X[c])) for c in range(i, j) for _ in range(S)]
                self._ensure_reference(chunk_seeds, images, zero)
                t2 = time.perf_counter()
                f, raw = self.suite.evaluate(images, self.enc.prompt, chunk_seeds)
                t3 = time.perf_counter()
                t_gen += (t1 - t0) + (t2 - t1)
                t_score += t3 - t2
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

    def raw_per_image(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Raw scores of one genotype on every seed separately: {name: (S,)}."""
        S = len(self.seeds)
        with torch.no_grad():
            comps = self._expand(self.space.decode(np.asarray(x)[None]), S)
            images = self.backend.generate(comps, self.enc, self.seeds)
            self._ensure_reference(self.seeds, images, [not np.any(x)] * S)
            raw = self.suite.score(images, self.enc.prompt, self.seeds)
        return {k: v.float().cpu().numpy().astype(np.float64) for k, v in raw.items()}

    def evaluate_differentiable(self, x: torch.Tensor):
        """x: (1, d) tensor requiring grad. Returns (fitness scalar tensor, EvalBatch of the same point)."""
        S = len(self.seeds)
        t0 = time.perf_counter()
        comps = self._expand(self.space.decode(x), S)
        images = self.backend.generate(comps, self.enc, self.seeds, grad=True)
        cuda_sync()
        t1 = time.perf_counter()
        self._ensure_reference(self.seeds, images, [not bool(torch.any(x.detach() != 0))] * S)
        t2 = time.perf_counter()
        f, raw = self.suite.evaluate(images, self.enc.prompt, self.seeds)
        t3 = time.perf_counter()
        fitness = f.mean()
        batch = EvalBatch(
            fitness=np.array([float(fitness.detach())]),
            raw={k: np.array([float(v.detach().mean())]) for k, v in raw.items()},
            images=images_to_uint8(images.detach()).reshape(1, S, *images.shape[2:], 3),
            time_generate=(t1 - t0) + (t2 - t1), time_score=t3 - t2)
        return fitness, batch
