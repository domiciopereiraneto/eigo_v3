"""z-score calibration on the baseline (unmodified-prompt) images of a prompt set.

With ``objectives.normalization: zscore`` every optimised objective without an explicit
``mean``/``std`` is calibrated before the search: the unmodified prompt embedding of
every prompt in the set is rendered on the calibration seeds and each objective's raw
scores are pooled (mean, std with ddof=1). The statistics are written to a
``calibration.json`` next to the results and reused by later runs (resume, a larger
``dataset.limit``, other shards), so the fitness scale - and the run fingerprints, which
include the injected mean/std - stay fixed for the whole experiment.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..config import Config
from ..objectives import objective_key
from ..search import PromptEmbeddingSpace
from ..utils import read_json, write_json
from .evaluator import Evaluator

MIN_SAMPLES = 8  # minimum number of baseline images for the std estimate


def needs_calibration(cfg: Config) -> List[str]:
    """Keys of optimised objectives that need z-score statistics."""
    if cfg.objectives.normalization != "zscore":
        return []
    return [objective_key(s) for s in cfg.objectives.items
            if s.optimised and (s.mean is None or s.std is None)]


def calibration_seeds(cfg: Config, n_prompts: int) -> List[int]:
    """``objectives.calibration_seeds``, or ``evaluation.seeds`` extended with the next
    unused seeds (never a test seed) until there are >= MIN_SAMPLES baseline images."""
    if cfg.objectives.calibration_seeds:
        return [int(s) for s in cfg.objectives.calibration_seeds]
    seeds = [int(s) for s in cfg.evaluation.seeds]
    taken = set(seeds) | {int(s) for s in cfg.evaluation.test_seeds}
    nxt = max(taken) + 1
    while n_prompts * len(seeds) < MIN_SAMPLES:
        while nxt in taken:
            nxt += 1
        seeds.append(nxt)
        taken.add(nxt)
    return seeds


@contextlib.contextmanager
def _file_lock(path: Path):
    """Exclusive lock so concurrent shards compute the calibration only once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # non-POSIX
        yield
        return
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def compute_stats(cfg: Config, ctx, prompts: List[str], keys: List[str]) -> Dict:
    seeds = calibration_seeds(cfg, len(prompts))
    backend, suite = ctx.backend, ctx.suite
    suite.configure(cfg.objectives, require_stats=False)
    values: Dict[str, List[float]] = {k: [] for k in keys}
    for prompt in prompts:
        enc = backend.encode_prompt(prompt)
        space = PromptEmbeddingSpace(enc, cfg.search_space, device=backend.device)
        raw = Evaluator(backend, suite, space, enc, seeds).raw_per_image(space.zeros())
        for k in keys:
            values[k].extend(raw[k].tolist())
    stats = {}
    for k in keys:
        v = np.asarray(values[k], dtype=np.float64)
        std = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"zscore calibration: '{k}' has no spread on the baseline images (std={std}); "
                             "set its mean/std explicitly, use normalization: range, or make it eval_only")
        stats[k] = {"mean": float(v.mean()), "std": std}
    return {"seeds": seeds, "n_prompts": len(prompts), "n_images": len(prompts) * len(seeds),
            "prompts": list(prompts), "stats": stats}


def calibrate(cfg: Config, ctx, prompts: List[str], path) -> Config:
    """Return ``cfg`` with calibrated mean/std filled in (unchanged if not needed)."""
    keys = needs_calibration(cfg)
    if not keys:
        return cfg
    path = Path(path)
    with _file_lock(path.with_name("." + path.stem + ".lock")):
        data = read_json(path) if path.exists() else None
        if data is not None and not set(keys) <= set(data.get("stats", {})):
            print(f"[eigo] calibration in {path} lacks {sorted(set(keys) - set(data['stats']))}; recomputing")
            data = None
        if data is None:
            print(f"[eigo] calibrating zscore normalisation of {keys} on the baseline images of "
                  f"{len(prompts)} prompt(s)", flush=True)
            data = compute_stats(cfg, ctx, prompts, keys)
            write_json(path, data)
        elif set(data.get("prompts", [])) != set(prompts):
            print(f"[eigo] reusing calibration from {path} ({data['n_prompts']} prompts) so that the fitness "
                  "scale and existing runs stay valid", flush=True)
    out = cfg.copy()
    for spec in out.objectives.items:
        k = objective_key(spec)
        if k in keys:
            spec.mean, spec.std = data["stats"][k]["mean"], data["stats"][k]["std"]
    return out
