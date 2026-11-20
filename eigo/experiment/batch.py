"""Run the optimiser over a prompt dataset.

Layout: ``<batch_dir>/prompts/<id>_<slug>/`` holds one run per prompt.
Re-running the same command resumes: finished prompts (summary.json with the
same fingerprint and budget) are skipped, interrupted ones resume from their
checkpoint. ``shard=(k, n)`` processes every n-th prompt starting at k, so
several processes/GPUs can share a batch; ``eigo report`` aggregates after.

zscore calibration uses the whole prompt set (before sharding) and is stored in
``<batch_dir>/calibration.json``; with ``experiment.n_runs`` > 1 each prompt gets
the extra run directories ``<id>_<slug>__runXX``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import Config
from ..utils import read_json, slugify, to_jsonable, write_json
from .datasets import load_prompts
from .calibration import calibrate
from .runner import Context, PromptRun, run_config, run_dirs, saved_baseline_counts


def prompt_dir(batch_dir: Path, item: Dict) -> Path:
    return Path(batch_dir) / "prompts" / f"{int(item['id']):04d}_{slugify(item['prompt'], 40)}"


def is_complete(run_dir: Path, cfg: Config) -> bool:
    p = run_dir / "summary.json"
    if not p.exists():
        return False
    s = read_json(p)
    return s.get("fingerprint") == cfg.fingerprint() and s.get("budget") == to_jsonable(cfg.budget.__dict__)


def check_consistent_baseline_rule(batch_dir: Path, cfg: Config) -> None:
    """All runs of a batch must define "best" the same way (baseline_counts_as_best)."""
    current = bool(cfg.experiment.baseline_counts_as_best)
    for d in sorted((Path(batch_dir) / "prompts").glob("*")):
        stored = saved_baseline_counts(d)
        if stored is not None and stored != current:
            raise ValueError(
                f"{d} was run with experiment.baseline_counts_as_best: {str(stored).lower()} (the default before "
                f"eigo 2.1 was true), but the config now gives {str(current).lower()}. Set it explicitly to "
                f"{str(stored).lower()} to continue this batch, or use a new output directory.")


def run_batch(cfg: Config, batch_dir, items: Optional[List[Dict]] = None, ctx: Optional[Context] = None,
              shard: Optional[Tuple[int, int]] = None, report: bool = True) -> List[Dict]:
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    items = items if items is not None else load_prompts(cfg.dataset)
    ctx = ctx or Context(cfg)
    cfg = calibrate(cfg, ctx, [it["prompt"] for it in items], batch_dir / "calibration.json")
    if shard is not None:
        k, n = shard
        items = [it for i, it in enumerate(items) if i % n == k]
    check_consistent_baseline_rule(batch_dir, cfg)
    cfg.save(batch_dir / "config.yaml")
    write_json(batch_dir / "prompts.json", items)
    n_runs = max(1, int(cfg.experiment.n_runs))
    summaries = []
    t0 = time.perf_counter()
    for i, item in enumerate(items):
        meta = {k: v for k, v in item.items() if k != "prompt"}
        for r, rd in enumerate(run_dirs(prompt_dir(batch_dir, item), n_runs)):
            rcfg = run_config(cfg, r)
            tag = f" (run {r + 1}/{n_runs})" if n_runs > 1 else ""
            if is_complete(rd, rcfg):
                print(f"[eigo] [{i + 1}/{len(items)}]{tag} skip (done): {item['prompt'][:70]}")
                summaries.append(read_json(rd / "summary.json"))
                continue
            print(f"[eigo] [{i + 1}/{len(items)}]{tag} {item['prompt'][:70]}")
            summaries.append(PromptRun(rcfg, item["prompt"], rd, ctx, {**meta, "run": r}).run())
    print(f"[eigo] batch finished: {len(items)} prompts in {time.perf_counter() - t0:.1f}s -> {batch_dir}")
    if report:
        from ..reporting import report_batch
        report_batch(batch_dir)
    return summaries
