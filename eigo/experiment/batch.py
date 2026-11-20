"""Run the optimiser over a prompt dataset.

Layout: ``<batch_dir>/prompts/<id>_<slug>/`` holds one run per prompt.
Re-running the same command resumes: finished prompts (summary.json with the
same fingerprint and budget) are skipped, interrupted ones resume from their
checkpoint. ``shard=(k, n)`` processes every n-th prompt starting at k, so
several processes/GPUs can share a batch; ``eigo report`` aggregates after.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import Config
from ..utils import read_json, slugify, to_jsonable, write_json
from .datasets import load_prompts
from .runner import Context, PromptRun


def prompt_dir(batch_dir: Path, item: Dict) -> Path:
    return Path(batch_dir) / "prompts" / f"{int(item['id']):04d}_{slugify(item['prompt'], 40)}"


def is_complete(run_dir: Path, cfg: Config) -> bool:
    p = run_dir / "summary.json"
    if not p.exists():
        return False
    s = read_json(p)
    return s.get("fingerprint") == cfg.fingerprint() and s.get("budget") == to_jsonable(cfg.budget.__dict__)


def run_batch(cfg: Config, batch_dir, items: Optional[List[Dict]] = None, ctx: Optional[Context] = None,
              shard: Optional[Tuple[int, int]] = None, report: bool = True) -> List[Dict]:
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    items = items if items is not None else load_prompts(cfg.dataset)
    if shard is not None:
        k, n = shard
        items = [it for i, it in enumerate(items) if i % n == k]
    cfg.save(batch_dir / "config.yaml")
    write_json(batch_dir / "prompts.json", items)
    ctx = ctx or Context(cfg)
    summaries = []
    t0 = time.perf_counter()
    for i, item in enumerate(items):
        rd = prompt_dir(batch_dir, item)
        if is_complete(rd, cfg):
            print(f"[eigo] [{i + 1}/{len(items)}] skip (done): {item['prompt'][:70]}")
            summaries.append(read_json(rd / "summary.json"))
            continue
        print(f"[eigo] [{i + 1}/{len(items)}] {item['prompt'][:70]}")
        meta = {k: v for k, v in item.items() if k != "prompt"}
        summaries.append(PromptRun(cfg, item["prompt"], rd, ctx, meta).run())
    print(f"[eigo] batch finished: {len(items)} prompts in {time.perf_counter() - t0:.1f}s -> {batch_dir}")
    if report:
        from ..reporting import report_batch
        report_batch(batch_dir)
    return summaries
