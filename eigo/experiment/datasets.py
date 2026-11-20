"""Prompt datasets: Parti Prompts, DrawBench, and local files."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List

from ..config import DatasetConfig

# name -> (HF dataset id, prompt column, category column, extra columns)
HF_DATASETS = {
    "parti": ("nateraw/parti-prompts", "Prompt", "Category", ("Challenge", "Note")),
    "drawbench": ("sayakpaul/drawbench", "Prompts", "Category", ()),
}


def _load_hf(name: str) -> List[Dict]:
    from datasets import load_dataset

    repo, pcol, ccol, extra = HF_DATASETS[name]
    ds = load_dataset(repo, split="train")
    items = []
    for i, row in enumerate(ds):
        item = {"id": i, "prompt": str(row[pcol]).strip(), "category": row.get(ccol)}
        for e in extra:
            if e in row:
                item[e.lower()] = row[e]
        items.append(item)
    return items


def _load_file(path: str) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    rows: List[Dict] = []
    if p.suffix == ".txt":
        rows = [{"prompt": line.strip()} for line in p.read_text().splitlines() if line.strip()]
    elif p.suffix in (".csv", ".tsv"):
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if p.suffix == ".tsv" else ","))
    elif p.suffix in (".jsonl", ".json"):
        text = p.read_text()
        rows = json.loads(text) if p.suffix == ".json" else [json.loads(l) for l in text.splitlines() if l.strip()]
    else:
        raise ValueError(f"Unsupported prompt file type '{p.suffix}' (.txt .csv .tsv .jsonl .json)")
    items = []
    for i, r in enumerate(rows):
        key = next((k for k in ("prompt", "Prompt", "Prompts", "text", "caption") if k in r), None)
        if key is None:
            raise KeyError(f"{path}: row {i} has no prompt/text/caption column")
        items.append({"id": i, **{k.lower(): v for k, v in r.items() if k != key},
                      "prompt": str(r[key]).strip(), "category": r.get("category", r.get("Category"))})
    return items


def load_prompts(cfg: DatasetConfig) -> List[Dict]:
    """Returns a list of {"id", "prompt", "category", ...} after filtering/slicing."""
    if cfg.name is None and cfg.path is None:
        raise ValueError("dataset.name (parti | drawbench | file) or dataset.path is required")
    name = (cfg.name or "file").lower()
    if name in HF_DATASETS:
        items = _load_hf(name)
    elif name == "file":
        items = _load_file(cfg.path)
    else:
        raise ValueError(f"Unknown dataset '{cfg.name}'. Choose parti, drawbench or file (with path)")
    if cfg.categories:
        wanted = {c.lower() for c in cfg.categories}
        items = [it for it in items
                 if str(it.get("category") or "").lower() in wanted or str(it.get("challenge") or "").lower() in wanted]
    if cfg.shuffle:
        random.Random(cfg.seed).shuffle(items)
    items = items[cfg.start:]
    if cfg.limit is not None:
        items = items[: cfg.limit]
    return items
