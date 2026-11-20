"""Prompt datasets: Parti Prompts, DrawBench, DiffusionDB, and local files."""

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


# DiffusionDB (Wang et al. 2022): prompts written by real Stable Diffusion users.
# Read from the metadata parquet (the repo's loading script is unsupported by datasets>=4).
DIFFUSIONDB_REPO = "poloclub/diffusiondb"
DIFFUSIONDB_FILES = {"2m": "metadata.parquet", "large": "metadata-large.parquet"}
DIFFUSIONDB_OPTIONS = {"subset": "2m", "max_prompt_nsfw": 0.1, "max_image_nsfw": None}


def _load_diffusiondb(options: Dict) -> List[Dict]:
    """Unique prompts of DiffusionDB, in first-appearance order, NSFW-filtered.

    options: subset (2m: 1.5M unique prompts, 195 MB | large: 1.8M, 825 MB),
    max_prompt_nsfw (keep prompts whose Detoxify score is below it; null = no filter),
    max_image_nsfw (keep prompts whose images all score below it; 2.0 marks images
    blurred by the SD safety checker; null = no filter).
    """
    unknown = set(options) - set(DIFFUSIONDB_OPTIONS)
    if unknown:
        raise KeyError(f"diffusiondb: unknown option(s) {sorted(unknown)}; valid: {sorted(DIFFUSIONDB_OPTIONS)}")
    opts = {**DIFFUSIONDB_OPTIONS, **options}
    subset = str(opts["subset"]).lower()
    if subset not in DIFFUSIONDB_FILES:
        raise ValueError(f"diffusiondb: subset must be one of {sorted(DIFFUSIONDB_FILES)}")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DIFFUSIONDB_REPO, DIFFUSIONDB_FILES[subset], repo_type="dataset")
    df = pq.read_table(path, columns=["prompt", "prompt_nsfw", "image_nsfw"]).to_pandas()
    df["prompt"] = df["prompt"].astype(str).str.strip()
    df = df[df["prompt"] != ""]
    g = df.groupby("prompt", sort=False).agg(prompt_nsfw=("prompt_nsfw", "first"),
                                             image_nsfw=("image_nsfw", "max"), n_images=("prompt", "size"))
    if opts["max_prompt_nsfw"] is not None:
        g = g[g["prompt_nsfw"] < float(opts["max_prompt_nsfw"])]
    if opts["max_image_nsfw"] is not None:
        g = g[g["image_nsfw"] < float(opts["max_image_nsfw"])]
    return [{"id": i, "prompt": p, "category": None, "prompt_nsfw": float(pn), "n_images": int(n)}
            for i, (p, pn, n) in enumerate(zip(g.index, g["prompt_nsfw"], g["n_images"]))]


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
    if cfg.options and name != "diffusiondb":
        raise ValueError(f"dataset.options is only used by diffusiondb, not '{name}'")
    if name in HF_DATASETS:
        items = _load_hf(name)
    elif name == "diffusiondb":
        if cfg.categories:
            raise ValueError("diffusiondb has no categories; remove dataset.categories")
        items = _load_diffusiondb(cfg.options)
    elif name == "file":
        items = _load_file(cfg.path)
    else:
        raise ValueError(f"Unknown dataset '{cfg.name}'. Choose parti, drawbench, diffusiondb or file (with path)")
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
