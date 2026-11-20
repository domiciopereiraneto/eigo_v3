"""Typed experiment configuration.

A config is a YAML file mapped onto nested dataclasses. Unknown keys raise an
error (typos in research configs silently changing nothing are expensive).
Command-line overrides use dotted paths: ``--set optimizer.params.sigma0=0.3``.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class ExperimentConfig:
    name: str = "eigo"
    output_dir: str = "runs"
    # best | generation_best | all
    save_images: str = "best"
    # Save every individual of every generation to population/gen_XXXX/: one image per
    # individual plus population.npz (genotypes, fitness, per-objective scores).
    save_population: bool = False
    checkpoint_every: int = 1  # generations between checkpoints (0 disables)
    resume: bool = True
    # Count the unmodified prompt embedding (evaluated before search) as a candidate
    # for the returned best solution. Default false: the result is always a searched
    # candidate, so "best" and "improvement" show what the search found (improvement can
    # be negative when it found nothing better than the original).
    baseline_counts_as_best: bool = False
    # Independent optimiser runs per prompt (optimizer.seed + r for run r). Run 0 is
    # stored in the usual directory, run r >= 1 in "<dir>__runXX". Reports average
    # over runs per prompt before aggregating over prompts.
    n_runs: int = 1
    verbose: bool = True


@dataclass
class BackendConfig:
    name: str = "sd"  # sd | sdxl | sana_sprint
    model_id: Optional[str] = None
    device: str = "cuda:0"
    dtype: Optional[str] = None  # float16 | bfloat16 | float32 (backend default if None)
    height: Optional[int] = None
    width: Optional[int] = None
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    negative_prompt: str = ""
    scheduler: Optional[str] = None  # ddim | euler | dpmpp_2m | pndm | lcm (deterministic only)
    batch_size: int = 4  # images per denoising call
    # Pad the last chunk to batch_size so results are bit-reproducible regardless of how many
    # candidates are rendered together (fp16 kernels depend on batch shape). Costs some compute.
    pad_batches: bool = True
    gradient_checkpointing: bool = True  # only used by gradient-based optimizers
    vae_fp32: Optional[bool] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchSpaceConfig:
    # Which embedding tensors are searched (None = all the backend exposes).
    components: Optional[List[str]] = None
    # "all" positions, "active" (non-padding) positions, or an explicit index list.
    tokens: Union[str, List[int]] = "all"
    # If set, search a random orthonormal d-dimensional subspace of the selection.
    projection_dim: Optional[int] = None
    projection_seed: int = 0
    # Genotype units: "std" => one unit equals the std of the base component.
    scale_mode: str = "std"  # std | absolute
    step_scale: float = 1.0
    # Optional box constraint on the genotype (applied by clipping at decode time).
    bound: Optional[float] = None


@dataclass
class OptimizerConfig:
    name: str = "cmaes"
    seed: int = 0
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectiveSpec:
    type: str = "aesthetic"
    name: Optional[str] = None  # unique key in results; defaults to type[_variant]
    weight: float = 1.0
    variant: Optional[str] = None
    model_id: Optional[str] = None
    device: Optional[str] = None
    range: Optional[List[float]] = None  # [lo, hi] for range normalisation
    mean: Optional[float] = None  # for zscore normalisation
    std: Optional[float] = None
    # Held-out scorer: computed, logged and reported, but not part of the fitness.
    # A weight of 0 has the same effect.
    eval_only: bool = False
    params: Dict[str, Any] = field(default_factory=dict)

    @property
    def optimised(self) -> bool:
        return not self.eval_only and self.weight != 0


@dataclass
class ObjectivesConfig:
    # zscore: (s - mean) / std. Items without explicit mean/std are calibrated on the
    # baseline (unmodified-prompt) images of the prompt set before the search.
    normalization: str = "zscore"  # zscore | range | none
    # Seeds of the calibration renders; null = evaluation.seeds, extended with the next
    # unused seeds until the prompt set gives at least 8 baseline images.
    calibration_seeds: Optional[List[int]] = None
    device: Optional[str] = None  # default device for all scorers (backend device if None)
    dtype: str = "float16"
    items: List[ObjectiveSpec] = field(default_factory=lambda: [ObjectiveSpec()])


@dataclass
class BudgetConfig:
    max_evaluations: Optional[int] = 100
    max_generations: Optional[int] = None
    time_limit_s: Optional[float] = None


@dataclass
class EvaluationConfig:
    # Initial-noise seeds. Every candidate is rendered from the same noise; with
    # several seeds the fitness is the mean over seeds.
    seeds: List[int] = field(default_factory=lambda: [0])
    # Held-out seeds (disjoint from `seeds`): after the search the best and baseline
    # embeddings are re-rendered and scored on them; reported separately as "test".
    test_seeds: List[int] = field(default_factory=list)


@dataclass
class DatasetConfig:
    name: Optional[str] = None  # parti | drawbench | diffusiondb | file
    path: Optional[str] = None  # for name=file (.txt/.csv/.tsv/.jsonl)
    categories: Optional[List[str]] = None
    limit: Optional[int] = None
    start: int = 0
    shuffle: bool = False
    seed: int = 0
    # Dataset-specific options, e.g. for diffusiondb:
    # {subset: 2m | large, max_prompt_nsfw: 0.1, max_image_nsfw: null}
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TuningConfig:
    study_name: str = "eigo_tuning"
    n_trials: int = 20
    timeout_s: Optional[float] = None
    # best_fitness | improvement | auc  (all averaged over the tuning prompts)
    metric: str = "improvement"
    sampler: str = "tpe"  # tpe | random | cmaes | grid
    sampler_seed: int = 0
    pruner: str = "median"  # median | none
    storage: Optional[str] = None  # default: sqlite file in the study directory
    # dotted config path -> distribution spec, e.g.
    # optimizer.params.sigma0: {type: float, low: 0.01, high: 1.0, log: true}
    search_space: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    prompts: Optional[List[str]] = None  # explicit tuning prompts (override dataset)
    budget: Optional[BudgetConfig] = None  # per-prompt budget used during tuning


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    search_space: SearchSpaceConfig = field(default_factory=SearchSpaceConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    objectives: ObjectivesConfig = field(default_factory=ObjectivesConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(self.to_yaml())

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def fingerprint(self, exclude: tuple = ("budget", "experiment", "tuning", "dataset")) -> str:
        """Hash of the settings that define *what* a run computes (not how long)."""
        d = {k: v for k, v in self.to_dict().items() if k not in exclude}
        _drop_new_defaults(d)
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _drop_new_defaults(d: Dict[str, Any]) -> None:
    """Remove fields added after v2.0 while they hold their default value, so that the
    fingerprints (and thus checkpoints) of existing runs stay valid."""
    if "evaluation" in d and not d["evaluation"].get("test_seeds"):
        d["evaluation"].pop("test_seeds", None)
    if "objectives" in d:
        if d["objectives"].get("calibration_seeds") is None:
            d["objectives"].pop("calibration_seeds", None)
        for item in d["objectives"].get("items", []):
            if not item.get("eval_only"):
                item.pop("eval_only", None)


# ---------------------------------------------------------------------- parsing
def _build(cls, data: Any, path: str):
    """Recursively build dataclass ``cls`` from plain data, rejecting unknown keys."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"Config section '{path or 'root'}' must be a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"Unknown config key(s) in '{path or 'root'}': {sorted(unknown)}. Valid: {sorted(names)}")
    kwargs = {}
    for key, value in data.items():
        kwargs[key] = _coerce(hints[key], value, f"{path}.{key}" if path else key)
    return cls(**kwargs)


def _coerce(tp, value, path):
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is Union:  # Optional[...] / Union[...]
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        for a in non_none:
            try:
                return _coerce(a, value, path)
            except (TypeError, KeyError, ValueError):
                continue
        raise TypeError(f"Bad value for '{path}': {value!r}")
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    if origin in (list, List):
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"'{path}' must be a list")
        (inner,) = args or (Any,)
        return [_coerce(inner, v, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin in (dict, Dict):
        if not isinstance(value, dict):
            raise TypeError(f"'{path}' must be a mapping")
        return dict(value)
    if tp is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if tp is int and isinstance(value, bool):
        raise TypeError(f"'{path}' must be int")
    if tp in (int, str, bool) and not isinstance(value, tp):
        raise TypeError(f"'{path}' must be {tp.__name__}, got {value!r}")
    return value


def config_from_dict(data: Dict[str, Any]) -> Config:
    return _build(Config, data or {}, "")


def apply_overrides(data: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` overrides (values parsed as YAML) to a raw dict."""
    data = copy.deepcopy(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got '{item}'")
        key, raw = item.split("=", 1)
        set_by_path(data, key.strip(), yaml.safe_load(raw))
    return data


def set_by_path(data: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for p in parts[:-1]:
        if node.get(p) is None:
            node[p] = {}
        node = node[p]
        if not isinstance(node, dict):
            raise KeyError(f"Cannot set '{dotted}': '{p}' is not a mapping")
    node[parts[-1]] = value


def load_config(path: Optional[Union[str, Path]] = None, overrides: Optional[List[str]] = None) -> Config:
    data: Dict[str, Any] = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
    data = apply_overrides(data, overrides or [])
    return config_from_dict(data)
