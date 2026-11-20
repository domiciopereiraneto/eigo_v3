"""Optuna studies for tuning optimiser (or any config) parameters.

``tuning.search_space`` maps dotted config paths to distributions::

    optimizer.params.sigma0:  {type: float, low: 0.02, high: 1.0, log: true}
    optimizer.params.popsize: {type: int, low: 4, high: 32, step: 4}
    search_space.projection_dim: {type: categorical, choices: [null, 256, 1024]}

Each trial runs the optimiser on every tuning prompt (with ``tuning.budget`` if
given) and returns the mean of ``tuning.metric`` over prompts:

* ``best_fitness``  best combined fitness found
* ``improvement``   best fitness - baseline fitness (default)
* ``auc``           mean best-so-far fitness over the evaluation budget
                    (rewards fast progress, not only the end point)

Resumability: the study lives in an SQLite DB (``load_if_exists``), crashed
trials are detected by heartbeat and re-queued with the same parameters, and
trial directories are keyed by a hash of the parameters, so a re-queued trial
resumes its per-prompt checkpoints. Re-running the command continues until
``n_trials`` trials are finished in total. Models are loaded once.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..config import Config, config_from_dict, set_by_path
from ..utils import slugify, write_json
from .calibration import calibrate
from .datasets import load_prompts
from .runner import Context, PromptRun


def _suggest(trial, path: str, spec: Dict[str, Any]):
    kind = spec.get("type", "float")
    if kind == "float":
        return trial.suggest_float(path, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)),
                                   step=spec.get("step"))
    if kind == "int":
        return trial.suggest_int(path, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False)),
                                 step=int(spec.get("step", 1)))
    if kind == "categorical":
        return trial.suggest_categorical(path, list(spec["choices"]))
    raise ValueError(f"tuning.search_space['{path}']: type must be float | int | categorical")


def _metric(summary: Dict[str, Any], run_dir: Path, metric: str) -> float:
    if metric == "best_fitness":
        return float(summary["best"]["fitness"])
    if metric == "improvement":
        return float(summary["improvement"]["fitness"])
    if metric == "auc":
        ev = pd.read_csv(run_dir / "evaluations.csv")
        ev = ev[ev["evaluation"] > 0]
        return float(ev["best_so_far"].mean()) if len(ev) else float(summary["best"]["fitness"])
    raise ValueError("tuning.metric must be best_fitness | improvement | auc")


def _sampler(optuna, cfg):
    t = cfg.tuning
    if t.sampler == "tpe":
        return optuna.samplers.TPESampler(seed=t.sampler_seed, multivariate=True)
    if t.sampler == "random":
        return optuna.samplers.RandomSampler(seed=t.sampler_seed)
    if t.sampler == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=t.sampler_seed)
    if t.sampler == "grid":
        grid = {}
        for path, spec in t.search_space.items():
            values = spec.get("grid", spec.get("choices"))
            if values is None:
                raise ValueError(f"grid sampler needs 'choices' or 'grid' for '{path}'")
            grid[path] = list(values)
        return optuna.samplers.GridSampler(grid, seed=t.sampler_seed)
    raise ValueError("tuning.sampler must be tpe | random | cmaes | grid")


def trial_config(cfg: Config, params: Dict[str, Any]) -> Config:
    data = cfg.to_dict()
    if cfg.tuning.budget is not None:
        data["budget"] = dict(cfg.tuning.budget.__dict__)
    for path, value in params.items():
        set_by_path(data, path, value)
    return config_from_dict(data)


def _norm_prompt(p: str) -> str:
    return " ".join(str(p).lower().split())


def check_disjoint_from_evaluation(cfg: Config, tuning_prompts: List[Dict]) -> None:
    """Tuning on prompts that are later used for evaluation leaks the test set: refuse."""
    if cfg.dataset.name is None and cfg.dataset.path is None:
        return  # no evaluation dataset configured
    evaluation = {_norm_prompt(it["prompt"]) for it in load_prompts(cfg.dataset)}
    shared = [it["prompt"] for it in tuning_prompts if _norm_prompt(it["prompt"]) in evaluation]
    if shared:
        raise ValueError(
            f"{len(shared)} of {len(tuning_prompts)} tuning prompts are also in the evaluation dataset "
            f"({cfg.dataset.name or cfg.dataset.path}), e.g. {shared[:3]}. Use disjoint prompt sets: e.g. the "
            "same shuffle/seed with tuning.dataset.limit = k and dataset.start = k, or a different dataset.")


def run_tuning(cfg: Config, study_dir) -> "optuna.Study":  # noqa: F821
    import optuna
    import warnings

    from optuna.storages import RDBStorage

    t = cfg.tuning
    if not t.search_space:
        raise ValueError("tuning.search_space is empty")
    fixed = [p for p in t.search_space if p.split(".")[0] in ("backend", "objectives")]
    if fixed:
        raise ValueError(f"Cannot tune {fixed}: models are loaded once per study. Tune optimizer, "
                         "search_space, evaluation or budget keys, or run separate studies.")
    prompts: List[Dict] = ([{"id": i, "prompt": p} for i, p in enumerate(t.prompts)] if t.prompts
                           else load_prompts(t.dataset))
    if not prompts:
        raise ValueError("No tuning prompts (set tuning.prompts or tuning.dataset)")
    check_disjoint_from_evaluation(cfg, prompts)
    study_dir = Path(study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(study_dir / "config.yaml")
    url = t.storage or f"sqlite:///{(study_dir / 'study.db').resolve()}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        try:  # optuna >= 4.9
            from optuna.storages import RetryHeartbeatStaleTrialCallback
            retry = {"heartbeat_stale_trial_callback": RetryHeartbeatStaleTrialCallback(max_retry=2)}
        except ImportError:
            from optuna.storages import RetryFailedTrialCallback
            retry = {"failed_trial_callback": RetryFailedTrialCallback(max_retry=2)}
        storage = RDBStorage(url, heartbeat_interval=60, grace_period=180, **retry)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5) if t.pruner == "median" else optuna.pruners.NopPruner()
    study = optuna.create_study(study_name=t.study_name, storage=storage, sampler=_sampler(optuna, cfg),
                                pruner=pruner, direction="maximize", load_if_exists=True)

    write_json(study_dir / "prompts.json", prompts)
    ctx = Context(cfg)
    cfg = calibrate(cfg, ctx, [it["prompt"] for it in prompts], study_dir / "calibration.json")

    def objective(trial):
        params = {path: _suggest(trial, path, spec) for path, spec in t.search_space.items()}
        tcfg = trial_config(cfg, params)
        tcfg.experiment.verbose = False
        key = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:10]
        tdir = study_dir / "trials" / key
        trial.set_user_attr("dir", str(tdir))
        values = []
        for i, item in enumerate(prompts):
            rd = tdir / f"{int(item['id']):04d}_{slugify(item['prompt'], 40)}"
            summary = PromptRun(tcfg, item["prompt"], rd, ctx, {"trial": trial.number}).run()
            values.append(_metric(summary, rd, t.metric))
            trial.report(float(np.mean(values)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        value = float(np.mean(values))
        print(f"[eigo] trial {trial.number}: {t.metric}={value:.4f} params={params}", flush=True)
        return value

    done = sum(tr.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for tr in study.trials)
    remaining = max(0, t.n_trials - done)
    print(f"[eigo] study '{t.study_name}': {done} finished trials, running {remaining} more", flush=True)
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=t.timeout_s, catch=(FloatingPointError,))
    write_tuning_report(study, cfg, study_dir)
    return study


def write_tuning_report(study, cfg: Config, study_dir: Path) -> None:
    import optuna

    df = study.trials_dataframe()
    df.to_csv(study_dir / "trials.csv", index=False)
    complete = [tr for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        return
    best = study.best_trial
    best_cfg = trial_config(cfg, best.params)
    best_cfg.save(study_dir / "best_config.yaml")
    importances = {}
    if len(complete) >= 4 and len(best.params) >= 2:
        try:
            importances = optuna.importance.get_param_importances(study)
        except Exception:
            importances = {}
    write_json(study_dir / "best.json", {"value": best.value, "params": best.params, "trial": best.number,
                                         "metric": cfg.tuning.metric, "n_complete": len(complete),
                                         "param_importances": importances})
    from ..reporting.plots import plot_tuning
    plot_tuning(df, study_dir / "tuning_history.png", importances, study_dir / "param_importances.png")
    print(f"[eigo] best trial {best.number}: {best.value:.4f} {best.params} -> {study_dir / 'best_config.yaml'}")
