"""Single-prompt optimisation run with checkpoint/resume.

Run directory layout::

    config.yaml           resolved config
    run.json              static description (prompt, backend, space, objectives)
    baseline.png          image of the unmodified prompt embedding (first seed)
    best.png              best image found (first seed); best_seeds.png if >1 seed
    images/               per-generation / per-evaluation images (save_images)
    population/gen_XXXX/  every individual: ind_XXX.png + population.npz (save_population)
    history.csv           one row per generation (row 0 = baseline)
    evaluations.csv       one row per evaluated candidate
    best_genotype.npy     best genotype
    best_embeddings.pt    decoded best embeddings + fixed tensors (re-render later)
    checkpoint.pt         resumable state (written atomically)
    summary.json          final metrics, written when the run stops (incl. held-out test seeds, cost,
                          and the machine: host and GPU model)
    calibration.json      zscore statistics (standalone runs; batches keep it in the batch dir)
    plots/                evolution charts

Budget semantics: a generation is only started if all its candidates fit in
``max_evaluations``; the unmodified-prompt baseline is not counted. Time is
wall-clock of the search (models are loaded once, outside the run).

``summary.json`` records why the run stopped (``stop_reason``): ``max_evaluations``,
``max_generations``, ``time_limit``, ``optimizer_stop`` or ``non_finite_gradient``. The
last one means a gradient-based optimiser got a non-finite gradient: that evaluation is
kept, the run of this prompt ends with the best found so far, and a batch goes on with
the next prompt.

``experiment.n_runs`` > 1 repeats the search with optimiser seeds
``optimizer.seed + r``; run 0 uses the given directory, run r the sibling
``<dir>__runXX``.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..backends import build_backend
from ..config import Config
from ..objectives import ObjectiveSuite
from ..objectives.combined import model_signature
from ..optimizers import build_optimizer
from ..search import PromptEmbeddingSpace
from ..utils import (atomic_torch_save, hstack_images, save_image, to_jsonable, write_json)
from .calibration import calibrate, needs_calibration
from .evaluator import EvalBatch, Evaluator

CHECKPOINT_VERSION = 1


class Context:
    """Models loaded once and shared across prompts and tuning trials."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        t0 = time.perf_counter()
        self.backend = build_backend(cfg.backend)
        self.suite = ObjectiveSuite(cfg.objectives, default_device=cfg.backend.device)
        self.load_time = time.perf_counter() - t0

    def matches(self, cfg: Config) -> bool:
        """Same models (weights, normalisation and statistics may differ per run)."""
        return cfg.backend == self.cfg.backend and model_signature(cfg.objectives) == self.suite.signature


class PromptRun:
    def __init__(self, cfg: Config, prompt: str, out_dir, ctx: Optional[Context] = None,
                 meta: Optional[Dict[str, Any]] = None):
        self.cfg = cfg
        self.prompt = prompt
        self.out = Path(out_dir)
        self.ctx = ctx if ctx is not None else Context(cfg)
        if not self.ctx.matches(cfg):
            raise ValueError("Context was built for a different backend/objectives config")
        self.meta = meta or {}
        self.verbose = cfg.experiment.verbose

    # ----------------------------------------------------------------- utils
    def log(self, msg: str) -> None:
        if self.verbose:
            print(f"[eigo] {msg}", flush=True)

    def _save_candidate_image(self, imgs: np.ndarray, path: Path) -> None:
        """imgs: (S, H, W, 3) for one candidate; saves seed 0, plus a grid if S > 1."""
        save_image(imgs[0], path)
        if len(imgs) > 1:
            save_image(hstack_images(list(imgs)), path.with_name(path.stem + "_seeds.png"))

    def _save_population(self, batch: EvalBatch, X: np.ndarray, generation: int) -> None:
        """Every individual of one generation: images + genotypes, fitness and raw scores."""
        d = self.out / "population" / f"gen_{generation:04d}"
        d.mkdir(parents=True, exist_ok=True)
        n = len(batch.fitness)
        first_eval = self.evaluations - n + 1
        for i in range(n):
            self._save_candidate_image(batch.images[i], d / f"ind_{i:03d}.png")
        np.savez(d / "population.npz",
                 genotypes=np.asarray(X, dtype=np.float32),
                 fitness=np.asarray(batch.fitness, dtype=np.float64),
                 evaluation=np.arange(first_eval, first_eval + n),
                 **{f"score_{k}": np.asarray(batch.raw[k], dtype=np.float64) for k in self.ctx.suite.names})

    def _eta(self) -> Optional[float]:
        """Estimated seconds left for this prompt, from the mean generation time so far."""
        b = self.cfg.budget
        if self.generation < 1 or len(self.history) < 2:
            return None
        per_gen = (self.history[-1]["elapsed_s"] - self.history[0]["elapsed_s"]) / self.generation
        gen_size = self.history[-1]["n_candidates"]
        remaining = []
        if b.max_evaluations is not None:
            remaining.append(max(0, b.max_evaluations - self.evaluations) // max(1, gen_size))
        if b.max_generations is not None:
            remaining.append(max(0, b.max_generations - self.generation))
        eta = min(remaining) * per_gen if remaining else None
        if b.time_limit_s is not None:
            left = max(0.0, b.time_limit_s - self.elapsed())
            eta = left if eta is None else min(eta, left)
        return eta

    @staticmethod
    def _fmt_time(s: Optional[float]) -> str:
        if s is None:
            return "?"
        s = int(round(s))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h}h{m:02d}m{sec:02d}s" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")

    def _total_generations(self) -> Optional[int]:
        b = self.cfg.budget
        totals = []
        if b.max_evaluations is not None and self.history:
            totals.append(b.max_evaluations // max(1, self.history[-1]["n_candidates"]))
        if b.max_generations is not None:
            totals.append(b.max_generations)
        return min(totals) if totals else None

    def _log_generation(self, h: Dict[str, Any]) -> None:
        """Two lines per generation: progress/fitness/timing, then raw objective scores."""
        if not self.verbose:
            return
        b = self.cfg.budget
        total_gen = self._total_generations()
        gen = f"{self.generation}/{total_gen}" if total_gen else f"{self.generation}"
        evals = f"{self.evaluations}/{b.max_evaluations}" if b.max_evaluations else f"{self.evaluations}"
        self.log(f"gen {gen} | evals {evals} | fitness gen best {h['fitness_best']:.4f} "
                 f"mean {h['fitness_mean']:.4f}±{h['fitness_std']:.4f} | best {self.best['fitness']:.4f} "
                 f"| elapsed {self._fmt_time(h['elapsed_s'])} | ETA {self._fmt_time(self._eta())}")
        names = self.ctx.suite.names
        gen_best = " ".join(f"{k}={h[f'{k}_gen_best']:.4f}" for k in names)
        gen_mean = " ".join(f"{k}={h[f'{k}_gen_mean']:.4f}" for k in names)
        best = " ".join(f"{k}={h[f'{k}_best_so_far']:.4f}" for k in names)
        self.log(f"    scores | gen best: {gen_best} | gen mean: {gen_mean} | best: {best}")

    def _record(self, batch: EvalBatch, X: np.ndarray, generation: int, t_opt: float,
                opt_info: Dict[str, float], seeds: Optional[np.ndarray] = None) -> None:
        names = self.ctx.suite.names
        improved_idx = None
        for i in range(len(batch.fitness)):
            self.evaluations += 1 if generation > 0 else 0
            f = float(batch.fitness[i])
            is_best = f > self.best["fitness"]
            if is_best and (generation > 0 or self.cfg.experiment.baseline_counts_as_best):
                self.best = {"fitness": f, "scores": {k: float(batch.raw[k][i]) for k in names},
                             "evaluation": self.evaluations, "generation": generation, "x": np.array(X[i])}
                if seeds is not None:
                    self.best["seeds"] = [int(v) for v in seeds[i]]
                improved_idx = i
            row = {"evaluation": self.evaluations, "generation": generation, "fitness": f,
                   **{k: float(batch.raw[k][i]) for k in names}, "best_so_far": self._best_so_far()}
            if seeds is not None:
                row["noise_seeds"] = " ".join(str(int(v)) for v in seeds[i])
            self.eval_rows.append(row)
            mode = self.cfg.experiment.save_images
            if mode == "all":
                self._save_candidate_image(batch.images[i], self.out / "images" / f"eval_{self.evaluations:05d}.png")
        if improved_idx is not None:
            self._save_candidate_image(batch.images[improved_idx], self.out / "best.png")
        gi = int(np.argmax(batch.fitness))
        if self.cfg.experiment.save_images == "generation_best" and generation > 0:
            self._save_candidate_image(batch.images[gi], self.out / "images" / f"gen_{generation:04d}.png")
        if self.cfg.experiment.save_population and generation > 0:
            self._save_population(batch, X, generation)
        f = batch.fitness
        row = {"generation": generation, "evaluations": self.evaluations, "elapsed_s": self.elapsed(),
               "n_candidates": len(f), "fitness_best": float(f.max()), "fitness_mean": float(f.mean()),
               "fitness_std": float(f.std(ddof=1)) if len(f) > 1 else 0.0, "fitness_min": float(f.min()), "fitness_max": float(f.max()),
               "best_so_far": self._best_so_far()}
        for k in names:
            row[f"{k}_gen_best"] = float(batch.raw[k][gi])
            row[f"{k}_gen_mean"] = float(batch.raw[k].mean())
            row[f"{k}_best_so_far"] = self._best_so_far(k)
        row.update(time_generate_s=batch.time_generate, time_score_s=batch.time_score, time_optimizer_s=t_opt)
        row.update({f"opt_{k}": v for k, v in opt_info.items()})
        self.history.append(row)
        self.timing["generate_s"] += batch.time_generate
        self.timing["score_s"] += batch.time_score
        self.timing["optimizer_s"] += t_opt

    def _best_so_far(self, key: Optional[str] = None) -> float:
        """Best-so-far fitness (or raw score ``key`` of that individual); NaN while there is
        no best yet (the baseline row when ``baseline_counts_as_best`` is false)."""
        if not np.isfinite(self.best["fitness"]):
            return float("nan")
        return float(self.best["fitness"] if key is None else self.best["scores"][key])

    def elapsed(self) -> float:
        return self._elapsed_before + (time.perf_counter() - self._t_start)

    # ------------------------------------------------------------ checkpoint
    def _checkpoint(self, opt_state: Dict[str, Any]) -> None:
        atomic_torch_save({
            "version": CHECKPOINT_VERSION, "fingerprint": self.cfg.fingerprint(), "prompt": self.prompt,
            "optimizer": opt_state, "generation": self.generation, "evaluations": self.evaluations,
            "elapsed": self.elapsed(), "history": self.history, "eval_rows": self.eval_rows,
            "best": self.best, "baseline": self.baseline, "timing": self.timing,
            "baseline_counts_as_best": bool(self.cfg.experiment.baseline_counts_as_best),
        }, self.out / "checkpoint.pt")

    def _try_resume(self, opt) -> bool:
        path = self.out / "checkpoint.pt"
        if not path.exists():
            return False
        if not self.cfg.experiment.resume:
            self.log(f"checkpoint in {self.out} ignored (experiment.resume=false); starting over")
            return False
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("version") != CHECKPOINT_VERSION:
            raise RuntimeError(f"Checkpoint version {ck.get('version')} != {CHECKPOINT_VERSION}")
        if ck["fingerprint"] != self.cfg.fingerprint() or ck["prompt"] != self.prompt:
            raise RuntimeError(f"Checkpoint in {self.out} was produced by a different config or prompt. "
                               "Use another output directory or set experiment.resume=false.")
        stored = ck.get("baseline_counts_as_best", self._previous_counts)
        current = bool(self.cfg.experiment.baseline_counts_as_best)
        if stored is not None and bool(stored) != current:
            raise RuntimeError(
                f"The checkpoint in {self.out} was made with experiment.baseline_counts_as_best: "
                f"{str(bool(stored)).lower()} (the default before eigo 2.1 was true). Set it to that value to "
                "resume, or start over with experiment.resume: false.")
        opt.load_state_dict(ck["optimizer"])
        self.generation, self.evaluations = ck["generation"], ck["evaluations"]
        self._elapsed_before = ck["elapsed"]
        self.history, self.eval_rows = ck["history"], ck["eval_rows"]
        self.best, self.baseline, self.timing = ck["best"], ck["baseline"], ck["timing"]
        self.log(f"resumed from generation {self.generation} ({self.evaluations} evaluations)")
        return True

    # ------------------------------------------------------------------- run
    def run(self) -> Dict[str, Any]:
        cfg, backend, suite = self.cfg, self.ctx.backend, self.ctx.suite
        if cfg.experiment.save_images not in ("best", "generation_best", "all"):
            raise ValueError("experiment.save_images must be best | generation_best | all")
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "images").mkdir(exist_ok=True)
        if needs_calibration(cfg):  # standalone run: calibrate on this prompt
            cfg = self.cfg = calibrate(cfg, self.ctx, [self.prompt], self.out / "calibration.json")
        check_test_seeds(cfg)
        suite.configure(cfg.objectives)
        self._previous_counts = saved_baseline_counts(self.out)  # for checkpoints older than 2.1

        enc = backend.encode_prompt(self.prompt)
        space = PromptEmbeddingSpace(enc, cfg.search_space, device=backend.device)
        evaluator = Evaluator(backend, suite, space, enc, cfg.evaluation.seeds)
        opt = build_optimizer(cfg.optimizer, space.dim, space.zeros(), bound=cfg.search_space.bound)
        space.clip_bound = not opt.handles_bounds
        if cfg.search_space.bound is not None and space.clip_bound:
            self.log(f"search_space.bound={cfg.search_space.bound}: {cfg.optimizer.name} does not handle bounds; "
                     "genotypes are clipped when decoded")
        budget_warning(cfg, opt)
        if opt.gradient_based:
            opt.to(backend.device)
        write_json(self.out / "run.json", {
            "prompt": self.prompt, "meta": self.meta, "fingerprint": cfg.fingerprint(),
            "backend": backend.describe(), "search_space": space.describe(), "objectives": suite.describe(),
            "optimizer": {"name": cfg.optimizer.name, "seed": cfg.optimizer.seed, "params": cfg.optimizer.params,
                          "popsize": getattr(opt, "popsize", None)},
            "seeds": cfg.evaluation.seeds, "test_seeds": cfg.evaluation.test_seeds,
            "eval_only": suite.eval_only_names})

        self.generation, self.evaluations = 0, 0
        self.history: List[Dict[str, Any]] = []
        self.eval_rows: List[Dict[str, Any]] = []
        self.timing = {"generate_s": 0.0, "score_s": 0.0, "optimizer_s": 0.0}
        self._elapsed_before = 0.0
        self._t_start = time.perf_counter()
        self.best = {"fitness": -np.inf}

        resumed = self._try_resume(opt)
        # saved only once the checkpoint (if any) is accepted, so a refused resume leaves the
        # record of how the run was made untouched
        cfg.save(self.out / "config.yaml")
        if not resumed:
            self.log(f"prompt: {self.prompt!r} | dim={space.dim} | optimizer={cfg.optimizer.name}")
            batch = evaluator.evaluate(space.zeros()[None])
            self.baseline = {"fitness": float(batch.fitness[0]),
                             "scores": {k: float(v[0]) for k, v in batch.raw.items()}}
            self._save_candidate_image(batch.images[0], self.out / "baseline.png")
            if not cfg.experiment.baseline_counts_as_best:
                self.best = {"fitness": -np.inf, "scores": dict(self.baseline["scores"]),
                             "evaluation": 0, "generation": 0, "x": space.zeros()}
            self._record(batch, space.zeros()[None], 0, 0.0, {})
            self.log(f"baseline fitness {self.baseline['fitness']:.4f} "
                     + " ".join(f"{k}={v:.4f}" for k, v in self.baseline["scores"].items()))
            self._checkpoint(opt.state_dict())

        stop_reason = self._loop(opt, evaluator)
        self._checkpoint(opt.state_dict())
        return self._finish(stop_reason, space, enc, opt)

    def _evaluate_test(self, space, enc, best_x: np.ndarray) -> Optional[Dict[str, Any]]:
        """Re-render baseline and best genotype on the held-out test seeds and score them."""
        seeds = list(self.cfg.evaluation.test_seeds)
        if not seeds:
            return None
        ev = Evaluator(self.ctx.backend, self.ctx.suite, space, enc, seeds)
        batch = ev.evaluate(np.stack([space.zeros(), np.asarray(best_x, dtype=np.float64)]))
        pts = {}
        for i, name in enumerate(("baseline", "best")):
            pts[name] = {"fitness": float(batch.fitness[i]), "scores": {k: float(v[i]) for k, v in batch.raw.items()}}
        self._save_candidate_image(batch.images[0], self.out / "test_baseline.png")
        self._save_candidate_image(batch.images[1], self.out / "test_best.png")
        return {"seeds": seeds, **pts,
                "improvement": {"fitness": pts["best"]["fitness"] - pts["baseline"]["fitness"],
                                "scores": {k: pts["best"]["scores"][k] - pts["baseline"]["scores"][k]
                                           for k in pts["best"]["scores"]}}}

    def _pre_limits(self) -> Optional[str]:
        b = self.cfg.budget
        if b.max_generations is not None and self.generation >= b.max_generations:
            return "max_generations"
        if b.time_limit_s is not None and self.elapsed() >= b.time_limit_s:
            return "time_limit"
        if b.max_evaluations is None and b.max_generations is None and b.time_limit_s is None:
            raise ValueError("Set at least one of budget.max_evaluations / max_generations / time_limit_s")
        return None

    def _loop(self, opt, evaluator: Evaluator) -> str:
        b = self.cfg.budget
        every = self.cfg.experiment.checkpoint_every
        while True:
            reason = self._pre_limits()
            if reason:
                return reason
            if opt.stop():
                return "optimizer_stop"
            pre_state = opt.state_dict()
            t0 = time.perf_counter()
            seeds = None
            if opt.gradient_based:
                if b.max_evaluations is not None and self.evaluations + 1 > b.max_evaluations:
                    return "max_evaluations"
                x = opt.current()
                # copy now: x is a view of the parameter, which opt.step() updates in place
                X = x.detach().cpu().numpy().astype(np.float64).copy()
                fitness, batch = evaluator.evaluate_differentiable(x)
                t1 = time.perf_counter()
                try:
                    opt.step(fitness)
                except FloatingPointError as e:
                    # The point itself was rendered and scored (it may even be the best so far);
                    # only the update failed. Keep what this prompt found and stop it here, so
                    # that one bad gradient does not abort a whole batch (eigo 3.0).
                    self.generation += 1
                    self._record(batch, X, self.generation, time.perf_counter() - t1, opt.info(), None)
                    self._log_generation(self.history[-1])
                    self.log(f"stopping this prompt after {self.evaluations} evaluations: {e}")
                    return "non_finite_gradient"
                t_opt = time.perf_counter() - t1
            else:
                X = opt.ask()
                seeds = opt.candidate_seeds(len(self.cfg.evaluation.seeds))
                if b.max_evaluations is not None and self.evaluations + len(X) > b.max_evaluations:
                    opt.load_state_dict(pre_state)  # undo the ask so resume is exact
                    if self.evaluations == 0:
                        raise ValueError(f"budget.max_evaluations={b.max_evaluations} is smaller than one "
                                         f"generation ({len(X)} candidates)")
                    return "max_evaluations"
                t_ask = time.perf_counter() - t0
                batch = evaluator.evaluate(X, seeds)
                t1 = time.perf_counter()
                opt.tell(X, batch.fitness)
                t_opt = t_ask + time.perf_counter() - t1
            self.generation += 1
            self._record(batch, X, self.generation, t_opt, opt.info(),
                         None if opt.gradient_based else seeds)
            h = self.history[-1]
            self._log_generation(h)
            if every and self.generation % every == 0:
                self._checkpoint(opt.state_dict())

    def _finish(self, stop_reason: str, space, enc, opt) -> Dict[str, Any]:
        cfg = self.cfg
        pd.DataFrame(self.history).to_csv(self.out / "history.csv", index=False)
        pd.DataFrame(self.eval_rows).to_csv(self.out / "evaluations.csv", index=False)
        best_x = np.asarray(self.best.get("x", space.zeros()))
        np.save(self.out / "best_genotype.npy", best_x)
        np.save(self.out / "final_center.npy", np.asarray(opt.center))
        comps = {k: v.detach().cpu() for k, v in space.decode(best_x[None]).items()}
        torch.save({"prompt": self.prompt, "components": comps,
                    "fixed": {k: v.detach().cpu() for k, v in enc.fixed.items()},
                    "backend": cfg.backend.name, "model_id": self.ctx.backend.model_id,
                    "seeds": self.best.get("seeds", list(cfg.evaluation.seeds))},
                   self.out / "best_embeddings.pt")

        total = self.elapsed()
        t_test = time.perf_counter()
        test = self._evaluate_test(space, enc, best_x)
        t_test = time.perf_counter() - t_test
        n_gen = max(1, self.generation)
        summary = {
            "prompt": self.prompt, "meta": self.meta, "status": "completed", "stop_reason": stop_reason,
            "fingerprint": cfg.fingerprint(), "budget": to_jsonable(cfg.budget.__dict__),
            "backend": cfg.backend.name, "model_id": self.ctx.backend.model_id,
            "optimizer": cfg.optimizer.name, "optimizer_params": cfg.optimizer.params,
            "dim": space.dim, "objectives": self.ctx.suite.names,
            "evaluations": self.evaluations, "generations": self.generation,
            "baseline": self.baseline,
            "best": {k: v for k, v in self.best.items() if k != "x"},
            "improvement": {
                "fitness": self.best["fitness"] - self.baseline["fitness"],
                "scores": {k: self.best["scores"][k] - self.baseline["scores"][k] for k in self.baseline["scores"]},
            },
            "time": {
                "total_s": total, **self.timing,
                "overhead_s": total - sum(self.timing.values()),
                "per_evaluation_s": total / max(1, self.evaluations),
                "per_generation_s": total / n_gen,
                "test_s": t_test,  # held-out re-rendering, not part of total_s
            },
            "cost": evaluation_cost(cfg, self.ctx.backend, opt, self.evaluations, total),
            "machine": machine_info(self.ctx.backend.device),
            "seeds": list(cfg.evaluation.seeds),
            "eval_only": self.ctx.suite.eval_only_names,
            "normalization": {"type": cfg.objectives.normalization,
                              "stats": {k: {"mean": it["mean"], "std": it["std"]}
                                        for k, it in self.ctx.suite.describe()["items"].items()
                                        if it["mean"] is not None}},
            "test": test,
        }
        write_json(self.out / "summary.json", summary)
        if test is not None:
            self.log(f"held-out seeds {test['seeds']}: best {test['best']['fitness']:.4f} vs baseline "
                     f"{test['baseline']['fitness']:.4f}")
        try:
            from ..reporting import report_run
            report_run(self.out)
        except Exception as e:  # reporting must never lose a finished run
            self.log(f"warning: report generation failed: {e!r}")
        self.log(f"done ({stop_reason}): best {self.best['fitness']:.4f} vs baseline "
                 f"{self.baseline['fitness']:.4f} in {total:.1f}s -> {self.out}")
        return summary


def machine_info(device) -> Dict[str, Any]:
    """Where a run was made: wall-clock times only compare between runs on the same GPU model."""
    import socket

    info: Dict[str, Any] = {"host": socket.gethostname().split(".")[0], "gpu": None, "gpu_memory_gb": None,
                            "torch": torch.__version__}
    try:
        d = torch.device(device)
        if d.type == "cuda" and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(d)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(d).total_memory / 2 ** 30, 1)
    except Exception:  # never lose a finished run over a hardware query
        pass
    return info


def saved_baseline_counts(run_dir) -> Optional[bool]:
    """``experiment.baseline_counts_as_best`` recorded in a run directory's config.yaml."""
    p = Path(run_dir) / "config.yaml"
    if not p.exists():
        return None
    try:
        import yaml
        value = (yaml.safe_load(p.read_text()) or {}).get("experiment", {}).get("baseline_counts_as_best")
    except Exception:
        return None
    return None if value is None else bool(value)


def check_test_seeds(cfg: Config) -> None:
    overlap = set(cfg.evaluation.test_seeds) & set(cfg.evaluation.seeds)
    if overlap:
        raise ValueError(f"evaluation.test_seeds must be disjoint from evaluation.seeds (shared: {sorted(overlap)})")


def planned_evaluations(opt, max_evaluations: int) -> int:
    """Evaluations a run will actually use: whole generations only."""
    first, nxt = opt.generation_sizes()
    if max_evaluations < first:
        return 0
    return first + ((max_evaluations - first) // nxt) * nxt if nxt > 0 else first


def budget_warning(cfg: Config, opt) -> Optional[str]:
    """Warn when budget.max_evaluations leaves part of a generation unused."""
    b = cfg.budget.max_evaluations
    if b is None:
        return None
    used = planned_evaluations(opt, b)
    if used == b or used == 0:
        return None
    first, nxt = opt.generation_sizes()
    msg = (f"budget.max_evaluations={b} is not a whole number of generations for {cfg.optimizer.name} "
           f"(first generation {first}, then {nxt} per generation): only {used} evaluations will be used. "
           f"Use {used} or {used + nxt} so that methods compared at the same budget really get it.")
    print(f"[eigo] warning: {msg}", flush=True)  # some libraries silence the warnings module
    warnings.warn(msg, stacklevel=2)
    return msg


#: Version of the NFE cost model stored in summary.json. Summaries without it used the
#: pre-"frozen" model (gradient step = 3 forwards, 4 with checkpointing) and are corrected
#: by ``nfe_per_evaluation`` when compared.
COST_MODEL = "frozen_weights"


def gradient_factor(checkpointing: bool) -> float:
    """Forward-equivalents of a gradient step through frozen networks: forward (1) +
    activation-only backward (~1) + recomputation with gradient checkpointing (1)."""
    return 2.0 + (1.0 if checkpointing else 0.0)


def nfe_per_evaluation(summary: Dict[str, Any]) -> Optional[float]:
    """NFE-equivalents per evaluation of a finished run under the current cost model."""
    cost = summary.get("cost") or {}
    per_eval = cost.get("nfe_equiv_per_evaluation")
    if not per_eval:
        return None
    factor = float(cost.get("gradient_factor", 1.0))
    if factor > 1.0 and cost.get("cost_model") != COST_MODEL:  # old model: one forward too many
        per_eval = float(per_eval) * (factor - 1.0) / factor
    return float(per_eval)


def evaluation_cost(cfg: Config, backend, opt, evaluations: int, total_s: float) -> Dict[str, Any]:
    """Compute cost of the search in denoiser function evaluations (NFE).

    nfe_per_image = steps x (2 with classifier-free guidance, else 1). A gradient step
    costs a forward and a backward pass. Every weight is frozen, so the backward pass only
    propagates gradients through the activations (~1 forward, not the ~2 of training,
    where weight gradients are also needed): 2 forward-equivalents, plus one more forward
    when gradient checkpointing recomputes activations (see ``gradient_factor``).
    Reward-model and VAE passes and reference renders are not included (see wall-clock).
    """
    steps = int(getattr(backend, "steps", 0) or 0)
    nfe_image = steps * (2 if getattr(backend, "do_cfg", False) else 1)
    n_seeds = len(cfg.evaluation.seeds)
    factor = gradient_factor(cfg.backend.gradient_checkpointing) if opt.gradient_based else 1.0
    per_eval = nfe_image * n_seeds * factor
    return {"nfe_per_image": nfe_image, "images_per_evaluation": n_seeds, "gradient_factor": factor,
            "cost_model": COST_MODEL, "nfe_equiv_per_evaluation": per_eval, "nfe_equiv_total": per_eval * evaluations,
            "wall_clock_per_evaluation_s": total_s / max(1, evaluations)}


def run_dirs(out_dir, n_runs: int) -> List[Path]:
    """Directories of the independent runs of one prompt (run 0 = ``out_dir``)."""
    out_dir = Path(out_dir)
    return [out_dir] + [out_dir.with_name(f"{out_dir.name}__run{r:02d}") for r in range(1, max(1, n_runs))]


def run_config(cfg: Config, r: int) -> Config:
    """Config of independent run ``r``: optimiser seed shifted by r."""
    if r == 0:
        return cfg
    c = cfg.copy()
    c.optimizer.seed = int(cfg.optimizer.seed) + r
    return c


def run_prompt(cfg: Config, prompt: str, out_dir, ctx: Optional[Context] = None,
               meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Optimise one prompt (``experiment.n_runs`` independent runs).

    Returns the summary of run 0; with n_runs > 1 it also holds ``runs``: all summaries.
    """
    ctx = ctx if ctx is not None else Context(cfg)
    if needs_calibration(cfg):  # one calibration shared by all runs of this prompt
        cfg = calibrate(cfg, ctx, [prompt], Path(out_dir) / "calibration.json")
    n = max(1, int(cfg.experiment.n_runs))
    summaries = [PromptRun(run_config(cfg, r), prompt, d, ctx, {**(meta or {}), "run": r}).run()
                 for r, d in enumerate(run_dirs(out_dir, n))]
    if n == 1:
        return summaries[0]
    return {**summaries[0], "runs": summaries}
