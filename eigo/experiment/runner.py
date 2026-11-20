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
    summary.json          final metrics, written when the run stops
    plots/                evolution charts

Budget semantics: a generation is only started if all its candidates fit in
``max_evaluations``; the unmodified-prompt baseline is not counted. Time is
wall-clock of the search (models are loaded once, outside the run).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..backends import build_backend
from ..config import Config
from ..objectives import ObjectiveSuite
from ..optimizers import build_optimizer
from ..search import PromptEmbeddingSpace
from ..utils import (atomic_torch_save, hstack_images, save_image, to_jsonable, write_json)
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
        return cfg.backend == self.cfg.backend and cfg.objectives == self.cfg.objectives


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
                opt_info: Dict[str, float]) -> None:
        names = self.ctx.suite.names
        improved_idx = None
        for i in range(len(batch.fitness)):
            self.evaluations += 1 if generation > 0 else 0
            f = float(batch.fitness[i])
            is_best = f > self.best["fitness"]
            if is_best and (generation > 0 or self.cfg.experiment.baseline_counts_as_best):
                self.best = {"fitness": f, "scores": {k: float(batch.raw[k][i]) for k in names},
                             "evaluation": self.evaluations, "generation": generation, "x": np.array(X[i])}
                improved_idx = i
            row = {"evaluation": self.evaluations, "generation": generation, "fitness": f,
                   **{k: float(batch.raw[k][i]) for k in names}, "best_so_far": self.best["fitness"]}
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
               "fitness_std": float(f.std()), "fitness_min": float(f.min()), "fitness_max": float(f.max()),
               "best_so_far": self.best["fitness"]}
        for k in names:
            row[f"{k}_gen_best"] = float(batch.raw[k][gi])
            row[f"{k}_gen_mean"] = float(batch.raw[k].mean())
            row[f"{k}_best_so_far"] = self.best["scores"][k]
        row.update(time_generate_s=batch.time_generate, time_score_s=batch.time_score, time_optimizer_s=t_opt)
        row.update({f"opt_{k}": v for k, v in opt_info.items()})
        self.history.append(row)
        self.timing["generate_s"] += batch.time_generate
        self.timing["score_s"] += batch.time_score
        self.timing["optimizer_s"] += t_opt

    def elapsed(self) -> float:
        return self._elapsed_before + (time.perf_counter() - self._t_start)

    # ------------------------------------------------------------ checkpoint
    def _checkpoint(self, opt_state: Dict[str, Any]) -> None:
        atomic_torch_save({
            "version": CHECKPOINT_VERSION, "fingerprint": self.cfg.fingerprint(), "prompt": self.prompt,
            "optimizer": opt_state, "generation": self.generation, "evaluations": self.evaluations,
            "elapsed": self.elapsed(), "history": self.history, "eval_rows": self.eval_rows,
            "best": self.best, "baseline": self.baseline, "timing": self.timing,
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
        cfg.save(self.out / "config.yaml")

        enc = backend.encode_prompt(self.prompt)
        space = PromptEmbeddingSpace(enc, cfg.search_space, device=backend.device)
        evaluator = Evaluator(backend, suite, space, enc, cfg.evaluation.seeds)
        opt = build_optimizer(cfg.optimizer, space.dim, space.zeros())
        if opt.gradient_based:
            opt.to(backend.device)
        write_json(self.out / "run.json", {
            "prompt": self.prompt, "meta": self.meta, "fingerprint": cfg.fingerprint(),
            "backend": backend.describe(), "search_space": space.describe(), "objectives": suite.describe(),
            "optimizer": {"name": cfg.optimizer.name, "seed": cfg.optimizer.seed, "params": cfg.optimizer.params,
                          "popsize": getattr(opt, "popsize", None)},
            "seeds": cfg.evaluation.seeds})

        self.generation, self.evaluations = 0, 0
        self.history: List[Dict[str, Any]] = []
        self.eval_rows: List[Dict[str, Any]] = []
        self.timing = {"generate_s": 0.0, "score_s": 0.0, "optimizer_s": 0.0}
        self._elapsed_before = 0.0
        self._t_start = time.perf_counter()
        self.best = {"fitness": -np.inf}

        if not self._try_resume(opt):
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
            if opt.gradient_based:
                if b.max_evaluations is not None and self.evaluations + 1 > b.max_evaluations:
                    return "max_evaluations"
                x = opt.current()
                # copy now: x is a view of the parameter, which opt.step() updates in place
                X = x.detach().cpu().numpy().astype(np.float64).copy()
                fitness, batch = evaluator.evaluate_differentiable(x)
                t1 = time.perf_counter()
                opt.step(fitness)
                t_opt = time.perf_counter() - t1
            else:
                X = opt.ask()
                if b.max_evaluations is not None and self.evaluations + len(X) > b.max_evaluations:
                    opt.load_state_dict(pre_state)  # undo the ask so resume is exact
                    if self.evaluations == 0:
                        raise ValueError(f"budget.max_evaluations={b.max_evaluations} is smaller than one "
                                         f"generation ({len(X)} candidates)")
                    return "max_evaluations"
                t_ask = time.perf_counter() - t0
                batch = evaluator.evaluate(X)
                t1 = time.perf_counter()
                opt.tell(X, batch.fitness)
                t_opt = t_ask + time.perf_counter() - t1
            self.generation += 1
            self._record(batch, X, self.generation, t_opt, opt.info())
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
                    "backend": cfg.backend.name, "model_id": self.ctx.backend.model_id},
                   self.out / "best_embeddings.pt")

        total = self.elapsed()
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
            },
        }
        write_json(self.out / "summary.json", summary)
        try:
            from ..reporting import report_run
            report_run(self.out)
        except Exception as e:  # reporting must never lose a finished run
            self.log(f"warning: report generation failed: {e!r}")
        self.log(f"done ({stop_reason}): best {self.best['fitness']:.4f} vs baseline "
                 f"{self.baseline['fitness']:.4f} in {total:.1f}s -> {self.out}")
        return summary


def run_prompt(cfg: Config, prompt: str, out_dir, ctx: Optional[Context] = None,
               meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return PromptRun(cfg, prompt, out_dir, ctx, meta).run()
