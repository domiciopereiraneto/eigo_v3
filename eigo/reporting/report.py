"""Reports for a single run, a batch of prompts, and comparisons of batches.

Batch metrics (per objective and for the combined fitness) are computed over
prompts: average, min, max, std (ddof=1) of the baseline score, the best score and
the improvement, plus the share of prompts that improved. With several runs per
prompt (``experiment.n_runs``) values are first averaged over the runs of each
prompt. Held-out scorers (``eval_only``) are reported like the others and marked as
such; held-out seeds (``evaluation.test_seeds``) are reported as ``test_*``.
Execution time is reported in total, per prompt (avg/min/max/std), per evaluation,
and split into image generation / scoring / optimiser / overhead; compute cost is
also given in denoiser evaluations (NFE-equivalents, see ``runner.evaluation_cost``).

Comparisons of batches are paired over the prompts shared by all batches and
evaluated at a common budget (the smallest evaluation count - or NFE-equivalent
budget - reached by every run), with Wilcoxon / Friedman+Holm tests, Vargha-Delaney
A12 and bootstrap confidence intervals (see ``stats.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..utils import read_json, write_json
from . import plots
from .stats import bootstrap_ci, compare_methods, sample_std

STATS = ("mean", "min", "max", "std")


# ------------------------------------------------------------------ helpers
def _stats(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {s: float("nan") for s in STATS}
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "std": sample_std(v)}


def _fmt(x, digits=4) -> str:
    if isinstance(x, (float, np.floating)):
        return "nan" if not np.isfinite(x) else f"{x:.{digits}f}"
    return str(x)


def _md_table(df: pd.DataFrame, digits: int = 4) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [_fmt(v, digits) for v in row.values]) + " |")
    return "\n".join(lines)


def _baseline_counts(run_dir: Path) -> bool:
    try:
        import yaml
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        return bool(cfg["experiment"].get("baseline_counts_as_best", False))
    except Exception:
        return False


def best_so_far_curve(run_dir: Path, column: str, max_eval: Optional[int] = None) -> np.ndarray:
    """Value of ``column`` for the best-fitness candidate so far, per evaluation 0..max_eval.

    For raw objective columns this is the score of the best-*fitness* individual
    (what the optimiser returns), not the per-objective maximum. Index 0 is the
    baseline; it competes for "best" only if ``baseline_counts_as_best``.
    """
    ev = pd.read_csv(run_dir / "evaluations.csv").sort_values("evaluation", kind="stable")
    n = int(ev["evaluation"].max()) if max_eval is None else int(max_eval)
    counts = _baseline_counts(run_dir)
    out = np.full(n + 1, np.nan)
    best_f, cur = -np.inf, np.nan
    for e, f, v in zip(ev["evaluation"].to_numpy(), ev["fitness"].to_numpy(), ev[column].to_numpy()):
        e = int(e)
        if e == 0:
            cur = v  # displayed starting point
            if counts:
                best_f = f
        elif f > best_f:
            best_f, cur = f, v
        if e <= n:
            out[e] = cur
    return pd.Series(out).ffill().to_numpy()


def _aggregate_curves(run_dirs: List[Path], columns: List[str],
                      relative: bool = False) -> Dict[str, Dict[str, np.ndarray]]:
    """Mean/std over runs of best-so-far curves on a common evaluation grid.

    ``relative``: subtract each run's baseline (evaluation 0) first, i.e. aggregate
    the paired improvement, which removes between-prompt variance.
    """
    lengths = [int(pd.read_csv(d / "evaluations.csv")["evaluation"].max()) for d in run_dirs]
    n = min(lengths) if lengths else 0
    out = {}
    for col in columns:
        mat = np.stack([best_so_far_curve(d, col, n) for d in run_dirs])
        if relative:
            mat = mat - mat[:, :1]
        std = np.nanstd(mat, 0, ddof=1) if len(mat) > 1 else np.zeros(mat.shape[1])
        out[col] = {"x": np.arange(n + 1), "mean": np.nanmean(mat, 0), "std": std}
    return out


# --------------------------------------------------------------------- run
def report_run(run_dir) -> None:
    run_dir = Path(run_dir)
    s = read_json(run_dir / "summary.json")
    h = pd.read_csv(run_dir / "history.csv")
    pdir = run_dir / "plots"
    pdir.mkdir(exist_ok=True)
    plots.plot_run_evolution(h, pdir / "evolution.png", title=f"Fitness evolution — {s['optimizer']}")
    plots.plot_run_objectives(h, s["objectives"], pdir / "objectives.png")
    t = s["time"]
    plots.plot_time_breakdown({"image generation": t["generate_s"], "scoring": t["score_s"],
                               "optimiser": t["optimizer_s"], "other": max(0.0, t["overhead_s"])},
                              pdir / "time.png", title=f"Execution time — total {t['total_s']:.1f}s")
    if (run_dir / "baseline.png").exists() and (run_dir / "best.png").exists():
        from PIL import Image
        from ..utils import hstack_images, save_image
        save_image(hstack_images([np.asarray(Image.open(run_dir / "baseline.png").convert("RGB")),
                                  np.asarray(Image.open(run_dir / "best.png").convert("RGB"))]),
                   run_dir / "comparison.png")

    rows = {"fitness": (s["baseline"]["fitness"], s["best"]["fitness"])}
    rows.update({k: (s["baseline"]["scores"][k], s["best"]["scores"][k]) for k in s["objectives"]})
    df = pd.DataFrame({"baseline": [v[0] for v in rows.values()], "best": [v[1] for v in rows.values()]},
                      index=list(rows))
    df["improvement"] = df["best"] - df["baseline"]
    test = s.get("test")
    if test:
        df["test_baseline"] = [test["baseline"]["fitness"]] + [test["baseline"]["scores"][k] for k in s["objectives"]]
        df["test_best"] = [test["best"]["fitness"]] + [test["best"]["scores"][k] for k in s["objectives"]]
        df["test_improvement"] = df["test_best"] - df["test_baseline"]
    held = set(s.get("eval_only", []))
    df.index = [f"{k} (held-out)" if k in held else k for k in df.index]
    df.index.name = "metric"
    cost = s.get("cost")
    extra = []
    if test:
        extra.append(f"`test_*`: re-rendered on the held-out seeds {test['seeds']} (search seeds "
                     f"{s.get('seeds')}).\n")
    if held:
        extra.append("Held-out scorers are logged but not part of the fitness.\n")
    if cost:
        extra.append(f"Cost: {cost['nfe_equiv_total']:.0f} NFE-equivalents ({cost['nfe_equiv_per_evaluation']:.0f} "
                     f"per evaluation), {cost['wall_clock_per_evaluation_s']:.2f}s per evaluation.\n")
    md = [f"# Run report\n", f"**Prompt:** {s['prompt']}\n",
          f"Backend `{s['backend']}` ({s['model_id']}), optimiser `{s['optimizer']}` {s['optimizer_params']}, "
          f"dim {s['dim']}. Stopped by `{s['stop_reason']}` after {s['evaluations']} evaluations / "
          f"{s['generations']} generations; best found at evaluation {s['best'].get('evaluation')}.\n",
          "## Scores\n", _md_table(df), "", *extra, "\n## Execution time\n",
          _md_table(pd.DataFrame({"seconds": {k: v for k, v in t.items()}}).rename_axis("time")),
          "\n## Images\n", "Baseline (left) vs best (right):\n\n![comparison](comparison.png)\n",
          "## Charts\n", "![evolution](plots/evolution.png)\n", "![objectives](plots/objectives.png)\n",
          "![time](plots/time.png)\n"]
    (run_dir / "report.md").write_text("\n".join(md))


# ------------------------------------------------------------------- batch
#: stop reasons that end a run before its budget is used (reported per batch)
EARLY_STOPS = ("non_finite_gradient", "optimizer_stop")


def collect_runs(batch_dir: Path) -> List[Path]:
    return sorted(p.parent for p in (Path(batch_dir) / "prompts").glob("*/summary.json"))


def run_row(d: Path, s: Dict, objectives: List[str]) -> Dict:
    """One row of per-run values (search and, if present, held-out test seeds)."""
    row = {"run_dir": d.name, "prompt": s["prompt"], "category": (s.get("meta") or {}).get("category"),
           "run": int((s.get("meta") or {}).get("run", 0)), "stop_reason": s.get("stop_reason"),
           "evaluations": s["evaluations"], "generations": s["generations"],
           "fitness_baseline": s["baseline"]["fitness"], "fitness_best": s["best"]["fitness"],
           "fitness_improvement": s["improvement"]["fitness"], "time_total_s": s["time"]["total_s"],
           "time_generate_s": s["time"]["generate_s"], "time_score_s": s["time"]["score_s"],
           "time_optimizer_s": s["time"]["optimizer_s"], "time_per_eval_s": s["time"]["per_evaluation_s"]}
    machine = s.get("machine") or {}  # absent in runs made before eigo 3.0
    row["host"], row["gpu"] = machine.get("host"), machine.get("gpu")
    cost = s.get("cost") or {}
    row["nfe_equiv_total"] = cost.get("nfe_equiv_total", np.nan)
    row["nfe_equiv_per_eval"] = cost.get("nfe_equiv_per_evaluation", np.nan)
    for k in objectives:
        row[f"{k}_baseline"] = s["baseline"]["scores"][k]
        row[f"{k}_best"] = s["best"]["scores"][k]
        row[f"{k}_improvement"] = s["improvement"]["scores"][k]
    test = s.get("test")
    if test:
        row["fitness_test_baseline"] = test["baseline"]["fitness"]
        row["fitness_test_best"] = test["best"]["fitness"]
        row["fitness_test_improvement"] = test["improvement"]["fitness"]
        for k in objectives:
            row[f"{k}_test_baseline"] = test["baseline"]["scores"][k]
            row[f"{k}_test_best"] = test["best"]["scores"][k]
            row[f"{k}_test_improvement"] = test["improvement"]["scores"][k]
    return row


def per_prompt_table(per_run: pd.DataFrame) -> pd.DataFrame:
    """Average the runs of each prompt (first-appearance order of prompts)."""
    num = per_run.select_dtypes(include="number").columns.difference(["run"])
    g = per_run.groupby("prompt", sort=False)
    pp = g[list(num)].mean()
    pp.insert(0, "category", g["category"].first())
    pp.insert(0, "n_runs", g.size())
    pp.insert(0, "run", g["run_dir"].first())  # directory of run 0
    return pp.reset_index()[["run", "prompt"] + [c for c in pp.columns if c != "run"]]


def batch_tables(run_dirs: List[Path]):
    summaries = [read_json(d / "summary.json") for d in run_dirs]
    objectives = summaries[0]["objectives"]
    per_run = pd.DataFrame([run_row(d, s, objectives) for d, s in zip(run_dirs, summaries)])
    pp = per_prompt_table(per_run)

    held = set(summaries[0].get("eval_only", []))
    parts = ["baseline", "best", "improvement"]
    if "fitness_test_best" in pp.columns:
        parts += ["test_baseline", "test_best", "test_improvement"]
    metrics = {}
    for k in ["fitness"] + objectives:
        r = {"role": "fitness" if k == "fitness" else ("held-out" if k in held else "optimised")}
        for part in parts:
            col = f"{k}_{part}"
            vals = pp[col] if col in pp.columns else pd.Series(dtype=float)
            for stat, v in _stats(vals).items():
                r[f"{part}_{stat}"] = v
        r["improved_%"] = 100.0 * float((pp[f"{k}_improvement"] > 0).mean())
        if "test_improvement" in parts:
            r["test_improved_%"] = 100.0 * float((pp[f"{k}_test_improvement"] > 0).mean())
        metrics[k] = r
    metrics = pd.DataFrame(metrics).T
    metrics.index.name = "metric"
    for c in metrics.columns:
        if c != "role":
            metrics[c] = metrics[c].astype(float)

    tt = {}
    for col, label in (("time_total_s", "total per prompt (s)"), ("time_per_eval_s", "per evaluation (s)"),
                       ("time_generate_s", "generation per prompt (s)"), ("time_score_s", "scoring per prompt (s)"),
                       ("time_optimizer_s", "optimiser per prompt (s)"), ("evaluations", "evaluations per prompt"),
                       ("nfe_equiv_total", "NFE-equivalents per prompt"),
                       ("nfe_equiv_per_eval", "NFE-equivalents per evaluation")):
        tt[label] = _stats(per_run[col])
    times = pd.DataFrame(tt).T
    times.index.name = "time"
    pp.attrs["per_run"] = per_run
    return pp, metrics, times, summaries, objectives


def report_batch(batch_dir) -> Optional[Dict]:
    batch_dir = Path(batch_dir)
    runs = collect_runs(batch_dir)
    if not runs:
        print(f"[eigo] no finished runs in {batch_dir}")
        return None
    pp, metrics, times, summaries, objectives = batch_tables(runs)
    per_run = pp.attrs["per_run"]
    pp.to_csv(batch_dir / "per_prompt.csv", index=False)
    per_run.to_csv(batch_dir / "per_run.csv", index=False)
    metrics.to_csv(batch_dir / "metrics.csv")
    times.to_csv(batch_dir / "time.csv")
    total_time = float(per_run["time_total_s"].sum())
    n_prompts, n_runs = len(pp), len(per_run)
    over = f"{n_prompts} prompts" + (f" ({n_runs} runs)" if n_runs != n_prompts else "")

    pdir = batch_dir / "plots"
    pdir.mkdir(exist_ok=True)
    curves = _aggregate_curves(runs, ["fitness"] + objectives)
    label = summaries[0]["optimizer"]
    plots.plot_mean_curves({label: curves["fitness"]}, pdir / "evolution.png",
                           f"Best-so-far fitness, mean ± std over {over}", "combined fitness",
                           baseline={label: float(metrics.loc["fitness", "baseline_mean"])})
    plots.plot_objective_panels({k: {label: curves[k]} for k in objectives}, pdir / "objectives.png",
                                f"Objective scores of the best individual, mean ± std over {over}")
    plots.plot_baseline_vs_best(metrics.loc[["fitness"] + objectives], pdir / "baseline_vs_best.png")
    m = times["mean"]
    plots.plot_time_breakdown({"image generation": per_run["time_generate_s"].sum(),
                               "scoring": per_run["time_score_s"].sum(),
                               "optimiser": per_run["time_optimizer_s"].sum(),
                               "other": max(0.0, total_time - per_run[["time_generate_s", "time_score_s",
                                                                       "time_optimizer_s"]].sum().sum())},
                              pdir / "time.png", title=f"Execution time — total {total_time / 60:.1f} min")

    show = metrics[["role"] + [c for c in metrics.columns
                               if c.startswith(("baseline_mean", "best_", "improvement_", "test_best_mean",
                                                "test_improvement_mean"))]
                   + [c for c in ("improved_%", "test_improved_%") if c in metrics.columns]]
    s0 = summaries[0]
    notes = []
    if n_runs != n_prompts:
        notes.append(f"Each prompt was optimised {n_runs // max(1, n_prompts)} times (independent optimiser "
                     "seeds); values are averaged over the runs of a prompt first.\n")
    if s0.get("test"):
        notes.append(f"`test_*`: baseline and best re-rendered on the held-out seeds {s0['test']['seeds']} "
                     f"(search seeds {s0.get('seeds')}).\n")
    if s0.get("eval_only"):
        notes.append(f"Held-out scorers (not optimised): {', '.join(s0['eval_only'])}.\n")
    stops = {str(k): int(v) for k, v in per_run["stop_reason"].fillna("unknown").value_counts().items()}
    early = {k: v for k, v in stops.items() if k in EARLY_STOPS}
    if early:
        notes.append("Runs that stopped before using their budget (the best found so far is kept): "
                     + ", ".join(f"{v} x `{k}`" for k, v in early.items()) + f" of {n_runs}.\n")
    where = (per_run["host"].fillna("unknown host") + " / " + per_run["gpu"].fillna("unknown GPU")).value_counts()
    machines = {str(k): int(v) for k, v in where.items()}
    gpus = sorted(set(per_run["gpu"].dropna()))
    if len(gpus) > 1:
        notes.append(f"**Runs were made on different GPU models ({', '.join(gpus)}): their wall-clock times do "
                     "not compare.** NFE-equivalents do.\n")
    notes.append("Machines: " + "; ".join(f"{k} ({v} runs)" for k, v in machines.items()) + ".\n")
    md = [f"# Batch report — {batch_dir.name}\n",
          f"{over} · backend `{summaries[0]['backend']}` ({summaries[0]['model_id']}) · optimiser "
          f"`{label}` {summaries[0]['optimizer_params']} · objectives {', '.join(objectives)} · "
          f"total search time {total_time / 60:.1f} min (mean {m['total per prompt (s)']:.1f}s per prompt, "
          f"{m['per evaluation (s)']:.2f}s per evaluation).\n",
          "## Objective metrics over prompts\n",
          "Raw scores (combined fitness is the normalised weighted sum). `best` is the score of the "
          "highest-fitness individual of each run.\n", *notes, _md_table(show),
          "\n## Execution time\n", _md_table(times, 2),
          "\n## Charts\n", "![evolution](plots/evolution.png)\n", "![objectives](plots/objectives.png)\n",
          "![baseline vs best](plots/baseline_vs_best.png)\n", "![time](plots/time.png)\n",
          "\nPer-prompt values: `per_prompt.csv` (per run: `per_run.csv`); full metric table: `metrics.csv`.\n"]
    (batch_dir / "report.md").write_text("\n".join(md))
    out = {"n_prompts": n_prompts, "n_runs": n_runs, "metrics": metrics.to_dict(orient="index"),
           "time": times.to_dict(orient="index"), "total_time_s": total_time, "stop_reasons": stops,
           "machines": machines}
    write_json(batch_dir / "aggregate.json", out)
    print(f"[eigo] batch report -> {batch_dir / 'report.md'}")
    return out


# ----------------------------------------------------------------- compare
def _matched_index(summary: Dict, match: str, budget: float) -> int:
    """Evaluation index of a run at the common budget (evaluations or NFE-equivalents)."""
    if match == "evaluations":
        return int(budget)
    from ..experiment.runner import nfe_per_evaluation

    per_eval = nfe_per_evaluation(summary)
    if not per_eval:
        raise ValueError(f"match='nfe' needs cost information in summary.json (re-run with eigo >= 2.1): "
                         f"{summary['prompt']!r}")
    return int(np.floor(budget / per_eval + 1e-9))


def compare_batches(batch_dirs: Sequence, out_dir, labels: Optional[Sequence[str]] = None,
                    match: str = "evaluations") -> pd.DataFrame:
    """Side-by-side comparison of several batch directories (e.g. one per optimiser).

    Only prompts present in every batch are compared, so statistics are paired by
    prompt (runs of the same prompt are averaged first). Search metrics are taken at a
    common budget: ``match="evaluations"`` uses the smallest evaluation count reached by
    every run, ``match="nfe"`` the smallest NFE-equivalent budget (so a gradient step,
    which costs a forward and a backward pass, counts accordingly). Held-out test-seed
    metrics (if present) are taken at the end of each run.
    """
    if match not in ("evaluations", "nfe"):
        raise ValueError("match must be evaluations | nfe")
    out_dir = Path(out_dir)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    batch_dirs = [Path(b) for b in batch_dirs]
    labels = list(labels) if labels else [b.name for b in batch_dirs]
    if len(labels) != len(batch_dirs):
        raise ValueError("need one label per batch directory")
    runs: Dict[str, Dict[str, List[Path]]] = {}
    summ: Dict[Path, Dict] = {}
    for lab, b in zip(labels, batch_dirs):
        runs[lab] = {}
        for r in collect_runs(b):
            summ[r] = read_json(r / "summary.json")
            runs[lab].setdefault(summ[r]["prompt"], []).append(r)
    common = sorted(set.intersection(*[set(r) for r in runs.values()]))
    if not common:
        raise ValueError("The batches share no finished prompts")
    objectives = summ[runs[labels[0]][common[0]][0]]["objectives"]
    all_runs = [d for lab in labels for p in common for d in runs[lab][p]]

    stats_seen = {json_key(summ[d].get("normalization")) for d in all_runs}
    if len(stats_seen) > 1:
        print("[eigo] warning: the batches use different fitness normalisations; compare raw objective "
              "scores rather than the combined fitness")

    # common budget
    if match == "evaluations":
        budget = min(int(summ[d]["evaluations"]) for d in all_runs)
    else:
        budget = min(summ[d]["evaluations"] * _cost(summ[d]) for d in all_runs)
    budget_label = f"{budget} evaluations" if match == "evaluations" else f"{budget:.0f} NFE-equivalents"

    cols = ["fitness"] + objectives
    matched: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in cols}
    test_vals: Dict[str, Dict[str, np.ndarray]] = {}
    rows, curves, panels = [], {}, {k: {} for k in objectives}
    for lab in labels:
        per_prompt = {k: [] for k in cols}
        test_pp: Dict[str, List[float]] = {}
        for prompt in common:
            vals = {k: [] for k in cols}
            tvals: Dict[str, List[float]] = {}
            for d in runs[lab][prompt]:
                e = _matched_index(summ[d], match, budget)
                for k in cols:
                    vals[k].append(float(best_so_far_curve(d, k, e)[e]))
                t = summ[d].get("test")
                if t:
                    tvals.setdefault("fitness", []).append(t["improvement"]["fitness"])
                    for k in objectives:
                        tvals.setdefault(k, []).append(t["improvement"]["scores"][k])
            for k in cols:
                per_prompt[k].append(float(np.mean(vals[k])))
            for k, v in tvals.items():
                test_pp.setdefault(k, []).append(float(np.mean(v)))
        dirs = [d for p in common for d in runs[lab][p]]
        _, metrics, times, summaries, _ = batch_tables(dirs)
        row = {"label": lab, "optimizer": summaries[0]["optimizer"], "prompts": len(common),
               "runs_per_prompt": len(dirs) / len(common), "matched_budget": budget_label}
        for k in cols:
            v = np.asarray(per_prompt[k])
            matched[k][lab] = v
            lo, hi = bootstrap_ci(v)
            row[f"{k}_matched_best_mean"] = float(v.mean())
            row[f"{k}_matched_best_std"] = sample_std(v)
            row[f"{k}_matched_best_ci95_low"], row[f"{k}_matched_best_ci95_high"] = lo, hi
        for k in cols:
            for stat in STATS:
                row[f"{k}_best_{stat}"] = metrics.loc[k, f"best_{stat}"]
            row[f"{k}_improvement_mean"] = metrics.loc[k, "improvement_mean"]
            row[f"{k}_improved_%"] = metrics.loc[k, "improved_%"]
        for k, v in test_pp.items():
            if len(v) == len(common):
                test_vals.setdefault(f"{k} (test improvement)", {})[lab] = np.asarray(v)
                lo, hi = bootstrap_ci(v)
                row[f"{k}_test_improvement_mean"] = float(np.mean(v))
                row[f"{k}_test_improvement_ci95_low"], row[f"{k}_test_improvement_ci95_high"] = lo, hi
        row["time_per_prompt_mean_s"] = times.loc["total per prompt (s)", "mean"]
        row["time_per_prompt_std_s"] = times.loc["total per prompt (s)", "std"]
        row["time_per_eval_mean_s"] = times.loc["per evaluation (s)", "mean"]
        row["nfe_equiv_per_eval"] = times.loc["NFE-equivalents per evaluation", "mean"]
        row["nfe_equiv_per_prompt_mean"] = times.loc["NFE-equivalents per prompt", "mean"]
        rows.append(row)
        c = _aggregate_curves(dirs, cols, relative=True)
        curves[lab] = c["fitness"]
        for k in objectives:
            panels[k][lab] = c[k]
    table = pd.DataFrame(rows).set_index("label")
    table.to_csv(out_dir / "comparison.csv")

    test_methods = {m: v for m, v in test_vals.items() if len(v) == len(labels)}
    pairwise, fried = compare_methods({**{f"{k} (best at {budget_label})": v for k, v in matched.items()},
                                       **test_methods})
    pairwise.to_csv(out_dir / "statistics.csv", index=False)
    if len(fried):
        fried.to_csv(out_dir / "friedman.csv", index=False)

    plots.plot_mean_curves(curves, out_dir / "plots" / "evolution.png",
                           f"Improvement of best-so-far fitness over baseline, mean ± std over {len(common)} prompts",
                           "Δ combined fitness vs baseline")
    plots.plot_objective_panels(panels, out_dir / "plots" / "objectives.png",
                                "Δ objective score of the best individual vs baseline (mean ± std over prompts)")
    mean_times = {lab: float(table.loc[lab, "time_per_prompt_mean_s"]) for lab in labels}
    plots.plot_time_breakdown(mean_times, out_dir / "plots" / "time.png", title="Mean search time per prompt")

    summary_cols = (["fitness_matched_best_mean", "fitness_matched_best_ci95_low", "fitness_matched_best_ci95_high"]
                    + [f"{k}_matched_best_mean" for k in objectives]
                    + [c for c in table.columns if c.endswith("_test_improvement_mean")]
                    + ["nfe_equiv_per_eval", "time_per_eval_mean_s", "time_per_prompt_mean_s"])
    stat_cols = ["metric", "method_a", "method_b", "mean_diff", "diff_ci95_low", "diff_ci95_high",
                 "p_value", "p_holm", "A12"]
    md = ["# Comparison\n",
          f"{len(common)} prompts shared by all of: {', '.join(labels)}. Search metrics are the best-so-far "
          f"values at a common budget of **{budget_label}** (smallest budget reached by every run), "
          "averaged over the runs of each prompt; CIs are 95% percentile bootstrap over prompts.\n",
          _md_table(table[summary_cols]),
          "\n## Statistics (paired by prompt)\n",
          "Two-sided Wilcoxon signed-rank tests; `p_holm`: Holm-corrected over the pairs of a metric; "
          "`A12`: Vargha-Delaney effect size of method_a over method_b (0.5 = none, 0.71+ = large).\n",
          _md_table(pairwise[stat_cols].set_index("metric")) if len(pairwise) else "(single method)\n"]
    if len(fried):
        md += ["\nFriedman tests (more than two methods):\n", _md_table(fried.set_index("metric"))]
    md += ["\n![evolution](plots/evolution.png)\n", "![objectives](plots/objectives.png)\n",
           "![time](plots/time.png)\n",
           "\nFull tables: `comparison.csv`, `statistics.csv`" + (", `friedman.csv`" if len(fried) else "") + ".\n"]
    (out_dir / "report.md").write_text("\n".join(md))
    print(f"[eigo] comparison at {budget_label} -> {out_dir / 'report.md'}")
    return table


def _cost(summary: Dict) -> float:
    from ..experiment.runner import nfe_per_evaluation

    per_eval = nfe_per_evaluation(summary)
    if not per_eval:
        raise ValueError("match='nfe' needs cost information in summary.json (re-run with eigo >= 2.1)")
    return float(per_eval)


def json_key(obj) -> str:
    import json
    return json.dumps(obj, sort_keys=True, default=str)
