"""Reports for a single run, a batch of prompts, and comparisons of batches.

Batch metrics (per objective and for the combined fitness) are computed over
prompts: average, min, max, std of the baseline score, the best score and the
improvement, plus the share of prompts that improved. Execution time is
reported in total, per prompt (avg/min/max/std), per evaluation, and split into
image generation / scoring / optimiser / overhead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..utils import read_json, write_json
from . import plots

STATS = ("mean", "min", "max", "std")


# ------------------------------------------------------------------ helpers
def _stats(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {s: float("nan") for s in STATS}
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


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
        return bool(cfg["experiment"].get("baseline_counts_as_best", True))
    except Exception:
        return True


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
        out[col] = {"x": np.arange(n + 1), "mean": np.nanmean(mat, 0), "std": np.nanstd(mat, 0)}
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
    df.index.name = "metric"
    md = [f"# Run report\n", f"**Prompt:** {s['prompt']}\n",
          f"Backend `{s['backend']}` ({s['model_id']}), optimiser `{s['optimizer']}` {s['optimizer_params']}, "
          f"dim {s['dim']}. Stopped by `{s['stop_reason']}` after {s['evaluations']} evaluations / "
          f"{s['generations']} generations; best found at evaluation {s['best'].get('evaluation')}.\n",
          "## Scores\n", _md_table(df), "\n## Execution time\n",
          _md_table(pd.DataFrame({"seconds": {k: v for k, v in t.items()}}).rename_axis("time")),
          "\n## Images\n", "Baseline (left) vs best (right):\n\n![comparison](comparison.png)\n",
          "## Charts\n", "![evolution](plots/evolution.png)\n", "![objectives](plots/objectives.png)\n",
          "![time](plots/time.png)\n"]
    (run_dir / "report.md").write_text("\n".join(md))


# ------------------------------------------------------------------- batch
def collect_runs(batch_dir: Path) -> List[Path]:
    return sorted(p.parent for p in (Path(batch_dir) / "prompts").glob("*/summary.json"))


def batch_tables(run_dirs: List[Path]):
    summaries = [read_json(d / "summary.json") for d in run_dirs]
    objectives = summaries[0]["objectives"]
    per_prompt = []
    for d, s in zip(run_dirs, summaries):
        row = {"run": d.name, "prompt": s["prompt"], "category": (s.get("meta") or {}).get("category"),
               "evaluations": s["evaluations"], "generations": s["generations"],
               "fitness_baseline": s["baseline"]["fitness"], "fitness_best": s["best"]["fitness"],
               "fitness_improvement": s["improvement"]["fitness"], "time_total_s": s["time"]["total_s"],
               "time_generate_s": s["time"]["generate_s"], "time_score_s": s["time"]["score_s"],
               "time_optimizer_s": s["time"]["optimizer_s"], "time_per_eval_s": s["time"]["per_evaluation_s"]}
        for k in objectives:
            row[f"{k}_baseline"] = s["baseline"]["scores"][k]
            row[f"{k}_best"] = s["best"]["scores"][k]
            row[f"{k}_improvement"] = s["improvement"]["scores"][k]
        per_prompt.append(row)
    pp = pd.DataFrame(per_prompt)

    metrics = {}
    for k in ["fitness"] + objectives:
        r = {}
        for part in ("baseline", "best", "improvement"):
            for stat, v in _stats(pp[f"{k}_{part}"]).items():
                r[f"{part}_{stat}"] = v
        r["improved_%"] = 100.0 * float((pp[f"{k}_improvement"] > 0).mean())
        metrics[k] = r
    metrics = pd.DataFrame(metrics).T
    metrics.index.name = "metric"

    tt = {}
    for col, label in (("time_total_s", "total per prompt (s)"), ("time_per_eval_s", "per evaluation (s)"),
                       ("time_generate_s", "generation per prompt (s)"), ("time_score_s", "scoring per prompt (s)"),
                       ("time_optimizer_s", "optimiser per prompt (s)"), ("evaluations", "evaluations per prompt")):
        tt[label] = _stats(pp[col])
    times = pd.DataFrame(tt).T
    times.index.name = "time"
    return pp, metrics, times, summaries, objectives


def report_batch(batch_dir) -> Optional[Dict]:
    batch_dir = Path(batch_dir)
    runs = collect_runs(batch_dir)
    if not runs:
        print(f"[eigo] no finished runs in {batch_dir}")
        return None
    pp, metrics, times, summaries, objectives = batch_tables(runs)
    pp.to_csv(batch_dir / "per_prompt.csv", index=False)
    metrics.to_csv(batch_dir / "metrics.csv")
    times.to_csv(batch_dir / "time.csv")
    total_time = float(pp["time_total_s"].sum())

    pdir = batch_dir / "plots"
    pdir.mkdir(exist_ok=True)
    curves = _aggregate_curves(runs, ["fitness"] + objectives)
    label = summaries[0]["optimizer"]
    plots.plot_mean_curves({label: curves["fitness"]}, pdir / "evolution.png",
                           f"Best-so-far fitness, mean ± std over {len(runs)} prompts", "combined fitness",
                           baseline={label: float(metrics.loc["fitness", "baseline_mean"])})
    plots.plot_objective_panels({k: {label: curves[k]} for k in objectives}, pdir / "objectives.png",
                                f"Objective scores of the best individual, mean ± std over {len(runs)} prompts")
    plots.plot_baseline_vs_best(metrics.loc[["fitness"] + objectives], pdir / "baseline_vs_best.png")
    m = times["mean"]
    plots.plot_time_breakdown({"image generation": pp["time_generate_s"].sum(), "scoring": pp["time_score_s"].sum(),
                               "optimiser": pp["time_optimizer_s"].sum(),
                               "other": max(0.0, total_time - pp[["time_generate_s", "time_score_s",
                                                                  "time_optimizer_s"]].sum().sum())},
                              pdir / "time.png", title=f"Execution time — total {total_time / 60:.1f} min")

    show = metrics[[c for c in metrics.columns if c.startswith(("baseline_mean", "best_", "improvement_"))]
                   + ["improved_%"]]
    md = [f"# Batch report — {batch_dir.name}\n",
          f"{len(runs)} prompts · backend `{summaries[0]['backend']}` ({summaries[0]['model_id']}) · optimiser "
          f"`{label}` {summaries[0]['optimizer_params']} · objectives {', '.join(objectives)} · "
          f"total search time {total_time / 60:.1f} min (mean {m['total per prompt (s)']:.1f}s per prompt, "
          f"{m['per evaluation (s)']:.2f}s per evaluation).\n",
          "## Objective metrics over prompts\n",
          "Raw scores (combined fitness is the normalised weighted sum). `best` is the score of the "
          "highest-fitness individual of each run.\n", _md_table(show),
          "\n## Execution time\n", _md_table(times, 2),
          "\n## Charts\n", "![evolution](plots/evolution.png)\n", "![objectives](plots/objectives.png)\n",
          "![baseline vs best](plots/baseline_vs_best.png)\n", "![time](plots/time.png)\n",
          "\nPer-prompt values: `per_prompt.csv`; full metric table: `metrics.csv`.\n"]
    (batch_dir / "report.md").write_text("\n".join(md))
    out = {"n_prompts": len(runs), "metrics": metrics.to_dict(orient="index"),
           "time": times.to_dict(orient="index"), "total_time_s": total_time}
    write_json(batch_dir / "aggregate.json", out)
    print(f"[eigo] batch report -> {batch_dir / 'report.md'}")
    return out


# ----------------------------------------------------------------- compare
def compare_batches(batch_dirs: Sequence, out_dir, labels: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Side-by-side comparison of several batch directories (e.g. one per optimiser).

    Only prompts present in every batch are compared, so means are paired.
    """
    out_dir = Path(out_dir)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    batch_dirs = [Path(b) for b in batch_dirs]
    labels = list(labels) if labels else [b.name for b in batch_dirs]
    if len(labels) != len(batch_dirs):
        raise ValueError("need one label per batch directory")
    runs = {lab: {read_json(r / "summary.json")["prompt"]: r for r in collect_runs(b)}
            for lab, b in zip(labels, batch_dirs)}
    common = sorted(set.intersection(*[set(r) for r in runs.values()]))
    if not common:
        raise ValueError("The batches share no finished prompts")
    objectives = read_json(next(iter(runs[labels[0]].values())) / "summary.json")["objectives"]

    rows, curves, panels = [], {}, {k: {} for k in objectives}
    for lab in labels:
        dirs = [runs[lab][p] for p in common]
        _, metrics, times, summaries, _ = batch_tables(dirs)
        row = {"label": lab, "optimizer": summaries[0]["optimizer"], "prompts": len(dirs)}
        for k in ["fitness"] + objectives:
            for stat in STATS:
                row[f"{k}_best_{stat}"] = metrics.loc[k, f"best_{stat}"]
            row[f"{k}_improvement_mean"] = metrics.loc[k, "improvement_mean"]
            row[f"{k}_improved_%"] = metrics.loc[k, "improved_%"]
        row["time_per_prompt_mean_s"] = times.loc["total per prompt (s)", "mean"]
        row["time_per_prompt_std_s"] = times.loc["total per prompt (s)", "std"]
        row["time_per_eval_mean_s"] = times.loc["per evaluation (s)", "mean"]
        rows.append(row)
        c = _aggregate_curves(dirs, ["fitness"] + objectives, relative=True)
        curves[lab] = c["fitness"]
        for k in objectives:
            panels[k][lab] = c[k]
    table = pd.DataFrame(rows).set_index("label")
    table.to_csv(out_dir / "comparison.csv")
    plots.plot_mean_curves(curves, out_dir / "plots" / "evolution.png",
                           f"Improvement of best-so-far fitness over baseline, mean ± std over {len(common)} prompts",
                           "Δ combined fitness vs baseline")
    plots.plot_objective_panels(panels, out_dir / "plots" / "objectives.png",
                                "Δ objective score of the best individual vs baseline (mean ± std over prompts)")
    mean_times = {lab: float(table.loc[lab, "time_per_prompt_mean_s"]) for lab in labels}
    plots.plot_time_breakdown(mean_times, out_dir / "plots" / "time.png", title="Mean search time per prompt")

    summary_cols = (["fitness_best_mean", "fitness_best_std", "fitness_improvement_mean", "fitness_improved_%"]
                    + [f"{k}_best_mean" for k in objectives] + ["time_per_prompt_mean_s", "time_per_eval_mean_s"])
    md = ["# Comparison\n", f"{len(common)} prompts shared by all of: {', '.join(labels)}.\n",
          _md_table(table[summary_cols]), "\n![evolution](plots/evolution.png)\n",
          "![objectives](plots/objectives.png)\n", "![time](plots/time.png)\n",
          "\nFull table (min/max/std per objective): `comparison.csv`.\n"]
    (out_dir / "report.md").write_text("\n".join(md))
    print(f"[eigo] comparison -> {out_dir / 'report.md'}")
    return table
