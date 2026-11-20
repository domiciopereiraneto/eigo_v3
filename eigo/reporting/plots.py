"""Static matplotlib charts (PNG) for runs, batches, comparisons and tuning.

Conventions: one y-axis per panel (objectives with different scales go to
separate small-multiple panels), categorical colours in a fixed order keyed by
series identity, thin 2px lines, recessive grid, legend for >= 2 series plus
direct end-labels when <= 4 series.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#1f1f1e"
INK_2 = "#5f5e57"
GRID = "#e4e3de"
BASELINE = "#8a897f"


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8, "legend.labelcolor": INK, "font.size": 9, "lines.linewidth": 2,
    })


def color(i: int) -> str:
    return SERIES[i % len(SERIES)] if i < len(SERIES) else "#9a9990"  # >8 series: neutral "other"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _end_label(ax, x, y, text, c):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK,
                bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))
    ax.plot([x], [y], "o", ms=4, color=c, mec=SURFACE, mew=1.5, zorder=5)


def _panel_grid(n: int, max_cols: int = 3):
    cols = min(max_cols, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.1 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat[:n])


# ----------------------------------------------------------------- single run
def plot_run_evolution(history: pd.DataFrame, path: Path, title: str = "Fitness evolution") -> None:
    """Best-so-far and per-generation mean ± std / min-max of the combined fitness."""
    _style()
    h = history[history["generation"] > 0]
    base = float(history.loc[history["generation"] == 0, "fitness_best"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    if len(h):
        x = h["evaluations"].to_numpy()
        ax.fill_between(x, h["fitness_min"], h["fitness_max"], color=SERIES[1], alpha=0.10, lw=0,
                        label="generation min–max")
        ax.fill_between(x, h["fitness_mean"] - h["fitness_std"], h["fitness_mean"] + h["fitness_std"],
                        color=SERIES[1], alpha=0.22, lw=0, label="generation mean ± std")
        ax.plot(x, h["fitness_mean"], color=SERIES[1], lw=1.5, label="generation mean")
        xs = np.concatenate([[0], x])
        ys = np.concatenate([[history["best_so_far"].iloc[0]], h["best_so_far"]])
        ax.step(xs, ys, where="post", color=SERIES[0], label="best so far")
        _end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.3f}", SERIES[0])
    ax.axhline(base, color=BASELINE, lw=1.2, ls=(0, (4, 3)), label=f"baseline ({base:.3f})")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("combined fitness (normalised)")
    ax.set_title(title)
    ax.legend(loc="lower right", ncols=2)
    _save(fig, path)


def plot_run_objectives(history: pd.DataFrame, objectives: Sequence[str], path: Path) -> None:
    """Small multiples: raw score of each objective (best-so-far individual and generation mean)."""
    _style()
    fig, axes = _panel_grid(len(objectives))
    h = history[history["generation"] > 0]
    for ax, k in zip(axes, objectives):
        base = float(history.loc[history["generation"] == 0, f"{k}_gen_best"].iloc[0])
        if len(h):
            x = h["evaluations"].to_numpy()
            ax.plot(x, h[f"{k}_gen_mean"], color=SERIES[1], lw=1.5, label="generation mean")
            xs = np.concatenate([[0], x])
            ys = np.concatenate([[history[f"{k}_best_so_far"].iloc[0]], h[f"{k}_best_so_far"]])
            ax.step(xs, ys, where="post", color=SERIES[0], label="best-fitness individual")
        ax.axhline(base, color=BASELINE, lw=1.2, ls=(0, (4, 3)), label="baseline")
        ax.set_title(k)
        ax.set_xlabel("evaluations")
    axes[0].legend(loc="best")
    fig.suptitle("Objective scores (raw) during search", x=0.01, ha="left", fontsize=11, color=INK)
    _save(fig, path)


def plot_time_breakdown(parts: Dict[str, float], path: Path, title: str = "Execution time") -> None:
    _style()
    labels = list(parts)
    vals = np.array([parts[k] for k in labels])
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.45 * len(labels)))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=SERIES[0], height=0.6)
    total = vals.sum()
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.1f}s ({100 * v / total:.0f}%)" if total > 0 else f"{v:.1f}s", (v, yi),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("seconds")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, vals.max() * 1.3 if vals.max() > 0 else 1)
    ax.set_title(title)
    _save(fig, path)


# -------------------------------------------------------- batch / comparison
def plot_mean_curves(curves: Dict[str, Dict[str, np.ndarray]], path: Path, title: str, ylabel: str,
                     baseline: Optional[Dict[str, float]] = None) -> None:
    """curves: label -> {"x", "mean", "std"}; one line (+ std band) per label."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    many = len(curves) > 1
    for i, (label, c) in enumerate(curves.items()):
        col = color(i)
        ax.fill_between(c["x"], c["mean"] - c["std"], c["mean"] + c["std"], color=col, alpha=0.12, lw=0)
        ax.plot(c["x"], c["mean"], color=col, label=label)
        if baseline and label in baseline and not many:
            ax.axhline(baseline[label], color=BASELINE, lw=1.2, ls=(0, (4, 3)), label="baseline mean")
    ax.set_xlabel("evaluations")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if many or baseline:
        ax.legend(loc="lower right")
    if many and len(curves) <= 4:
        ax.margins(x=0.18)
        _end_labels(ax, [(c["x"][-1], c["mean"][-1], label, color(i)) for i, (label, c) in enumerate(curves.items())])
    _save(fig, path)


def _end_labels(ax, items):
    """Direct labels at line ends, nudged vertically so they never overlap."""
    lo, hi = ax.get_ylim()
    x0, x1 = ax.get_xlim()
    gap = 0.06 * (hi - lo)
    last = None
    for x, y, text, c in sorted(items, key=lambda t: t[1]):
        ty = y if last is None else max(y, last + gap)
        last = ty
        ax.plot([x], [y], "o", ms=4, color=c, mec=SURFACE, mew=1.5, zorder=5)
        ax.text(x + 0.01 * (x1 - x0), ty, text, va="center", fontsize=8, color=INK,
                bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))


def plot_objective_panels(panels: Dict[str, Dict[str, Dict[str, np.ndarray]]], path: Path, title: str) -> None:
    """panels: objective -> label -> {"x", "mean", "std"}; small multiples, one per objective."""
    _style()
    names = list(panels)
    fig, axes = _panel_grid(len(names))
    labels: List[str] = []
    for ax, k in zip(axes, names):
        for i, (label, c) in enumerate(panels[k].items()):
            if label not in labels:
                labels.append(label)
            col = color(labels.index(label))
            ax.fill_between(c["x"], c["mean"] - c["std"], c["mean"] + c["std"], color=col, alpha=0.15, lw=0)
            ax.plot(c["x"], c["mean"], color=col, label=label)
        ax.set_title(k)
        ax.set_xlabel("evaluations")
    if len(labels) > 1:
        axes[0].legend(loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    _save(fig, path)


def plot_baseline_vs_best(table: pd.DataFrame, path: Path) -> None:
    """Dumbbell per objective: baseline mean -> best mean across prompts (one panel per objective)."""
    _style()
    names = list(table.index)
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names) + 0.5, 2.6), squeeze=False)
    for ax, k in zip(axes[0], names):
        b, a = table.loc[k, "baseline_mean"], table.loc[k, "best_mean"]
        ax.plot([0, 1], [b, a], color=GRID, lw=2, zorder=1)
        ax.plot([0], [b], "o", ms=8, color=BASELINE, mec=SURFACE, mew=2, zorder=2)
        ax.plot([1], [a], "o", ms=8, color=SERIES[0], mec=SURFACE, mew=2, zorder=2)
        for xx, v in ((0, b), (1, a)):
            ax.annotate(f"{v:.3f}", (xx, v), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8, color=INK)
        ax.set_xticks([0, 1], ["baseline", "best"])
        ax.set_xlim(-0.5, 1.5)
        ax.margins(y=0.35)
        ax.grid(axis="x", visible=False)
        ax.set_title(k, fontsize=9)
    fig.suptitle("Mean score across prompts: baseline vs optimised", x=0.01, ha="left", fontsize=11, color=INK)
    _save(fig, path)


# ------------------------------------------------------------------- tuning
def plot_tuning(df: pd.DataFrame, path: Path, importances: Dict[str, float], imp_path: Path) -> None:
    _style()
    d = df[df["state"] == "COMPLETE"].sort_values("number")
    if len(d):
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(d["number"], d["value"], "o", ms=6, color=SERIES[1], mec=SURFACE, mew=1.5, label="trial value")
        ax.step(d["number"], d["value"].cummax(), where="post", color=SERIES[0], label="best so far")
        ax.set_xlabel("trial")
        ax.set_ylabel("objective (mean over tuning prompts)")
        ax.set_title("Optuna optimisation history")
        ax.legend(loc="lower right")
        _save(fig, path)
    if importances:
        _style()
        keys = list(importances)
        vals = [importances[k] for k in keys]
        fig, ax = plt.subplots(figsize=(7, 0.6 + 0.45 * len(keys)))
        y = np.arange(len(keys))[::-1]
        ax.barh(y, vals, color=SERIES[0], height=0.6)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
        ax.set_yticks(y, keys)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
        ax.set_title("Parameter importance (fANOVA)")
        _save(fig, imp_path)
