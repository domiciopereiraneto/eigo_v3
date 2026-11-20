"""Statistics for comparing methods over prompts (paired by prompt).

* paired Wilcoxon signed-rank test per pair of methods (two-sided);
* Friedman test when more than two methods are compared, with Holm-corrected
  pairwise Wilcoxon p-values (Holm's step-down over the pairs of one metric);
* Vargha-Delaney A12 effect size: P(X > Y) + 0.5 P(X = Y) over all pairs of prompt
  values (0.5 = no effect; 0.56 / 0.64 / 0.71 = small / medium / large);
* percentile bootstrap 95% confidence intervals (mean of a method; mean paired
  difference), 10,000 resamples of prompts with a fixed seed for reproducibility.
Standard deviations use ddof=1 throughout.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

N_BOOT = 10_000
BOOT_SEED = 0


def sample_std(v: Sequence[float]) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def bootstrap_ci(values: Sequence[float], level: float = 0.95, n_boot: int = N_BOOT,
                 seed: int = BOOT_SEED) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Vargha-Delaney A12: probability that a value of x exceeds one of y (ties count 1/2)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def wilcoxon(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Paired two-sided Wilcoxon signed-rank test; p = 1 when all differences are 0."""
    from scipy import stats

    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return 0.0, 1.0
    res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def friedman(matrix: np.ndarray) -> Tuple[float, float]:
    """Friedman test on an (n_prompts, k_methods) matrix (k >= 3)."""
    from scipy import stats

    m = np.asarray(matrix, dtype=float)
    m = m[np.all(np.isfinite(m), axis=1)]
    if m.shape[1] < 3 or m.shape[0] < 2 or np.all(m == m[:, :1]):
        return float("nan"), float("nan")
    res = stats.friedmanchisquare(*[m[:, j] for j in range(m.shape[1])])
    return float(res.statistic), float(res.pvalue)


def compare_methods(values: Dict[str, Dict[str, np.ndarray]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """values[metric][method] = per-prompt values (same prompt order for all methods).

    Returns (pairwise table, Friedman table).
    """
    pair_rows, fr_rows = [], []
    for metric, by_method in values.items():
        methods = list(by_method)
        rows = []
        for a, b in itertools.combinations(methods, 2):
            x, y = by_method[a], by_method[b]
            stat, p = wilcoxon(x, y)
            lo, hi = bootstrap_ci(np.asarray(x) - np.asarray(y))
            rows.append({"metric": metric, "method_a": a, "method_b": b, "n_prompts": int(len(x)),
                         "mean_a": float(np.mean(x)), "mean_b": float(np.mean(y)),
                         "mean_diff": float(np.mean(np.asarray(x) - np.asarray(y))),
                         "diff_ci95_low": lo, "diff_ci95_high": hi,
                         "wilcoxon_W": stat, "p_value": p, "A12": a12(x, y)})
        for r, padj in zip(rows, holm([r["p_value"] for r in rows])):
            r["p_holm"] = padj
        pair_rows.extend(rows)
        if len(methods) >= 3:
            chi2, p = friedman(np.column_stack([by_method[m] for m in methods]))
            fr_rows.append({"metric": metric, "k_methods": len(methods),
                            "n_prompts": int(len(by_method[methods[0]])), "chi2": chi2, "p_value": p})
    return pd.DataFrame(pair_rows), pd.DataFrame(fr_rows)
