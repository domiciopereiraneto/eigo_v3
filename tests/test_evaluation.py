"""Evaluation protocol: held-out scorers/seeds, compute-matched baselines, budgets,
repeated runs + statistics, zscore calibration, tuning/evaluation separation."""

import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from eigo.config import config_from_dict
from eigo.experiment import Context, run_batch, run_prompt
from eigo.experiment.calibration import calibration_seeds, needs_calibration
from eigo.experiment.evaluator import Evaluator
from eigo.experiment.runner import budget_warning, planned_evaluations
from eigo.experiment.tuning import run_tuning
from eigo.optimizers import build_optimizer
from eigo.reporting import compare_batches
from eigo.reporting.stats import a12, bootstrap_ci, compare_methods, friedman, holm, wilcoxon
from eigo.search import PromptEmbeddingSpace

from conftest import toy_config_dict


def make_cfg(tmp_path, items=None, **over):
    d = toy_config_dict(tmp_path, params={"popsize": 6}, max_evaluations=36)
    if items is not None:
        d["objectives"]["items"] = items
    for path, value in over.items():
        node = d
        keys = path.split("__")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return config_from_dict(d)


# --------------------------------------------------------------------- 5. held-out scorers
def test_eval_only_scorer_is_logged_but_not_optimised(tmp_path):
    items = [{"type": "toy_target", "weight": 1.0},
             {"type": "toy_bright", "weight": 1.0, "eval_only": True}]
    s = run_prompt(make_cfg(tmp_path, items), "a cat", tmp_path / "r")
    assert s["eval_only"] == ["toy_bright"]
    ev = pd.read_csv(tmp_path / "r" / "evaluations.csv")
    assert "toy_bright" in ev.columns
    stats = s["normalization"]["stats"]
    assert set(stats) == {"toy_target"}  # held-out scorer is not calibrated / not in the fitness
    z = (ev["toy_target"] - stats["toy_target"]["mean"]) / stats["toy_target"]["std"]
    np.testing.assert_allclose(ev["fitness"], z, rtol=1e-4, atol=1e-4)  # float32 scoring
    assert "toy_bright (held-out)" in (tmp_path / "r" / "report.md").read_text()


def test_weight_zero_is_held_out_and_all_held_out_is_an_error(tmp_path):
    items = [{"type": "toy_target", "weight": 1.0}, {"type": "toy_bright", "weight": 0.0}]
    s = run_prompt(make_cfg(tmp_path, items), "a cat", tmp_path / "r")
    assert s["eval_only"] == ["toy_bright"]
    with pytest.raises(ValueError, match="No optimised objective"):
        Context(make_cfg(tmp_path, [{"type": "toy_target", "eval_only": True}]))


def test_drift_scorer_compares_with_the_baseline_image_of_the_same_seed(tmp_path):
    items = [{"type": "toy_target", "weight": 1.0}, {"type": "toy_drift", "eval_only": True}]
    cfg = make_cfg(tmp_path, items)
    s = run_prompt(cfg, "a cat", tmp_path / "r")
    ev = pd.read_csv(tmp_path / "r" / "evaluations.csv")
    assert ev.loc[ev["evaluation"] == 0, "toy_drift"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert (ev.loc[ev["evaluation"] > 0, "toy_drift"] < 0).all()
    # resume after the baseline: the reference is rebuilt from a fresh baseline render
    part = make_cfg(tmp_path, items, budget__max_evaluations=12)
    run_prompt(part, "a cat", tmp_path / "resumed")
    resumed = run_prompt(cfg, "a cat", tmp_path / "resumed")
    ev2 = pd.read_csv(tmp_path / "resumed" / "evaluations.csv")
    np.testing.assert_allclose(ev["toy_drift"], ev2["toy_drift"], rtol=1e-6, atol=1e-9)
    assert resumed["best"]["fitness"] == pytest.approx(s["best"]["fitness"])


def test_dino_similarity_scorer(monkeypatch):
    """DINOv2 drift scorer with a stand-in model (no download)."""
    import torch
    import transformers

    from eigo.config import ObjectiveSpec
    from eigo.registry import OBJECTIVES

    class FakeDino(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv2d(3, 8, 16, 16)

        def forward(self, pixel_values):
            h = self.proj(pixel_values).flatten(2).transpose(1, 2)
            return type("Out", (), {"last_hidden_state": torch.cat([h.mean(1, keepdim=True), h], 1)})

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda *a, **k: FakeDino())
    obj = OBJECTIVES.get("drift")(ObjectiveSpec(type="dino_similarity"), "cpu", "float32")
    g = torch.Generator().manual_seed(0)
    base = torch.rand(2, 3, 32, 32, generator=g)
    obj.set_reference("p", [5, 6], base)
    same = obj.score(base, "p", seeds=[5, 6])
    torch.testing.assert_close(same, torch.ones(2), rtol=1e-4, atol=1e-4)
    other = obj.score(torch.rand(2, 3, 32, 32, generator=g), "p", seeds=[5, 6])
    assert (other < 0.9999).all()
    with pytest.raises(RuntimeError):
        obj.score(base, "p", seeds=[7, 8])  # no reference for these seeds


# ------------------------------------------------------------------- 6. held-out seeds
def test_test_seeds_rescore_best_and_baseline(tmp_path):
    cfg = make_cfg(tmp_path, evaluation__test_seeds=[7, 8])
    s = run_prompt(cfg, "a cat", tmp_path / "r")
    t = s["test"]
    assert t["seeds"] == [7, 8]
    # independent re-render of the baseline and best on the test seeds
    ctx = Context(cfg)
    ctx.suite.configure(config_from_dict(_cfg_dict(tmp_path / "r")).objectives)  # calibrated stats of the run
    enc = ctx.backend.encode_prompt("a cat")
    space = PromptEmbeddingSpace(enc, cfg.search_space)
    ev = Evaluator(ctx.backend, ctx.suite, space, enc, [7, 8])
    best = np.load(tmp_path / "r" / "best_genotype.npy")
    b = ev.evaluate(np.stack([space.zeros(), best]))
    assert t["baseline"]["fitness"] == pytest.approx(b.fitness[0], rel=1e-6)
    assert t["best"]["fitness"] == pytest.approx(b.fitness[1], rel=1e-6)
    assert t["improvement"]["fitness"] == pytest.approx(b.fitness[1] - b.fitness[0], rel=1e-5, abs=1e-7)
    assert (tmp_path / "r" / "test_best.png").exists()
    with pytest.raises(ValueError, match="disjoint"):
        run_prompt(make_cfg(tmp_path, evaluation__test_seeds=[1, 9]), "a cat", tmp_path / "bad")


def _cfg_dict(run_dir):
    import yaml
    return yaml.safe_load((run_dir / "config.yaml").read_text())


# --------------------------------------------------------------- 7. noise best-of-N
def test_noise_best_of_n_end_to_end(tmp_path):
    cfg = make_cfg(tmp_path, optimizer__name="noise_best_of_n", evaluation__test_seeds=[7])
    s = run_prompt(cfg, "a cat", tmp_path / "r")
    assert s["evaluations"] == 36  # same budget as the embedding optimisers
    ev = pd.read_csv(tmp_path / "r" / "evaluations.csv")
    seeds = ev.loc[ev["evaluation"] > 0, "noise_seeds"].str.split().map(tuple)
    assert seeds.map(len).eq(2).all() and seeds.is_unique
    np.testing.assert_array_equal(np.load(tmp_path / "r" / "best_genotype.npy"), 0.0)
    if s["best"]["evaluation"] > 0:
        assert len(s["best"]["seeds"]) == 2
    # the returned "embedding" is the unchanged prompt: no gain on held-out noise
    assert s["test"]["improvement"]["fitness"] == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ 8. fair budgets, cost
def test_budget_warning_and_planned_evaluations(tmp_path):
    cfg = make_cfg(tmp_path, budget__max_evaluations=40)
    opt = build_optimizer(cfg.optimizer, 10)
    with pytest.warns(UserWarning, match="only 36 evaluations"):
        budget_warning(cfg, opt)
    cfg.budget.max_evaluations = 36
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert budget_warning(cfg, opt) is None
    ga = build_optimizer(make_cfg(tmp_path, optimizer__name="ga", optimizer__params={"popsize": 8, "elite": 2})
                         .optimizer, 10)
    assert planned_evaluations(ga, 40) == 38  # 8 + 5 x 6
    zo = build_optimizer(make_cfg(tmp_path, optimizer__name="zero_order", optimizer__params={"popsize": 5})
                         .optimizer, 10)
    assert planned_evaluations(zo, 40) == 36  # 6 + 6 x 5


def test_cost_accounts_for_gradient_steps(tmp_path):
    es = run_prompt(make_cfg(tmp_path), "a cat", tmp_path / "es")
    gd = run_prompt(make_cfg(tmp_path, optimizer__name="adamw", optimizer__params={"lr": 0.1},
                             budget__max_evaluations=6), "a cat", tmp_path / "gd")
    steps = 25  # toy backend default, no CFG
    assert es["cost"]["nfe_per_image"] == steps and es["cost"]["gradient_factor"] == 1
    assert es["cost"]["nfe_equiv_per_evaluation"] == steps * 2  # two seeds
    assert gd["cost"]["gradient_factor"] == 3  # forward + activation-only backward + checkpoint recompute
    assert gd["cost"]["nfe_equiv_total"] == pytest.approx(6 * steps * 2 * 3)


def test_nfe_per_evaluation_corrects_the_old_cost_model():
    from eigo.experiment.runner import gradient_factor, nfe_per_evaluation

    assert gradient_factor(True) == 3 and gradient_factor(False) == 2
    old = {"cost": {"nfe_equiv_per_evaluation": 400.0, "gradient_factor": 4.0}}  # SD1.5 50 steps x CFG
    assert nfe_per_evaluation(old) == pytest.approx(300.0)
    old_no_ckpt = {"cost": {"nfe_equiv_per_evaluation": 300.0, "gradient_factor": 3.0}}
    assert nfe_per_evaluation(old_no_ckpt) == pytest.approx(200.0)
    new = {"cost": {"nfe_equiv_per_evaluation": 300.0, "gradient_factor": 3.0, "cost_model": "frozen_weights"}}
    assert nfe_per_evaluation(new) == pytest.approx(300.0)
    es = {"cost": {"nfe_equiv_per_evaluation": 100.0, "gradient_factor": 1.0}}
    assert nfe_per_evaluation(es) == pytest.approx(100.0)


def test_compare_uses_a_common_evaluation_count(tmp_path):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\na red bird\n")
    dirs = []
    for name, budget in (("short", 18), ("long", 36)):
        cfg = make_cfg(tmp_path, budget__max_evaluations=budget)
        cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
        run_batch(cfg, tmp_path / name)
        dirs.append(tmp_path / name)
    table = compare_batches(dirs, tmp_path / "cmp", ["short", "long"])
    assert set(table["matched_budget"]) == {"18 evaluations"}
    # matched value = best-so-far fitness at evaluation 18, averaged over prompts
    from eigo.reporting.report import best_so_far_curve, collect_runs
    vals = [best_so_far_curve(d, "fitness", 18)[18] for d in collect_runs(tmp_path / "long")]
    assert table.loc["long", "fitness_matched_best_mean"] == pytest.approx(np.mean(vals))
    assert (tmp_path / "cmp" / "statistics.csv").exists()
    t_nfe = compare_batches(dirs, tmp_path / "cmp_nfe", ["short", "long"], match="nfe")
    assert set(t_nfe["matched_budget"]) == {f"{18 * 50} NFE-equivalents"}


# ------------------------------------------------------ 9. repeated runs and statistics
def test_n_runs_per_prompt(tmp_path):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\n")
    cfg = make_cfg(tmp_path, experiment__n_runs=2)
    cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
    run_batch(cfg, tmp_path / "b")
    dirs = sorted(p.name for p in (tmp_path / "b" / "prompts").iterdir())
    assert dirs == ["0000_a_cat", "0000_a_cat__run01", "0001_a_dog", "0001_a_dog__run01"]
    seeds = {d: _cfg_dict(tmp_path / "b" / "prompts" / d)["optimizer"]["seed"] for d in dirs}
    assert seeds["0000_a_cat"] == 1 and seeds["0000_a_cat__run01"] == 2
    pp = pd.read_csv(tmp_path / "b" / "per_prompt.csv")
    per_run = pd.read_csv(tmp_path / "b" / "per_run.csv")
    assert len(pp) == 2 and (pp["n_runs"] == 2).all() and len(per_run) == 4
    cat = per_run[per_run["prompt"] == "a cat"]["fitness_best"].mean()
    assert pp.loc[pp["prompt"] == "a cat", "fitness_best"].iloc[0] == pytest.approx(cat)
    m = pd.read_csv(tmp_path / "b" / "metrics.csv", index_col=0)
    assert m.loc["fitness", "best_std"] == pytest.approx(pp["fitness_best"].std(ddof=1))
    h = pd.read_csv(tmp_path / "b" / "prompts" / "0000_a_cat" / "history.csv")
    ev = pd.read_csv(tmp_path / "b" / "prompts" / "0000_a_cat" / "evaluations.csv")
    g1 = ev.loc[ev["generation"] == 1, "fitness"]
    assert h.loc[1, "fitness_std"] == pytest.approx(g1.std(ddof=1))
    run_batch(cfg, tmp_path / "b")  # all runs complete: skipped, not redone
    assert len(pd.read_csv(tmp_path / "b" / "per_run.csv")) == 4


def test_statistics_functions():
    assert a12([3, 4, 5], [1, 2, 3]) == pytest.approx((8 + 0.5) / 9)
    assert a12([1, 1], [1, 1]) == 0.5
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert wilcoxon([1, 2, 3], [1, 2, 3]) == (0.0, 1.0)
    x = np.arange(20.0)
    stat, p = wilcoxon(x + 1.0 + 0.1 * np.sin(x), x)
    assert p < 0.001
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi and bootstrap_ci(x) == (lo, hi)  # reproducible
    chi2, p = friedman(np.column_stack([x, x + 1, x + 2]))
    assert p < 0.001
    pairs, fr = compare_methods({"fitness": {"a": x, "b": x + 1, "c": x + 2}})
    assert len(pairs) == 3 and len(fr) == 1
    assert (pairs["p_holm"] >= pairs["p_value"]).all()
    assert pairs.loc[0, "A12"] < 0.5  # a is worse than b


def test_compare_three_methods_writes_friedman(tmp_path):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\na red bird\nthe sun\n")
    dirs = []
    for opt in ("snes", "random", "noise_best_of_n"):
        cfg = make_cfg(tmp_path, optimizer__name=opt)
        cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
        run_batch(cfg, tmp_path / opt, report=False)
        dirs.append(tmp_path / opt)
    compare_batches(dirs, tmp_path / "cmp")
    st = pd.read_csv(tmp_path / "cmp" / "statistics.csv")
    assert {"wilcoxon_W", "p_value", "p_holm", "A12", "diff_ci95_low", "diff_ci95_high"} <= set(st.columns)
    assert (tmp_path / "cmp" / "friedman.csv").exists()
    assert "Friedman" in (tmp_path / "cmp" / "report.md").read_text()


# ------------------------------------------------------------- 10. zscore calibration
def test_zscore_is_default_and_calibrated_on_baselines(tmp_path):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\na red bird\n")
    cfg = make_cfg(tmp_path)
    assert cfg.objectives.normalization == "zscore"
    assert needs_calibration(cfg) == ["toy_target", "toy_bright"]
    cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
    run_batch(cfg, tmp_path / "b", report=False)
    cal = json.loads((tmp_path / "b" / "calibration.json").read_text())
    assert cal["n_prompts"] == 3 and cal["seeds"] == [0, 1, 2] and cal["n_images"] == 9
    # stats = mean/std(ddof=1) of the raw baseline scores over prompts x calibration seeds
    ctx = Context(cfg)
    ctx.suite.configure(cfg.objectives, require_stats=False)
    vals = []
    for p in ("a cat", "a dog", "a red bird"):
        enc = ctx.backend.encode_prompt(p)
        space = PromptEmbeddingSpace(enc, cfg.search_space)
        vals.extend(Evaluator(ctx.backend, ctx.suite, space, enc, [0, 1, 2]).raw_per_image(space.zeros())
                    ["toy_target"].tolist())
    assert cal["stats"]["toy_target"]["mean"] == pytest.approx(np.mean(vals))
    assert cal["stats"]["toy_target"]["std"] == pytest.approx(np.std(vals, ddof=1))
    # re-running reuses the stored calibration -> same fingerprints -> runs are skipped
    mtime = (tmp_path / "b" / "calibration.json").stat().st_mtime
    out = run_batch(cfg, tmp_path / "b", report=False)
    assert (tmp_path / "b" / "calibration.json").stat().st_mtime == mtime
    assert len(out) == 3


def test_calibration_seed_rules_and_explicit_stats(tmp_path):
    cfg = make_cfg(tmp_path, evaluation__test_seeds=[2])
    assert calibration_seeds(cfg, 1) == [0, 1, 3, 4, 5, 6, 7, 8]  # 8 images, skips the test seed
    assert calibration_seeds(cfg, 4) == [0, 1]
    cfg.objectives.calibration_seeds = [10, 11]
    assert calibration_seeds(cfg, 1) == [10, 11]
    items = [{"type": "toy_target", "mean": -0.1, "std": 0.05}, {"type": "toy_bright", "mean": 0.5, "std": 0.1}]
    explicit = make_cfg(tmp_path, items)
    assert needs_calibration(explicit) == []
    run_prompt(explicit, "a cat", tmp_path / "r")
    assert not (tmp_path / "r" / "calibration.json").exists()
    assert needs_calibration(make_cfg(tmp_path, objectives__normalization="range")) == []


def test_zero_spread_objective_cannot_be_zscored(tmp_path):
    items = [{"type": "toy_target"}, {"type": "toy_drift"}]  # drift of a baseline is always 0
    with pytest.raises(ValueError, match="no spread"):
        run_prompt(make_cfg(tmp_path, items), "a cat", tmp_path / "r")


# ----------------------------------------------------------- 11. tuning vs evaluation
def test_tuning_prompts_must_not_overlap_the_evaluation_set(tmp_path):
    prompts = tmp_path / "eval.txt"
    prompts.write_text("a cat\na dog\na red bird\n")
    cfg = make_cfg(tmp_path)
    cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
    cfg.tuning.n_trials = 1
    cfg.tuning.search_space = {"optimizer.params.sigma0": {"type": "float", "low": 0.05, "high": 1.0}}
    cfg.tuning.prompts = ["A  Dog", "the moon"]
    with pytest.raises(ValueError, match="1 of 2 tuning prompts"):
        run_tuning(cfg, tmp_path / "study")
    assert not (tmp_path / "study").exists()
    cfg.tuning.prompts = ["the moon", "a tree"]
    study = run_tuning(cfg, tmp_path / "study")
    assert len(study.trials) == 1 and (tmp_path / "study" / "calibration.json").exists()


# ------------------------------------------------------------- compatibility
def test_new_fields_keep_old_fingerprints(tmp_path):
    cfg = make_cfg(tmp_path, objectives__normalization="range")
    d = {k: v for k, v in cfg.to_dict().items() if k not in ("budget", "experiment", "tuning", "dataset")}
    d["evaluation"].pop("test_seeds")
    d["objectives"].pop("calibration_seeds")
    for it in d["objectives"]["items"]:
        it.pop("eval_only")
    old = hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]
    assert cfg.fingerprint() == old
    cfg.evaluation.test_seeds = [9]
    assert cfg.fingerprint() != old


# ------------------------------------------------- baseline_counts_as_best (default false)
def _drift_only(tmp_path, **over):
    # drift vs the baseline is maximal (0) for the baseline itself, so no candidate can beat it
    return make_cfg(tmp_path, [{"type": "toy_drift"}], objectives__normalization="range", **over)


def test_baseline_does_not_compete_by_default(tmp_path):
    cfg = _drift_only(tmp_path)
    assert cfg.experiment.baseline_counts_as_best is False
    s = run_prompt(cfg, "a cat", tmp_path / "r")
    ev = pd.read_csv(tmp_path / "r" / "evaluations.csv")
    searched = ev[ev["evaluation"] > 0]
    assert s["best"]["evaluation"] > 0
    assert s["best"]["fitness"] == pytest.approx(searched["fitness"].max())
    assert s["improvement"]["fitness"] < 0  # the search found nothing better than the original
    h = pd.read_csv(tmp_path / "r" / "history.csv")
    assert np.isnan(h.loc[0, "best_so_far"]) and np.isnan(ev.loc[0, "best_so_far"])
    assert np.isfinite(h.loc[1:, "best_so_far"]).all()
    assert any((tmp_path / "r" / "plots").glob("evolution.png"))


def test_baseline_can_compete_when_enabled(tmp_path):
    s = run_prompt(_drift_only(tmp_path, experiment__baseline_counts_as_best=True), "a cat", tmp_path / "r")
    assert s["best"]["evaluation"] == 0 and s["improvement"]["fitness"] == 0.0


def test_resume_refuses_a_changed_baseline_rule(tmp_path):
    old = _drift_only(tmp_path, experiment__baseline_counts_as_best=True, budget__max_evaluations=12)
    run_prompt(old, "a cat", tmp_path / "r")
    with pytest.raises(RuntimeError, match="baseline_counts_as_best: true"):
        run_prompt(_drift_only(tmp_path), "a cat", tmp_path / "r")
    # checkpoints written before the flag was stored: the run's config.yaml tells
    import torch
    ck = torch.load(tmp_path / "r" / "checkpoint.pt", weights_only=False)
    ck.pop("baseline_counts_as_best")
    torch.save(ck, tmp_path / "r" / "checkpoint.pt")
    with pytest.raises(RuntimeError, match="baseline_counts_as_best: true"):
        run_prompt(_drift_only(tmp_path), "a cat", tmp_path / "r")
    s = run_prompt(_drift_only(tmp_path, experiment__baseline_counts_as_best=True), "a cat", tmp_path / "r")
    assert s["evaluations"] == 36  # resumed with the original rule


def test_batch_refuses_mixed_baseline_rules(tmp_path):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\n")
    old = make_cfg(tmp_path, experiment__baseline_counts_as_best=True)
    old.dataset.name, old.dataset.path = "file", str(prompts)
    run_batch(old, tmp_path / "b", report=False)
    new = make_cfg(tmp_path)
    new.dataset.name, new.dataset.path = "file", str(prompts)
    with pytest.raises(ValueError, match="baseline_counts_as_best: true"):
        run_batch(new, tmp_path / "b", report=False)
    assert len(run_batch(old, tmp_path / "b", report=False)) == 2  # same rule: all skipped
