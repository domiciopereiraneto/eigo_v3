"""Every shipped config loads, and the model x optimizer grid in configs/experiments is consistent."""

from pathlib import Path

import pytest

from eigo.config import load_config
from eigo.experiment.runner import planned_evaluations
from eigo.optimizers import build_optimizer

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
PAIRS = sorted((CONFIGS / "experiments").glob("*.yaml"))
MODELS = ("sd15", "sdxl_turbo", "sana_sprint")
OPTIMIZERS = ("adamw", "zero_order", "cosyne", "ga", "sep_cmaes", "snes")


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")) + PAIRS, ids=lambda p: p.name)
def test_config_loads(path):
    load_config(path)


def test_pair_grid_is_complete():
    assert {p.stem for p in PAIRS} == {f"{m}_{o}" for m in MODELS for o in OPTIMIZERS}


@pytest.mark.parametrize("path", PAIRS, ids=lambda p: p.stem)
def test_pair_budget_is_whole_generations_and_nfe_matched(path):
    cfg = load_config(path)
    assert cfg.experiment.name == path.stem
    opt = build_optimizer(cfg.optimizer, 1000)
    budget = cfg.budget.max_evaluations
    assert planned_evaluations(opt, budget) == budget  # no evaluation wasted
    # gradient steps cost 3 forward passes (forward + activation-only backward + checkpoint recomputation)
    factor = 3 if opt.gradient_based else 1
    assert 256 - factor < budget * factor <= 256


@pytest.mark.parametrize("model", MODELS)
def test_pairs_share_the_protocol_within_a_model(model):
    cfgs = [load_config(CONFIGS / "experiments" / f"{model}_{o}.yaml") for o in OPTIMIZERS]
    ref = cfgs[0]
    for c in cfgs[1:]:
        assert c.objectives == ref.objectives and c.evaluation == ref.evaluation
        assert c.dataset == ref.dataset and c.search_space == ref.search_space
        assert c.backend.model_id == ref.backend.model_id
