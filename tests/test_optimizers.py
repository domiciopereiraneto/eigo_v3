import numpy as np
import pytest
import torch

from eigo.config import OptimizerConfig
from eigo.optimizers import OPTIMIZERS, build_optimizer

DIM = 10
TARGET = np.linspace(-0.5, 0.5, DIM)


def fitness(X):
    return -np.sum((np.atleast_2d(X) - TARGET) ** 2, axis=1)


BLACK_BOX = {
    "cmaes": {"sigma0": 0.3},
    "sep_cmaes": {"sigma0": 0.3},
    "snes": {"sigma0": 0.3},
    "cosyne": {"popsize": 20, "mutation_std": 0.05, "init_std": 0.3},
    "ga": {"popsize": 20, "mutation_std": 0.05, "init_std": 0.3},
    "zero_order": {"step_size": 0.05, "popsize": 8, "step_decay": 0.9},
    "random": {"sigma": 0.3, "popsize": 16},
}


def run(opt, gens):
    for _ in range(gens):
        X = opt.ask()
        opt.tell(X, fitness(X))
    return opt


@pytest.mark.parametrize("name", list(BLACK_BOX))
def test_black_box_improves(name):
    opt = build_optimizer(OptimizerConfig(name=name, seed=3, params=BLACK_BOX[name]), DIM)
    start = fitness(np.zeros(DIM))[0]
    run(opt, 60)
    assert opt.best_f > start
    if name != "random":  # model-based methods should get close
        assert opt.best_f > 0.5 * start


@pytest.mark.parametrize("name", list(BLACK_BOX))
def test_checkpoint_resume_is_exact(name):
    cfg = OptimizerConfig(name=name, seed=5, params=BLACK_BOX[name])
    a = run(build_optimizer(cfg, DIM), 5)
    state = a.state_dict()
    Xa = run(a, 3).ask()
    b = build_optimizer(cfg, DIM)
    b.load_state_dict(state)
    Xb = run(b, 3).ask()
    np.testing.assert_allclose(Xa, Xb)


def test_unknown_param_rejected():
    with pytest.raises(KeyError):
        build_optimizer(OptimizerConfig(name="snes", params={"sigma": 1.0}), DIM)


def test_full_cma_dim_guard():
    with pytest.raises(ValueError):
        build_optimizer(OptimizerConfig(name="cmaes", params={"max_dim": 5}), DIM)


def test_cosyne_permutation_keeps_column_multisets():
    opt = build_optimizer(OptimizerConfig(name="cosyne", params={"popsize": 12, "permute_prob": 0.6}), DIM)
    child = opt.rng.standard_normal((9, DIM))
    out = opt._permute(child)
    np.testing.assert_allclose(np.sort(out, 0), np.sort(child, 0))


def test_elitist_ask_sizes():
    ga = build_optimizer(OptimizerConfig(name="ga", params={"popsize": 10, "elite": 3}), DIM)
    X = ga.ask()
    assert len(X) == 10
    ga.tell(X, fitness(X))
    assert len(ga.ask()) == 7


def test_adamw_step_ascends():
    opt = build_optimizer(OptimizerConfig(name="adamw", params={"lr": 0.05}), DIM)
    t = torch.tensor(TARGET, dtype=torch.float32)
    for _ in range(100):
        x = opt.current()
        opt.step(-((x[0] - t) ** 2).sum())
    assert opt.best_f > -0.05
    state = opt.state_dict()
    opt2 = build_optimizer(OptimizerConfig(name="adamw", params={"lr": 0.05}), DIM)
    opt2.load_state_dict(state)
    torch.testing.assert_close(opt2.param.detach(), opt.param.detach())


def test_registry_has_all_families():
    for n in ("cmaes", "sep_cmaes", "snes", "cosyne", "ga", "zero_order", "random", "adamw"):
        assert n in OPTIMIZERS
