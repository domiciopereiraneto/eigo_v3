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
    "cosyne_elitist": {"popsize": 20, "mutation_std": 0.05, "init_std": 0.3},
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
    for n in ("cmaes", "sep_cmaes", "snes", "cosyne", "cosyne_elitist", "ga", "zero_order", "random", "adamw",
              "noise_best_of_n"):
        assert n in OPTIMIZERS



# --------------------------------------------------------------- CoSyNE (Gomez et al. 2008)
def test_cosyne_reevaluates_whole_population_every_generation():
    opt = build_optimizer(OptimizerConfig(name="cosyne", seed=0, params={"popsize": 12}), DIM)
    for _ in range(4):
        X = opt.ask()
        assert X.shape == (12, DIM)
        opt.tell(X, fitness(X))
    assert opt.generation_sizes() == (12, 12)


def test_cosyne_generation_structure():
    """Top 25% are parents; their 1-point-crossover children replace the worst rows; the
    other rows are permuted per column (elites included); best row keeps its weights
    under the fitness-based probability."""
    opt = build_optimizer(OptimizerConfig(name="cosyne", seed=1, params={"popsize": 12, "mutation_rate": 0.0}), DIM)
    X = opt.ask()
    f = fitness(X)
    opt.tell(X, f)
    order = np.argsort(-f, kind="stable")
    ranked = X[order]
    n_par = 3  # round(0.25 * 12)
    new = opt.population
    kept, children = new[:-n_par], new[-n_par:]
    # permutation only reorders weights within each column of the non-offspring rows
    np.testing.assert_allclose(np.sort(kept, 0), np.sort(ranked[:-n_par], 0))
    # fitness-based probability: p = 0 for the best genotype -> unchanged
    np.testing.assert_allclose(kept[0], ranked[0])
    # children (no mutation) = prefix of one parent + suffix of another parent
    parents = ranked[:n_par]
    for c in children:
        ok = False
        for a in parents:
            for b in parents:
                for cut in range(1, DIM):
                    if np.allclose(c[:cut], a[:cut]) and np.allclose(c[cut:], b[cut:]):
                        ok = True
        assert ok


def test_cosyne_uniform_permute_prob_and_cauchy_mutation():
    opt = build_optimizer(OptimizerConfig(name="cosyne", seed=2, params={"popsize": 8, "permute_prob": 0.0}), DIM)
    X = opt.ask()
    f = fitness(X)
    opt.tell(X, f)
    ranked = X[np.argsort(-f, kind="stable")]
    np.testing.assert_allclose(opt.population[:6], ranked[:6])  # nothing permuted
    assert opt.mutation == "cauchy" and opt.mutation_rate == 0.3
    with pytest.raises(ValueError):
        build_optimizer(OptimizerConfig(name="cosyne", params={"permute_prob": 2.0}), DIM)


def test_cosyne_refuses_old_elitist_checkpoint():
    old = build_optimizer(OptimizerConfig(name="cosyne_elitist", params={"popsize": 8}), DIM)
    new = build_optimizer(OptimizerConfig(name="cosyne", params={"popsize": 8}), DIM)
    with pytest.raises(RuntimeError, match="cosyne_elitist"):
        new.load_state_dict(old.state_dict())


def test_cosyne_elitist_keeps_previous_behaviour():
    opt = build_optimizer(OptimizerConfig(name="cosyne_elitist", params={"popsize": 12, "elite_ratio": 0.25}), DIM)
    X = opt.ask()
    assert len(X) == 12
    opt.tell(X, fitness(X))
    assert len(opt.ask()) == 9 and opt.generation_sizes() == (12, 9)


# ------------------------------------------------------------------ zero-order defaults
def test_zero_order_defaults_follow_ma_et_al():
    opt = build_optimizer(OptimizerConfig(name="zero_order", params={"step_size": 0.05}), DIM)
    assert opt.neighborhood == "sphere" and opt.accept == "always"
    X = opt.ask()  # pivot + popsize neighbours
    dist = np.linalg.norm(X[1:] - X[0], axis=1)
    np.testing.assert_allclose(dist, 0.05 * np.sqrt(DIM))  # lambda = step_size * sqrt(d)
    # accept: always -> the pivot moves to the best neighbour even when it is worse
    f = np.r_[10.0, np.zeros(len(X) - 1)]
    f[3] = 1.0
    opt.tell(X, f)
    np.testing.assert_allclose(opt.pivot, X[3])
    assert opt.generation_sizes() == (9, 8)


# ------------------------------------------------------------------------------ bounds
def test_cmaes_passes_bounds_to_pycma():
    opt = build_optimizer(OptimizerConfig(name="cmaes", seed=0, params={"sigma0": 0.5}), DIM, bound=0.2)
    assert opt.handles_bounds
    for _ in range(40):
        X = opt.ask()
        assert np.all(np.abs(X) <= 0.2 + 1e-12)
        opt.tell(X, fitness(X))
    assert np.all(np.abs(opt.center) <= 0.2 + 1e-12)
    # TARGET lies partly outside the box: the optimum is TARGET clipped to the box
    np.testing.assert_allclose(opt.best_x, np.clip(TARGET, -0.2, 0.2), atol=0.05)


def test_sep_cmaes_repairs_and_penalises():
    opt = build_optimizer(OptimizerConfig(name="sep_cmaes", seed=0, params={"sigma0": 0.5}), DIM, bound=0.2)
    assert opt.handles_bounds
    X = opt.ask()
    assert np.all(np.abs(X) <= 0.2) and np.any(np.abs(opt._raw) > 0.2)  # repaired for evaluation
    raw = opt._raw.copy()
    mean0, sigma0 = opt.mean.copy(), opt.sigma
    f = fitness(X)
    opt.tell(X, f)
    # the update uses the unrepaired samples ranked by the penalised fitness
    pen = f - np.sum((raw - X) ** 2, axis=1)
    top = np.argsort(-pen)[: opt.mu]
    np.testing.assert_allclose(opt.mean, mean0 + opt.weights @ (raw[top] - mean0))
    assert sigma0 > 0 and np.all(np.abs(opt.center) <= 0.2)
    for _ in range(60):
        X = opt.ask()
        assert np.all(np.abs(X) <= 0.2)
        opt.tell(X, fitness(X))
    np.testing.assert_allclose(opt.best_x, np.clip(TARGET, -0.2, 0.2), atol=0.05)


@pytest.mark.parametrize("name", ["cmaes", "sep_cmaes"])
def test_bounded_resume_is_exact(name):
    cfg = OptimizerConfig(name=name, seed=4, params={"sigma0": 0.5})
    a = build_optimizer(cfg, DIM, bound=0.3)
    run(a, 3)
    state = a.state_dict()
    Xa = run(a, 2).ask()
    b = build_optimizer(cfg, DIM, bound=0.3)
    b.load_state_dict(state)
    np.testing.assert_allclose(Xa, run(b, 2).ask())


def test_unbounded_optimisers_do_not_handle_bounds():
    for n in ("snes", "ga", "cosyne", "random", "zero_order"):
        assert not build_optimizer(OptimizerConfig(name=n), DIM, bound=1.0).handles_bounds


# ------------------------------------------------------- high-dimensional adaptation note
def test_step_size_adaptation_is_negligible_in_high_dimension():
    """The docs claim: at d ~ 10^4-10^5 and short budgets sigma/C barely move, so sigma0
    dominates. Check it for 15 generations of popsize 16 at d = 20,000."""
    d, rng = 20_000, np.random.default_rng(0)
    sep = build_optimizer(OptimizerConfig(name="sep_cmaes", params={"sigma0": 0.1, "popsize": 16}), d)
    snes = build_optimizer(OptimizerConfig(name="snes", params={"sigma0": 0.1, "popsize": 16}), d)
    for _ in range(15):
        for opt in (sep, snes):
            X = opt.ask()
            opt.tell(X, rng.standard_normal(len(X)))  # uninformative fitness
    assert abs(np.log(sep.sigma / 0.1)) < 0.05
    assert np.all(np.abs(sep.C - 1) < 0.05)
    assert np.all(np.abs(np.log(snes.sigma / 0.1)) < 0.1)


# --------------------------------------------------------------------- noise best-of-N
def test_noise_best_of_n_keeps_x0_and_draws_fresh_seeds():
    x0 = np.full(DIM, 0.3)
    opt = build_optimizer(OptimizerConfig(name="noise_best_of_n", seed=0, params={"popsize": 6}), DIM, x0)
    seen = set()
    for g in range(3):
        X = opt.ask()
        np.testing.assert_allclose(X, np.repeat(x0[None], 6, 0))
        S = opt.candidate_seeds(2)
        assert S.shape == (6, 2)
        assert not (set(S.ravel().tolist()) & seen)
        seen |= set(S.ravel().tolist())
        f = np.arange(6.0) + 10 * g
        opt.tell(X, f)
        np.testing.assert_array_equal(opt.best_seeds, S[5])
    np.testing.assert_allclose(opt.center, x0)
    assert min(seen) >= 2 ** 20
    # checkpoint/resume reproduces the seed stream
    state = opt.state_dict()
    opt.ask()
    a = opt.candidate_seeds(2)
    opt2 = build_optimizer(OptimizerConfig(name="noise_best_of_n", seed=0, params={"popsize": 6}), DIM, x0)
    opt2.load_state_dict(state)
    opt2.ask()
    np.testing.assert_array_equal(a, opt2.candidate_seeds(2))
