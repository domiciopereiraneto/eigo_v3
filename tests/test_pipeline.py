import json

import numpy as np
import pandas as pd
import pytest
import torch

from eigo.backends import build_backend
from eigo.config import SearchSpaceConfig, config_from_dict, load_config
from eigo.experiment import Context, run_batch, run_prompt
from eigo.experiment.tuning import run_tuning
from eigo.reporting import compare_batches
from eigo.search import PromptEmbeddingSpace

from conftest import toy_config_dict


# ------------------------------------------------------------------ config
def test_config_rejects_unknown_keys(tmp_path):
    with pytest.raises(KeyError):
        config_from_dict({"optimizer": {"nmae": "snes"}})


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("optimizer: {name: snes}\n")
    cfg = load_config(p, ["optimizer.params.sigma0=0.5", "budget.max_evaluations=7", "evaluation.seeds=[3,4]"])
    assert cfg.optimizer.params == {"sigma0": 0.5}
    assert cfg.budget.max_evaluations == 7 and cfg.evaluation.seeds == [3, 4]


# ------------------------------------------------------------ search space
def _enc(toy_cfg):
    be = build_backend(toy_cfg().backend)
    return be, be.encode_prompt("a cat")


def test_space_zero_is_identity(toy_cfg):
    be, enc = _enc(toy_cfg)
    for tokens, proj in (("all", None), ("active", None), ([0, -1], None), ("all", 7)):
        space = PromptEmbeddingSpace(enc, SearchSpaceConfig(tokens=tokens, projection_dim=proj))
        out = space.decode(space.zeros()[None])
        for k in enc.components:
            torch.testing.assert_close(out[k], enc.components[k].float())


def test_space_active_tokens_only(toy_cfg):
    be, enc = _enc(toy_cfg)
    space = PromptEmbeddingSpace(enc, SearchSpaceConfig(tokens="active", components=["prompt_embeds"]))
    assert space.dim == 3 * 6
    out = space.decode(np.ones((2, space.dim)))
    diff = (out["prompt_embeds"] - enc.components["prompt_embeds"]).abs()
    assert diff[:, :3].min() > 0 and diff[:, 3].max() == 0
    torch.testing.assert_close(out["pooled"], enc.components["pooled"].expand(2, -1))


def test_space_projection_preserves_scale(toy_cfg):
    be, enc = _enc(toy_cfg)
    space = PromptEmbeddingSpace(enc, SearchSpaceConfig(projection_dim=5, scale_mode="absolute"))
    x = torch.randn(2000, 5)
    delta = torch.cat([(v - enc.components[k]).flatten(1) for k, v in space.decode(x).items()], 1)
    assert abs(float(delta.std()) - 1.0) < 0.1


def test_space_decode_differentiable(toy_cfg):
    be, enc = _enc(toy_cfg)
    space = PromptEmbeddingSpace(enc, SearchSpaceConfig(projection_dim=4))
    x = torch.zeros(1, 4, requires_grad=True)
    sum(v.sum() for v in space.decode(x).values()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# --------------------------------------------------------------- end-to-end
@pytest.mark.parametrize("opt,params", [("snes", {"popsize": 6}), ("cmaes", {"popsize": 6}),
                                        ("ga", {"popsize": 8}), ("zero_order", {"popsize": 5}),
                                        ("adamw", {"lr": 0.1})])
def test_run_end_to_end(toy_cfg, tmp_path, opt, params):
    cfg = toy_cfg(optimizer=opt, params=params)
    out = tmp_path / opt
    ctx = Context(cfg)
    s = run_prompt(cfg, "a cat", out, ctx=ctx)
    # the saved best genotype must reproduce the reported best fitness
    from eigo.experiment.evaluator import Evaluator
    enc = ctx.backend.encode_prompt("a cat")
    space = PromptEmbeddingSpace(enc, cfg.search_space)
    ev = Evaluator(ctx.backend, ctx.suite, space, enc, cfg.evaluation.seeds)
    again = ev.evaluate(np.load(out / "best_genotype.npy")[None]).fitness[0]
    assert np.isclose(again, s["best"]["fitness"], rtol=1e-5)
    assert s["evaluations"] <= 40 and s["best"]["fitness"] >= s["baseline"]["fitness"]
    for f in ("history.csv", "evaluations.csv", "best.png", "baseline.png", "summary.json", "report.md",
              "plots/evolution.png", "plots/objectives.png", "best_embeddings.pt", "checkpoint.pt"):
        assert (out / f).exists(), f
    ev = pd.read_csv(out / "evaluations.csv")
    assert ev["evaluation"].max() == s["evaluations"]
    assert np.isclose(ev["fitness"].max(), s["best"]["fitness"])


def test_resume_extends_budget_identically(toy_cfg, tmp_path):
    full = run_prompt(toy_cfg(params={"popsize": 6}), "a dog", tmp_path / "full")
    part = toy_cfg(params={"popsize": 6})
    part.budget.max_evaluations = 18
    run_prompt(part, "a dog", tmp_path / "resumed")
    resumed = run_prompt(toy_cfg(params={"popsize": 6}), "a dog", tmp_path / "resumed")
    assert resumed["evaluations"] == full["evaluations"]
    a = pd.read_csv(tmp_path / "full" / "evaluations.csv")
    b = pd.read_csv(tmp_path / "resumed" / "evaluations.csv")
    np.testing.assert_allclose(a["fitness"], b["fitness"], rtol=1e-6)


def test_save_population(toy_cfg, tmp_path):
    cfg = toy_cfg(params={"popsize": 8})
    cfg.experiment.save_population = True
    s = run_prompt(cfg, "a cat", tmp_path / "r")
    gens = sorted((tmp_path / "r" / "population").iterdir())
    assert len(gens) == s["generations"] == 5
    z = np.load(gens[-1] / "population.npz")
    assert z["genotypes"].shape[0] == 8 and len(list(gens[-1].glob("ind_???.png"))) == 8
    assert z["evaluation"][-1] == s["evaluations"]
    ev = pd.read_csv(tmp_path / "r" / "evaluations.csv").set_index("evaluation")
    np.testing.assert_allclose(z["fitness"], ev.loc[z["evaluation"], "fitness"], rtol=1e-6)
    np.testing.assert_allclose(z["score_toy_bright"], ev.loc[z["evaluation"], "toy_bright"], rtol=1e-6)
    # off by default
    run_prompt(toy_cfg(params={"popsize": 8}), "a cat", tmp_path / "off")
    assert not (tmp_path / "off" / "population").exists()


def test_eta_uses_remaining_budget(toy_cfg, tmp_path):
    from eigo.experiment.runner import PromptRun
    cfg = toy_cfg()
    cfg.budget.max_evaluations, cfg.budget.max_generations = 100, 8
    r = PromptRun(cfg, "x", tmp_path)
    # baseline at t=5s, then 3 generations of 10 candidates at 10s each
    r.history = [{"elapsed_s": 5.0, "n_candidates": 1}] + \
                [{"elapsed_s": 5.0 + 10 * g, "n_candidates": 10} for g in (1, 2, 3)]
    r.generation, r.evaluations = 3, 30
    assert r._total_generations() == 8
    assert r._eta() == pytest.approx(50.0)  # min(70//10=7, 8-3=5) generations left x 10s
    cfg.budget.max_generations = None
    assert r._eta() == pytest.approx(70.0)


def test_resume_rejects_changed_config(toy_cfg, tmp_path):
    run_prompt(toy_cfg(params={"popsize": 6}), "a dog", tmp_path / "r")
    with pytest.raises(RuntimeError):
        run_prompt(toy_cfg(params={"popsize": 8}), "a dog", tmp_path / "r")


def test_batch_compare_and_tuning(toy_cfg, tmp_path):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\na red bird\n")
    dirs = []
    for opt, params in (("snes", {"popsize": 6}), ("random", {"popsize": 6})):
        cfg = toy_cfg(optimizer=opt, params=params)
        cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
        ctx = Context(cfg)
        run_batch(cfg, tmp_path / opt, ctx=ctx)
        assert (tmp_path / opt / "report.md").exists()
        m = pd.read_csv(tmp_path / opt / "metrics.csv", index_col=0)
        assert {"baseline_mean", "best_min", "best_max", "best_std", "improvement_mean"} <= set(m.columns)
        run_batch(cfg, tmp_path / opt, ctx=ctx)  # second call: everything skipped
        dirs.append(tmp_path / opt)
    table = compare_batches(dirs, tmp_path / "cmp", ["snes", "random"])
    assert list(table.index) == ["snes", "random"]

    cfg = toy_cfg(params={"popsize": 6})
    cfg.tuning.prompts = ["a cat", "a dog"]
    cfg.tuning.n_trials = 3
    cfg.tuning.search_space = {"optimizer.params.sigma0": {"type": "float", "low": 0.05, "high": 1.0, "log": True}}
    study = run_tuning(cfg, tmp_path / "study")
    assert len(study.trials) == 3 and (tmp_path / "study" / "best_config.yaml").exists()
    study = run_tuning(cfg, tmp_path / "study")  # resume: target already reached
    assert len(study.trials) == 3


def test_diffusiondb_loader(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    from eigo.config import DatasetConfig
    from eigo.experiment.datasets import load_prompts

    path = tmp_path / "metadata.parquet"
    pq.write_table(pa.table({
        "prompt": ["a cat", "a dog", "a cat", "  ", "nsfw prompt", "a bird"],
        "prompt_nsfw": [0.01, 0.02, 0.01, 0.0, 0.9, 0.03],
        "image_nsfw": [0.1, 0.2, 2.0, 0.0, 0.5, 0.3],
    }), path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(path))

    items = load_prompts(DatasetConfig(name="diffusiondb"))  # dedup, drop empty, prompt_nsfw < 0.1
    assert [it["prompt"] for it in items] == ["a cat", "a dog", "a bird"]
    assert items[0]["n_images"] == 2
    no_filter = load_prompts(DatasetConfig(name="diffusiondb", options={"max_prompt_nsfw": None}))
    assert len(no_filter) == 4
    # "a cat" has a safety-blurred image (image_nsfw = 2.0)
    strict = load_prompts(DatasetConfig(name="diffusiondb", options={"max_image_nsfw": 2.0}))
    assert [it["prompt"] for it in strict] == ["a dog", "a bird"]
    assert len(load_prompts(DatasetConfig(name="diffusiondb", shuffle=True, limit=2))) == 2
    with pytest.raises(KeyError):
        load_prompts(DatasetConfig(name="diffusiondb", options={"bogus": 1}))
