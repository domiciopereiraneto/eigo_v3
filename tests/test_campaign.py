"""The v3 campaign spec (configs/campaign/drawbench_v3.yaml) and campaign.py's derived units, without a GPU."""

import importlib.util
import json
import types
from pathlib import Path

import pytest
import yaml

from eigo.config import config_from_dict
from eigo.experiment.runner import gradient_factor

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("campaign", ROOT / "scripts" / "campaign.py")
campaign = importlib.util.module_from_spec(_s)
_s.loader.exec_module(campaign)

MODELS = ("sd15", "sdxl_turbo", "sana_sprint")
METRICS = ("imagereward", "clipscore", "hpsv2")
OPTIMIZERS = ("adamw", "adamw240", "zero_order", "cosyne", "ga", "sep_cmaes", "snes", "snes_ext")


@pytest.fixture
def spec(tmp_path):
    s = campaign.load_spec(ROOT / "configs" / "campaign" / "drawbench_v3.yaml")
    s["_out"] = tmp_path / "out"
    return s


def unit(m, o, g="clipscore"):
    return campaign.SEP.join((m, o, g))


def args(**kw):
    return types.SimpleNamespace(**{"stale_minutes": 20.0, "host": "h", "stage": "all", "retry_failed": False,
                                    "dry_run": False, **kw})


# ------------------------------------------------------------------- the spec
def test_grid_and_order(spec):
    units = campaign.select_units(spec, None)
    assert set(units) == {unit(m, o, g) for m in MODELS for o in OPTIMIZERS for g in METRICS}
    derived = [campaign.is_derived(spec, u) for u in units]
    assert sum(derived) == 9 and derived == sorted(derived)  # the snes_ext units come last


def test_every_unit_gives_valid_configs(spec):
    for u in campaign.all_units(spec):
        p = campaign.write_configs(spec, u)  # validates with eigo.config
        assert p.batch_cfg.exists()
        assert p.tune_cfg.exists() != campaign.is_derived(spec, u)  # a derived unit has no study


@pytest.mark.parametrize("model", MODELS)
def test_adamw_arms(spec, model):
    _, base = campaign.build_configs(spec, unit(model, "adamw"))
    _, long = campaign.build_configs(spec, unit(model, "adamw240"))
    ckpt = base["backend"]["gradient_checkpointing"]
    assert ckpt == (model == "sd15")  # SD 1.5 needs it for memory; the few-step models run without
    # the compute-matched baseline: steps x forward-equivalents per step = the 240 evaluations of the others
    assert base["budget"]["max_evaluations"] * gradient_factor(ckpt) == 240
    assert long["budget"]["max_evaluations"] == 240 and long["backend"]["gradient_checkpointing"] == ckpt
    tune, _ = campaign.build_configs(spec, unit(model, "adamw240"))
    assert tune["budget"]["max_evaluations"] == 240  # tuned at its own budget, in its own study
    assert tune["tuning"]["study_name"] == unit(model, "adamw240")


@pytest.mark.parametrize("model", MODELS)
def test_snes_ext_is_snes_with_another_budget(spec, model):
    tune, ext = campaign.build_configs(spec, unit(model, "snes_ext"))
    _, snes = campaign.build_configs(spec, unit(model, "snes"))
    assert tune is None
    # a fixed budget: it only needs the study of snes, not the timings of adamw240
    assert campaign.unit_deps(spec, unit(model, "snes_ext")) == {"tune_from": unit(model, "snes"), "match_time_of": None}
    budget = ext["budget"]["max_evaluations"]
    assert budget == {"sd15": 1440, "sdxl_turbo": 720, "sana_sprint": 880}[model] and budget % 16 == 0
    # ... and covers the theoretical point: the forward-equivalents of AdamW with 240 steps
    _, long = campaign.build_configs(spec, unit(model, "adamw240"))
    assert budget >= 240 * gradient_factor(long["backend"]["gradient_checkpointing"])
    # same run definition (the fingerprint leaves the budget out): its first generations are the snes run
    assert config_from_dict(ext).fingerprint() == config_from_dict(snes).fingerprint()


def test_bad_derivations_are_rejected(spec):
    spec["optimizers"]["snes_ext"]["tune_from"] = "nope"
    with pytest.raises(SystemExit):
        campaign.write_configs(spec, unit("sd15", "snes_ext"))
    spec["optimizers"]["snes_ext"]["tune_from"] = "snes"
    spec["optimizers"]["sep_cmaes"]["match_time_of"] = "adamw240"  # without tune_from
    with pytest.raises(SystemExit):
        campaign.write_configs(spec, unit("sd15", "sep_cmaes"))


# -------------------------------------------------------- time-matched budget
def _summary(path: Path, evaluations: int, generations: int, total_s: float):
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(json.dumps(
        {"evaluations": evaluations, "generations": generations, "time": {"total_s": total_s}}))


def test_time_matched_budget(spec):
    ref = campaign.Paths(spec, unit("sd15", "adamw240"))
    src = campaign.Paths(spec, unit("sd15", "snes"))
    for i, t in enumerate((990.0, 1000.0, 1010.0)):
        _summary(ref.batch_dir / "prompts" / f"{i:04d}_p", 240, 240, t)
    _summary(ref.batch_dir / "prompts" / "0003_p", 100, 100, 400.0)  # stopped early: not averaged
    for i in range(2):
        _summary(src.batch_dir / "prompts" / f"{i:04d}_p", 240, 15, 150.0)  # 10 s per generation
    b = campaign.time_matched_budget(ref, src)
    assert b["generations"] == 100 and b["max_evaluations"] == 1600
    assert b["t_ref_s"] == pytest.approx(1000.0) and b["t_generation_s"] == pytest.approx(10.0)
    # never fewer generations than the source unit used
    for i in range(3):
        _summary(ref.batch_dir / "prompts" / f"{i:04d}_p", 240, 240, 50.0)
    assert campaign.time_matched_budget(ref, src)["max_evaluations"] == 240


# ------------------------------------------------------------------ the worker
def _small(spec, optimizers):
    """One model and metric; snes_ext made time-matched (the spec itself gives it a fixed budget)."""
    spec["models"] = {"sdxl_turbo": spec["models"]["sdxl_turbo"]}
    spec["metrics"] = {"clipscore": spec["metrics"]["clipscore"]}
    spec["optimizers"] = {k: spec["optimizers"][k] for k in optimizers}
    if "snes_ext" in spec["optimizers"]:
        spec["optimizers"]["snes_ext"]["match_time_of"] = "adamw240"
    return spec


def test_worker_runs_a_fixed_budget_derived_unit_once_its_source_is_tuned(spec, monkeypatch):
    spec["models"] = {"sdxl_turbo": spec["models"]["sdxl_turbo"]}
    spec["metrics"] = {"clipscore": spec["metrics"]["clipscore"]}
    spec["optimizers"] = {k: spec["optimizers"][k] for k in ("snes", "snes_ext")}
    log = []
    monkeypatch.setattr(campaign.Worker, "_run", _fake_eigo(log))
    monkeypatch.setattr(campaign.signal, "signal", lambda *a: None)
    campaign.Worker(spec, args()).run([("h:0#0", "0", campaign.select_units(spec, None))])
    ext = unit("sdxl_turbo", "snes_ext")
    assert log == [("tune", unit("sdxl_turbo", "snes"), 240), ("batch", unit("sdxl_turbo", "snes"), 240),
                   ("batch", ext, 720)]  # the spec's fixed budget, with the parameters of snes
    tuned = yaml.safe_load(campaign.Paths(spec, ext).batch_tuned_cfg.read_text())
    snes = yaml.safe_load(campaign.Paths(spec, unit("sdxl_turbo", "snes")).batch_tuned_cfg.read_text())
    assert tuned["optimizer"] == snes["optimizer"] and tuned["budget"]["max_evaluations"] == 720


def _fake_eigo(log):
    """Stands in for `python -m eigo tune|batch`: 10 s per AdamW step, 2 s per gradient-free evaluation."""

    def run(self, slot, gpu, cmd, p):
        stage, cfg, out = cmd[3], Path(cmd[5]), Path(cmd[7])
        data = yaml.safe_load(cfg.read_text())
        if stage == "tune":
            out.mkdir(parents=True, exist_ok=True)
            params = {k: (v["choices"][-1] if v["type"] == "categorical" else v["low"])
                      for k, v in data["tuning"]["search_space"].items()}
            (out / "best.json").write_text(json.dumps(
                {"value": 1.0, "params": params, "trial": 0, "metric": "improvement"}))
        else:
            evals = data["budget"]["max_evaluations"]
            grad = data["optimizer"]["name"] == "adamw"
            _summary(out / "prompts" / "0000_p", evals, evals if grad else evals // 16,
                     evals * (10.0 if grad else 2.0))
        log.append((stage, p.unit, data["budget"]["max_evaluations"]))
        return 0

    return run


def test_worker_runs_a_derived_unit_after_its_sources(spec, monkeypatch):
    spec = _small(spec, ("snes", "adamw240", "snes_ext"))
    log = []
    monkeypatch.setattr(campaign.Worker, "_run", _fake_eigo(log))
    monkeypatch.setattr(campaign.signal, "signal", lambda *a: None)
    campaign.Worker(spec, args()).run([("h:0#0", "0", campaign.select_units(spec, None))])
    ext = unit("sdxl_turbo", "snes_ext")
    assert [(s, u) for s, u, _ in log] == [
        ("tune", unit("sdxl_turbo", "adamw240")), ("batch", unit("sdxl_turbo", "adamw240")),
        ("tune", unit("sdxl_turbo", "snes")), ("batch", unit("sdxl_turbo", "snes")),
        ("batch", ext)]  # no study for the derived unit
    # AdamW: 240 steps x 10 s = 2400 s; SNES: 240 x 2 s / 15 generations = 32 s -> 75 generations x 16
    assert log[-1][2] == 1200
    p = campaign.Paths(spec, ext)
    text = p.batch_tuned_cfg.read_text()
    assert "of sdxl_turbo__snes__clipscore (" in text and "# budget: 75 generations x 16 = 1200 evaluations" in text
    tuned = yaml.safe_load(text)
    snes = yaml.safe_load(campaign.Paths(spec, unit("sdxl_turbo", "snes")).batch_tuned_cfg.read_text())
    assert tuned["optimizer"] == snes["optimizer"] and tuned["budget"] == {
        "max_evaluations": 1200, "max_generations": None, "time_limit_s": None}
    assert all(campaign.Paths(spec, u).marker("batch.done").exists() for u in campaign.all_units(spec))
    assert not p.marker("tune.done").exists() and not p.marker("failed").exists()


def test_derived_unit_alone_is_left_for_later(spec, monkeypatch):
    spec = _small(spec, ("snes", "adamw240", "snes_ext"))
    log = []
    monkeypatch.setattr(campaign.Worker, "_run", _fake_eigo(log))
    monkeypatch.setattr(campaign.signal, "signal", lambda *a: None)
    ext = unit("sdxl_turbo", "snes_ext")
    w = campaign.Worker(spec, args())
    w.run([("h:0#0", "0", [ext])])  # as with --only '*__snes_ext__*': its sources are not in this run
    p = campaign.Paths(spec, ext)
    assert log == [] and not p.marker("batch.done").exists() and not p.marker("failed").exists()
    assert w.deps_state(ext) == "blocked" and not p.claim.exists()


def test_deps_state(spec):
    spec = _small(spec, ("snes", "adamw240", "snes_ext"))
    ext, snes, adam = (unit("sdxl_turbo", o) for o in ("snes_ext", "snes", "adamw240"))
    w = campaign.Worker(spec, args())
    w.assigned = {ext, snes, adam}
    assert w.deps_state(ext) == "waiting"  # both still to come in this worker
    w.processed = {snes, adam}
    assert w.deps_state(ext) == "blocked"  # been through them, not finished, nobody running them
    for u in (snes, adam):
        m = campaign.Paths(spec, u).marker("batch.done")
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text("x")
    assert w.deps_state(ext) == "ready"


# ------------------------------------------------------------ several machines
def test_plan_keeps_derived_units_with_their_sources_and_honours_pins(spec):
    workers = [("a", "0", 1.0), ("a", "1", 1.0), ("b", "0", 1.0), ("b", "1", 1.0), ("c", "0", 1.0)]
    units = campaign.select_units(spec, None)
    plan = campaign.make_plan(spec, workers, units, pins=[("sd15__ga__*", "b"), ("sd15__adamw__*", "b")])
    host = {u: s["host"] for s in plan["slots"] for u in s["units"]}
    assert sorted(host) == sorted(units)  # every unit exactly once
    assert all(host[u] == "b" for u in units if u.startswith(("sd15__ga__", "sd15__adamw__")))
    for u in units:  # separate filesystems: a derived unit needs its sources' results on its own host
        for dep in campaign.unit_deps(spec, u).values():
            if dep is not None:
                assert host[dep] == host[u], (u, dep)
    loads = [s["est_load"] for s in plan["slots"]]
    assert min(loads) > 0 and max(loads) < 1.5 * sum(loads) / len(loads)  # and the load is spread evenly


def test_plan_rejects_a_pin_that_splits_a_group(spec):
    workers = [("a", "0", 1.0), ("b", "0", 1.0)]
    with pytest.raises(SystemExit):
        campaign.make_plan(spec, workers, campaign.select_units(spec, None),
                           pins=[("sd15__snes__clipscore", "a"), ("sd15__snes_ext__clipscore", "b")])
    with pytest.raises(SystemExit):
        campaign.make_plan(spec, workers, campaign.select_units(spec, None), pins=[("sd15__ga__*", "nowhere")])


def test_same_gpu_model_is_enforced(spec, monkeypatch, capsys):
    assert spec["gpu_name"] == "RTX A6000"
    monkeypatch.setattr(campaign, "gpu_names", lambda: {"0": "NVIDIA RTX A6000", "1": "NVIDIA GeForce RTX 3090"})
    campaign.check_gpus(spec, ["0", "0"])  # the expected model: fine
    with pytest.raises(SystemExit) as e:
        campaign.check_gpus(spec, ["0", "1"])
    assert "RTX 3090" in str(e.value) and "--any-gpu" in str(e.value)
    campaign.check_gpus(spec, ["1"], any_gpu=True)  # explicit override
    campaign.check_gpus(spec, ["7"])  # unknown index: a warning, not a refusal
    assert "cannot read the model of GPU 7" in capsys.readouterr().out
    monkeypatch.setattr(campaign, "gpu_names", lambda: {})
    campaign.check_gpus(spec, ["0"])  # no nvidia-smi: warn only
    del spec["gpu_name"]
    monkeypatch.setattr(campaign, "gpu_names", lambda: {"0": "anything"})
    campaign.check_gpus(spec, ["0"])  # no requirement in the spec
