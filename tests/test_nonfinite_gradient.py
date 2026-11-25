"""A non-finite gradient ends the run of that prompt with what it found; the batch goes on (eigo 3.0)."""

import json

import numpy as np
import pandas as pd
import torch

from eigo.config import config_from_dict
from eigo.experiment import run_batch, run_prompt
from eigo.experiment.batch import is_complete
from eigo.objectives.base import Objective
from eigo.registry import OBJECTIVES

from conftest import toy_config_dict

if "toy_nan_grad" not in OBJECTIVES:

    @OBJECTIVES.register("toy_nan_grad")
    class ToyNanGrad(Objective):
        """Brightness with a finite value but a NaN gradient: d sqrt(z)/dz is inf at z = 0, and z
        itself has a zero gradient w.r.t. the image (inf * 0)."""

        type = "toy_nan_grad"
        default_range = (0.0, 1.0)

        def _score(self, images, prompt):
            zero = (images - images.detach()).abs().sum(dim=(1, 2, 3))
            return images.mean(dim=(1, 2, 3)) + torch.sqrt(zero)


def test_nan_gradient_ends_the_prompt_and_keeps_the_evaluated_point(tmp_path):
    data = toy_config_dict(tmp_path, optimizer="adamw", params={"lr": 0.1})
    data["objectives"]["items"] = [{"type": "toy_nan_grad", "weight": 1.0}]
    data["objectives"]["normalization"] = "none"  # no calibration: the config (and fingerprint) stays as given
    cfg = config_from_dict(data)
    out = tmp_path / "r"
    s = run_prompt(cfg, "a cat", out)
    assert s["stop_reason"] == "non_finite_gradient"
    # the point whose update failed was rendered and scored: it counts, and it is the best found
    assert s["evaluations"] == 1 and s["generations"] == 1
    assert np.isfinite(s["best"]["fitness"]) and s["best"]["evaluation"] == 1
    assert len(pd.read_csv(out / "history.csv")) == 2  # baseline + that step
    for f in ("best.png", "best_genotype.npy", "best_embeddings.pt", "summary.json", "checkpoint.pt"):
        assert (out / f).exists(), f
    assert is_complete(out, cfg)  # a re-run of the batch skips it


def test_batch_goes_on_after_a_non_finite_gradient(toy_cfg, tmp_path, monkeypatch):
    from eigo.optimizers.adamw import AdamW

    real, calls = AdamW.step, {"n": 0}

    def flaky(self, fitness):
        calls["n"] += 1
        if calls["n"] == 3:  # third step of the first prompt
            raise FloatingPointError("Non-finite or missing gradient")
        return real(self, fitness)

    monkeypatch.setattr(AdamW, "step", flaky)
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\n")
    cfg = toy_cfg(optimizer="adamw", params={"lr": 0.1})
    cfg.budget.max_evaluations = 6
    cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
    batch = tmp_path / "b"
    summaries = run_batch(cfg, batch)
    assert [s["stop_reason"] for s in summaries] == ["non_finite_gradient", "max_evaluations"]
    assert [s["evaluations"] for s in summaries] == [3, 6]
    assert np.isfinite(summaries[0]["best"]["fitness"]) and summaries[0]["best"]["evaluation"] in (1, 2, 3)
    agg = json.loads((batch / "aggregate.json").read_text())
    assert agg["stop_reasons"] == {"non_finite_gradient": 1, "max_evaluations": 1}
    assert list(pd.read_csv(batch / "per_run.csv")["stop_reason"]) == ["non_finite_gradient", "max_evaluations"]
    assert "non_finite_gradient" in (batch / "report.md").read_text()
    # where the runs were made is recorded (wall-clock times only compare on the same GPU model)
    assert all(isinstance(s["machine"]["host"], str) and s["machine"]["gpu"] is None for s in summaries)  # CPU
    assert sum(agg["machines"].values()) == 2 and "Machines:" in (batch / "report.md").read_text()
    # nothing is repeated on a second call, and the early stop is still reported
    again = run_batch(cfg, batch)
    assert [s["evaluations"] for s in again] == [3, 6] and calls["n"] == 3 + 6
