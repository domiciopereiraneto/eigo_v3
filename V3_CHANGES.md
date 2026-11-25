# eigo v3: what changed from v2

Written 2026-11-25. Base: `eigo_v2` at commit `577cbed` plus its uncommitted working tree of that
day (`scripts/campaign.py` with `optimizer_overrides`, and `configs/campaign/drawbench.yaml` with
AdamW at 120 steps for the few-step models). Branch `v3`.

How to run the campaign over several machines, step by step: `GUIA_CAMPANHA_V3.md` (in Portuguese).

## Protocol (decided 2026-11-25)

All arms: seed 42, Optuna 30 trials x 10 DiffusionDB prompts, then the 200 DrawBench prompts; the
unmodified prompt never counts as the best. Spec: `configs/campaign/drawbench_v3.yaml`
(3 models x 8 optimizers x 3 metrics = 72 units). **The campaign starts from scratch**: the v2
results are not reused, so every run is made with this code and records its machine.

| Arm | Budget per prompt | Tuning |
|---|---|---|
| `sep_cmaes`, `snes`, `cosyne`, `ga`, `zero_order` | 240 evaluations (241 for zero-order) | own study |
| `adamw` (compute-matched baseline) | SD 1.5: 80 steps, checkpointing on (1 step ~ 3 forwards). SDXL-Turbo, SANA-Sprint: 120 steps, checkpointing off (1 step ~ 2 forwards) | own study, at that budget |
| `adamw240` (new) | 240 steps (as many images as the others, 2-3x their compute); checkpointing as for `adamw` | **own study, at 240 steps** |
| `snes_ext` (new) | fixed: 90 generations (1440 evaluations) on SD 1.5, 45 (720) on SDXL-Turbo, 55 (880) on SANA-Sprint | **none**: the parameters tuned for `snes` |

Budgets follow the theoretical cost (forward-equivalents). Wall-clock times are reported too, so
every unit runs on the same GPU model (RTX A6000), one unit per GPU.

`snes_ext` has the seed and parameters of `snes`, so its first 15 generations are the `snes` run
(checked: identical evaluations in the smoke tests). Its budget covers the two points at which it
is compared with `adamw240`, both read from the same run: the theoretical one (720 evaluations on
SD 1.5, 480 on the others) and the measured one (the generations done in the time `adamw240`
took). Using parameters tuned for 240 evaluations on a longer run is conservative for SNES; say so
in the paper. If a budget turns out short, it can be raised and the runs resume from their
checkpoints (see the guide).

## Code changes

1. **A non-finite gradient no longer kills a batch** (`eigo/experiment/runner.py`,
   `eigo/optimizers/adamw.py`). In v2, `AdamW.step` raised `FloatingPointError` and the whole
   `eigo batch` exited: this is how `sd15__adamw__clipscore` (after 131 prompts) and
   `sd15__adamw__imagereward` (after 186) failed. Now the evaluation whose update failed is recorded
   (it was rendered and scored), the run of that prompt ends with the best found so far and
   `stop_reason: non_finite_gradient`, and the batch goes on. The parameter and Adam's moments are
   left untouched.
2. **Early stops are reported** (`eigo/reporting/report.py`): `stop_reason` column in `per_run.csv`,
   `stop_reasons` counts in `aggregate.json`, and a line in `report.md` when runs stopped before
   their budget. The paper should give the count per AdamW unit.
3. **Derived units in the campaign** (`scripts/campaign.py`): an optimizer entry may set
   `tune_from: <optimizer>` (no study; reuse that unit's tuned parameters) and, optionally,
   `match_time_of: <optimizer>` (budget from measured times, see `time_matched_budget`; not used
   by the v3 spec). A derived unit runs after the units it depends on; a worker waits while they
   are running or still in its own list, and otherwise leaves it for a later run.
4. **Several machines** (`scripts/campaign.py`, `eigo/experiment/runner.py`, reports):
   - `plan` spreads the units so that all GPUs finish together: groups of units tied by
     derivations go to one host (separate filesystems), hosts are balanced by their number of
     GPUs, then slots within a host. It leaves out finished units, takes `--pin 'GLOB=HOST'`, and
     prints days per GPU slot (`cost_unit_days`; the costs in the spec are the measured ones).
   - `gpu_name: RTX A6000` in the spec: a worker refuses a GPU of another model (`--any-gpu`
     overrides), because wall-clock times are reported and only compare on equal hardware.
   - Every `summary.json` records the machine (host, GPU model and memory); `per_run.csv` has
     `host` and `gpu`, `aggregate.json` has `machines`, and `report.md` warns when a batch mixes
     GPU models.
5. `configs/campaign/` is now tracked, except `plan*.yaml` (`.gitignore`). `drawbench.yaml` is the
   v2 spec as it was on 2026-11-25; `drawbench_v3.yaml` is the campaign to run.
6. Tests: `tests/test_nonfinite_gradient.py`, `tests/test_campaign.py`.
7. Version 3.0.0.

## What v3 keeps, on purpose

- **Scores are computed on the float image tensor**, by the same code for every optimiser
  (`Evaluator` -> `ObjectiveSuite`). Images are written as PNG for inspection only and never read
  back. There is no JPEG anywhere. `best.png` is the image that was scored, saved before the update.
- **Half precision is unchanged**: SD backends and scorers in `float16`, SANA-Sprint in `bfloat16`.
  In the finished v2 AdamW runs on SD 1.5 the gradient norm was never zero or NaN (median 0.08 for
  HPSv2, 5 for ImageReward, 30 for CLIPScore), with rare spikes up to 2e5; the two batch failures
  are consistent with such a spike overflowing in `float16`. So v3 handles the failure instead of
  changing the numerics. If the count of `non_finite_gradient` stops turns out to be more than a
  handful, the next step is loss scaling (as `torch.amp.GradScaler` does) or `float32` scorers
  (`objectives.dtype`), for every optimiser.
- Reward-model preprocessing is done in torch (bicubic, antialias), not with the reference PIL
  pipelines, so absolute scores can differ slightly from published values. It is the same for all
  methods. If reference values are wanted in the paper, re-score the final `best.png` files.

## What was checked (2026-11-25, crai04, RTX A6000)

- 140 tests pass on CPU with the toy backend (`python -m pytest -q`).
- Smoke tests on GPU, all eight arms, 2 trials and 2 prompts: SDXL-Turbo and SANA-Sprint, no
  failure. Per prompt: gradient-free arms 51-63 s (SDXL-Turbo) and 91-111 s (SANA-Sprint) for 240
  evaluations; AdamW 0.64 and 1.24 s per step without checkpointing. AdamW on SANA-Sprint
  reached 41.6 GB of the 48 GB.
- The non-finite gradient on real data: the two AdamW batches that failed in v2 were resumed on a
  copy of the v2 results; the prompt ended with `non_finite_gradient` (after 10 and 37 of its 80
  steps) and the batch went on.
- Not exercised with v3: a full SD 1.5 unit (its code path is the v2 one, which ran for days).

## Cost (measured timings)

About 120 GPU-days in all: SD 1.5 about 97, SANA-Sprint 15, SDXL-Turbo 8. The longest unit is
`adamw240` on SD 1.5 (about 11 days), which bounds the campaign from below. With 3 GPUs per
machine: about 40 days on one machine, 20 on two, 13 on three, 11 on four.

## Things to know

- A prompt that stops with `non_finite_gradient` loses the rest of its budget (in the two real
  cases, 70 and 43 of 80 steps). In v2 on SD 1.5 it happened once in the first 132 prompts of the
  CLIPScore batch, once in the first 187 of ImageReward and never in the 200 of HPSv2: a small
  effect on a mean over 200 prompts, but a handicap for AdamW. Report the counts.
- The three AdamW studies of v2 on SD 1.5 picked the same trial number (12), and CLIPScore and
  ImageReward got identical parameters. This is the TPE sampler with the same seed proposing the
  same point when the earlier trials rank the same way; it is not a shared study.
- One seed fixes the initial noise and the optimiser's random stream for all prompts
  (`evaluation.test_seeds` can score the result on other noise seeds at little cost).
- CoSyNE with Cauchy mutation produces some candidates with a non-finite score (24 warnings in
  the SDXL-Turbo smoke test); they are treated as the worst value. Already so in v2.
