# eigo v3: what changed from v2

Written 2026-11-25. Base: `eigo_v2` at commit `577cbed` plus its uncommitted working tree of that
day (`scripts/campaign.py` with `optimizer_overrides`, and `configs/campaign/drawbench.yaml` with
AdamW at 120 steps for the few-step models). Branch `v3`.

**Nothing here was run on a GPU.** The test suite passes on CPU with the toy backend. Run the smoke
test below before launching the campaign.

## Protocol (decided 2026-11-25)

All arms: seed 42, Optuna 30 trials x 10 DiffusionDB prompts, then the 200 DrawBench prompts; the
unmodified prompt never counts as the best. Spec: `configs/campaign/drawbench_v3.yaml`
(3 models x 8 optimizers x 3 metrics = 72 units).

| Arm | Budget per prompt | Tuning |
|---|---|---|
| `sep_cmaes`, `snes`, `cosyne`, `ga`, `zero_order` | 240 evaluations (241 for zero-order) | own study |
| `adamw` (compute-matched baseline) | SD 1.5: 80 steps, checkpointing on (1 step ~ 3 forwards). SDXL-Turbo, SANA-Sprint: 120 steps, checkpointing off (1 step ~ 2 forwards) | own study, at that budget |
| `adamw240` (new) | 240 steps (as many images as the others, 2-3x their compute); checkpointing as for `adamw` | **own study, at 240 steps** |
| `snes_ext` (new) | whole generations that fit the mean per-prompt search time of `adamw240` on the same model and metric | **none**: the parameters tuned for `snes` |

`snes_ext` has the seed and parameters of `snes`, so its first 15 generations are the `snes` run and
the long run shows what SNES does with the time AdamW takes for 240 steps. Using the parameters
tuned for 240 evaluations on a longer run is conservative for SNES; say so in the paper.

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
   `tune_from: <optimizer>` (no study; reuse that unit's tuned parameters) and
   `match_time_of: <optimizer>` (budget from measured times, see `time_matched_budget`). A derived
   unit runs after the units it depends on; a worker waits while they are running or still in its
   own list, and otherwise leaves it for a later run. The time-matched budget is computed once and
   written, with the numbers it came from, to the header of
   `runs/<campaign>/configs/<unit>/batch_tuned.yaml`.
4. `configs/campaign/` is now tracked, except `plan*.yaml` (`.gitignore`). `drawbench.yaml` is the
   v2 spec as it was on 2026-11-25; `drawbench_v3.yaml` adds `adamw240` and `snes_ext`.
5. **Several machines** (`scripts/campaign.py`, `eigo/experiment/runner.py`, reports):
   - `plan` leaves out finished units, keeps a derived unit on the host of the units it depends
     on (separate filesystems), takes `--pin 'GLOB=HOST'` for units whose partial results already
     are on a host, and prints days per GPU slot (`cost_unit_days`; the costs in the spec are the
     measured ones).
   - `gpu_name: RTX A6000` in the spec: a worker refuses a GPU of another model (`--any-gpu`
     overrides), because wall-clock times are reported and only compare on equal hardware.
   - Every `summary.json` records the machine (host, GPU model and memory); `per_run.csv` has
     `host` and `gpu`, `aggregate.json` has `machines`, and `report.md` warns when a batch mixes
     GPU models.
6. Tests: `tests/test_nonfinite_gradient.py`, `tests/test_campaign.py`.
7. Version 3.0.0.

How to run the campaign over several machines, step by step: `GUIA_CAMPANHA_V3.md` (in Portuguese).

## What v3 keeps, on purpose

- **Scores are computed on the float image tensor**, by the same code for every optimiser
  (`Evaluator` -> `ObjectiveSuite`). Images are written as PNG for inspection only and never read
  back. There is no JPEG anywhere. `best.png` is the image that was scored, saved before the update.
- **Half precision is unchanged**: SD backends and scorers in `float16`, SANA-Sprint in `bfloat16`.
  In the finished v2 AdamW runs on SD 1.5 the gradient norm was never zero or NaN (median 0.08 for
  HPSv2, 5 for ImageReward, 30 for CLIPScore), with rare spikes up to 2e5; the two batch failures
  are consistent with such a spike overflowing in `float16`. So v3 handles the failure instead of
  changing the numerics, which would invalidate the units already computed. If the count of
  `non_finite_gradient` stops turns out to be more than a handful, the next step is loss scaling
  (as `torch.amp.GradScaler` does) or `float32` scorers (`objectives.dtype`), for every optimiser.
- Reward-model preprocessing is done in torch (bicubic, antialias), not with the reference PIL
  pipelines, so absolute scores can differ slightly from published values. It is the same for all
  methods. If reference values are wanted in the paper, re-score the final `best.png` files.

## Reusing what the v2 campaign already computed

No default and no existing unit's configuration changed, so the fingerprints are the same and v3
skips whatever is finished. Either point the v3 spec at the v2 results
(`output_dir: /home/posgrad/phd2025/dneto/eigo_v2/runs/drawbench_campaign`) or copy that directory
to `runs/drawbench_campaign` here, **after stopping the v2 worker**. Then:

```bash
python scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml status
python scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --gpus 0,1,2 --retry-failed
```

`--retry-failed` resumes the two failed AdamW batches from their checkpoints: the prompt that
failed now stops with `non_finite_gradient` and the remaining prompts run.

## Smoke test (do this first, on a free GPU)

```bash
python -m pytest -q
python scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml --smoke --only 'sdxl_turbo__*__clipscore' worker --gpus 0
python scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml --smoke status
```

It writes to `runs/drawbench_campaign_smoke` (2 trials, 2 tuning prompts, 2 DrawBench prompts) and
exercises all eight arms on SDXL-Turbo, including AdamW without checkpointing at 120 and 240
steps and the time-matched budget of `snes_ext`. Check in the log that `snes_ext` starts last and
prints its budget, and that `batch_tuned.yaml` of `snes_ext` has the parameters of `snes`.

Not validated without a GPU: memory of AdamW without checkpointing on SDXL-Turbo and SANA-Sprint
at 240 steps; the non-finite-gradient path with the real models (tested with a toy objective whose
gradient is NaN); the time-matched budget with real timings.

## Cost of the two new arms on SD 1.5 (from the v2 campaign on crai04)

AdamW at 80 steps took about 40 h to tune and 43 h for the 200 prompts (about 11 s per step). At
240 steps that is roughly 5 days of tuning and 5 days of batch per metric and GPU; `snes_ext` is
one batch of about the same length (no tuning). On the few-step models both are hours to a couple
of days.

## Things to know

- Timings are wall-clock. `time_matched_budget` assumes both source units ran one unit per GPU on
  the same kind of GPU.
- With a static plan over hosts that do not share a filesystem (crai04 / crai03), the host that
  runs a `snes_ext` unit needs the finished `snes` and `adamw240` units of the same model and
  metric: rsync them to it first, then run the worker again. Until then the worker logs the unit
  as "left for a later run" and does nothing with it.
- The three AdamW studies on SD 1.5 picked the same trial number (12), and CLIPScore and
  ImageReward got identical parameters. This is the TPE sampler with the same seed proposing the
  same point when the earlier trials rank the same way; it is not a shared study.
- One seed fixes the initial noise and the optimiser's random stream for all prompts
  (`evaluation.test_seeds` can score the result on other noise seeds at little cost).
