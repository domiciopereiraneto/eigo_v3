# Launching the v3 campaign

Prepared 2026-11-25. Nothing is running: this file says what is in place and how to start.

## What is ready

- `runs/drawbench_campaign/` holds a copy of everything the v2 campaign computed on crai04
  (14 GB, taken with the v2 worker stopped; `eigo_v2/runs` is untouched). v3 recognises it:

  | unit | state |
  |---|---|
  | `sd15__adamw__hpsv2` | done (200 / 200) |
  | `sd15__adamw__clipscore` | failed at prompt 132: 131 finished, resumes from its checkpoint |
  | `sd15__adamw__imagereward` | failed at prompt 187: 186 finished, resumes from its checkpoint |
  | `sd15__ga__clipscore`, `__hpsv2`, `__imagereward` | tuned; 155, 56 and 71 prompts finished |

- `configs/campaign/plan_v3.yaml` (not tracked: it is host-specific) assigns the 72 units:

  | host | GPU = metric | units, in order | rough length |
  |---|---|---|---|
  | crai04 | 0 clipscore, 1 hpsv2, 2 imagereward | SD 1.5: `adamw` (resume), `ga` (resume), `snes`, `adamw240`, then `snes_ext` | 19-20 days |
  | crai03 | same | SD 1.5: `cosyne`, `sep_cmaes`, `zero_order` (as in the v2 plan), then all eight arms of SDXL-Turbo and of SANA-Sprint | about 14 days |

  The SD 1.5 chain `adamw240` (about 11 days) -> `snes_ext` (about 5.5 days) is the longest
  path, so it starts as early as possible and has a GPU per metric to itself. Every derived
  unit has its two source units on the same host.
- Smoke tests on GPU passed for all eight arms on SDXL-Turbo and on SANA-Sprint (2026-11-25):
  `runs/drawbench_campaign_smoke/` (1.1 GB, can be deleted).

## Start on crai04

```bash
cd ~/eigo_v3
PY=~/miniconda3/envs/eigo_v2/bin/python   # full path: a tmux session does not inherit `conda activate`
export PYTHONPATH=$PWD                    # the env has eigo_v2 installed in editable mode
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --plan configs/campaign/plan_v3.yaml --retry-failed --dry-run
tmux new -d -s campaign_v3 "cd ~/eigo_v3 && PYTHONPATH=$PWD $PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --plan configs/campaign/plan_v3.yaml --retry-failed 2>&1 | tee -a campaign_crai04.log"
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml status
```

The dry run must list, for crai04, 5 units on GPU 0, 4 on GPU 1 and 5 on GPU 2. Stop the worker
with `tmux send-keys -t campaign_v3 C-c` (running units are terminated and resume later).

`--retry-failed` is what resumes the two failed AdamW batches.

## First thing to check (within the first half hour)

The two AdamW batches resume at the prompt whose gradient was non-finite. With v3 that prompt
must end by itself and the batch must go on:

```bash
grep -h "stopping this prompt" runs/drawbench_campaign/logs/sd15__adamw__clipscore.log runs/drawbench_campaign/logs/sd15__adamw__imagereward.log
$PY - <<PY
import json, glob
for u in ("clipscore", "imagereward"):
    r = [json.load(open(f))["stop_reason"] for f in glob.glob(f"runs/drawbench_campaign/drawbench/sd15__adamw__{u}/prompts/*/summary.json")]
    print(u, {k: r.count(k) for k in set(r)})
PY
```

This is the one path of v3 that has only been tested with a toy objective. If a batch exits
again with `FloatingPointError`, stop and look before letting the rest run.

## crai03 (to confirm: not visible from the account that prepared this)

1. Copy this repository there (`rsync -a --exclude runs ~/eigo_v3/ crai03:eigo_v3/`), with
   `configs/campaign/plan_v3.yaml`.
2. Put what the v2 campaign computed there in `eigo_v3/runs/drawbench_campaign/` (copy, with the
   v2 worker stopped). v3 skips what is finished.
3. Check the GPUs have 48 GB: AdamW on SANA-Sprint without checkpointing reached 41.6 GB.
4. Same commands as above; the worker takes the slots of its host name (`--host crai03` if the
   name differs).

If crai03 is not used for the few-step models, add their units to the crai04 slots of
`plan_v3.yaml` after the SD 1.5 ones: crai04 alone then needs about 25 days for its share, and
about 33 with the whole campaign.

## Afterwards

- `status` shows trials and prompts per unit; `runs/drawbench_campaign/logs/<unit>.log` has the detail.
- Each batch writes `report.md`, `per_run.csv` (with `stop_reason`) and `aggregate.json`
  (`stop_reasons`). Report the number of `non_finite_gradient` stops per AdamW unit in the paper.
- `snes_ext` prints the budget it derived and writes it to the header of
  `runs/drawbench_campaign/configs/<unit>/batch_tuned.yaml`.
- Compare arms with `eigo compare` (see the README).
