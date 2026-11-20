# eigo v2: inference-time optimisation of prompt embeddings

`eigo` searches over the **prompt embeddings** of a **frozen** text-to-image diffusion model so that
the generated image maximises one or several learned image-quality / alignment scores.
The initial noise is fixed (per seed), so the only thing that changes between candidates is the
conditioning.

| | |
|---|---|
| Backends | SD 1.x / 2.x (`sd`), SDXL / SDXL-Turbo (`sdxl`), Sana-Sprint (`sana_sprint`) |
| Search space | prompt embeddings: direct, token subset, or random subspace |
| Optimisers | CMA-ES (`cmaes`), sep-CMA-ES (`sep_cmaes`), SNES (`snes`), CoSyNE (`cosyne`), GA (`ga`), zero-order search (`zero_order`), random sampling (`random`), AdamW (`adamw`) |
| Objectives | aesthetic (`sac`, `laion_v1`, `laion_v2`), `clipscore`, `imagereward`, `hpsv2`, `pickscore` |
| Combination | normalised weighted sum |
| Tooling | single prompt, Parti Prompts / DrawBench / file batches, Optuna tuning, checkpoint/resume, multi-GPU sharding |
| Reports | avg / min / max / std per objective, evolution charts, execution-time breakdown, comparisons |

## Install

```bash
conda create -n eigo_v2 python=3.11 -y && conda activate eigo_v2
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
# ImageReward ships BLIP code with stale pins: install without dependencies.
pip install --no-deps image-reward fairscale clip-anytorch && pip install "setuptools<81"
pytest -q            # CPU tests with a toy backend (~40 s)
```

eigo works around ImageReward's import of helpers that newer `transformers` moved
(`apply_chunking_to_forward` and friends), so `transformers` doesn't need downgrading.

## Quick start

```bash
# one prompt
eigo run -c configs/sdxl_turbo_snes.yaml -p "a red fox sitting in fresh snow"

# a dataset (re-run the same command to resume; finished prompts are skipped)
eigo batch -c configs/sd15_sepcma.yaml --dataset parti --limit 50
eigo batch -c configs/sd15_sepcma.yaml --dataset drawbench --categories Colors Counting
eigo batch -c configs/sd15_sepcma.yaml --dataset my_prompts.txt

# several GPUs: one shard per process, then aggregate
for k in 0 1 2; do eigo batch -c cfg.yaml --shard $k/3 --set backend.device=cuda:$k & done; wait
eigo report runs/<experiment_name>

# Optuna study (resumable)
eigo tune -c configs/tune_snes_turbo.yaml

# compare experiments (paired over shared prompts)
eigo compare runs/exp_snes runs/exp_cma runs/exp_random --labels SNES CMA-ES random -o runs/cmp

# any config value can be overridden
eigo run -c cfg.yaml -p "..." --set optimizer.params.sigma0=0.3 --set evaluation.seeds=[0,1,2]
```

Python API:

```python
from eigo import load_config
from eigo.experiment import Context, run_prompt, run_batch
cfg = load_config("configs/sdxl_turbo_snes.yaml", ["budget.max_evaluations=200"])
ctx = Context(cfg)                       # loads generator + scorers once
summary = run_prompt(cfg, "a lighthouse at dusk", "runs/demo", ctx=ctx)
```

## How a run works

1. The backend encodes the prompt: `E0` (e.g. SD: `prompt_embeds` 77×768; SDXL: `prompt_embeds`
   77×2048 + `pooled_prompt_embeds` 1280; Sana-Sprint: Gemma-2 `prompt_embeds` 300×2304 + mask).
2. The search space maps a genotype `x ∈ R^d` to `E(x) = E0 + s · scatter(B x)`; `x = 0` reproduces the
   original image exactly.
3. The baseline (`x = 0`) is evaluated; then the optimiser runs ask/tell generations until the
   budget is reached. Each candidate is rendered from the same per-seed noise and scored; with
   several `evaluation.seeds` the fitness is the mean over seeds.
4. The best candidate's image, genotype and decoded embeddings are saved, then reports are built.

### Search space (`search_space`)

| key | meaning |
|---|---|
| `components` | which tensors to search (default: all the backend exposes) |
| `tokens` | `all`, `active` (non-padding tokens; for Sana the attention mask), or an index list |
| `projection_dim` | search a random orthonormal `d`-dim subspace, scaled by `sqrt(D/d)` so a genotype unit keeps the same per-coordinate magnitude |
| `scale_mode`, `step_scale` | `std`: one genotype unit = `step_scale` × std of the base component (comparable step sizes across backends/components); `absolute`: raw units |
| `bound` | optional box constraint (clip on decode) |

Dimensions: SD1.5 full = 59,136; SDXL = 159,104 (+pooled); Sana `active` ≈ 10 × 2304.
Full CMA-ES needs `d ≤ max_dim` (default 4096), so use `projection_dim` or `sep_cmaes` for raw embeddings.

### Backends (`backend`)

| name | default model | defaults |
|---|---|---|
| `sd` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 25 steps DPM++2M, CFG 7.5, fp16 |
| `sdxl` | `stabilityai/stable-diffusion-xl-base-1.0` | 30 steps Euler, CFG 5.0, fp16 UNet / fp32 VAE |
| `sdxl` + turbo model id | `stabilityai/sdxl-turbo` | 1 step trailing Euler, no CFG, 512 px |
| `sana_sprint` | `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` | 2 steps sCM (1.5708 → 1.3), embedded guidance 4.5, bf16 |

The UNet / transformer loops are re-implemented (not the pipeline `__call__`) so that noise is
seeded per image (independent of batch composition) and the chain is differentiable, with activation
checkpointing per denoiser call and on the VAE decode. Only deterministic schedulers are allowed
(`ddim`, `euler`, `dpmpp_2m`, `pndm`, `heun`). Sana-Sprint's intermediate re-noising is also seeded.
With `x = 0`, the outputs match the diffusers pipelines up to fp16/bf16 noise (mean |Δpixel| ≈ 0.001–0.005).
fp16/bf16 GPU kernels depend on the batch shape, so by default (`pad_batches: true`) every chunk is
padded to `batch_size`. A genotype then renders bit-identically however many candidates share
its batch, and re-rendering `best_genotype.npy` reproduces the logged image.

### Optimisers (`optimizer.params`)

All maximise, are seeded (`optimizer.seed`), and checkpoint their full state, including the RNG, so a
resumed run is identical to an uninterrupted one.

| name | parameters (defaults) | notes |
|---|---|---|
| `cmaes` | `sigma0=0.2, popsize=4+3ln d, max_dim=4096, cma_options={}` | pycma, full covariance |
| `sep_cmaes` | `sigma0=0.2, popsize` | diagonal CMA (Ros & Hansen 2008), O(d) |
| `snes` | `sigma0=0.2, popsize, lr_mean=1.0, lr_sigma=(3+ln d)/(5√d), antithetic=false` | Schaul et al. 2011 |
| `cosyne` | `popsize=32, elite_ratio=0.25, tournament_size=2, crossover=one_point, mutation_rate=0.3, mutation_std=0.1, init_std=0.2, permute_prob=1.0, include_x0=false` | Gomez et al. 2008; offspring of the elite + per-coordinate permutation |
| `ga` | `popsize=32, elite=2, tournament_size=3, crossover=uniform\|one_point\|arithmetic\|blend, crossover_prob=0.9, blend_alpha=0.5, mutation_rate=0.1, mutation_std=0.1, init_std=0.2, include_x0=false` | generational, elitist |
| `zero_order` | `step_size=0.1, popsize=8, neighborhood=gaussian\|sphere, accept=improve\|always, step_decay=1.0, min_step=1e-4` | pivot/neighbourhood search (Ma et al. 2025); first generation also evaluates the pivot |
| `random` | `sigma=0.2, popsize=16, distribution=normal\|uniform` | i.i.d. samples around `x0` |
| `adamw` | `lr=0.05, betas=(0.9,0.999), weight_decay=0.0, eps=1e-8, grad_clip=None, init_std=0.0` | backprop through sampler + scorers; weight decay pulls towards the original prompt |

Elitist methods (GA, CoSyNE) never re-evaluate elites. A generation only starts if all its candidates
fit in `budget.max_evaluations` (the baseline is not counted); `max_generations` and `time_limit_s`
are also available.

### Objectives (`objectives.items`)

| type | variant / model | output | default range |
|---|---|---|---|
| `aesthetic` | `sac` (Simulacra, CLIP ViT-B/16; `params.clip`: vit_b_16 / vit_b_32 / vit_l_14), `laion_v1` (linear, ViT-L/14), `laion_v2` (improved MLP, ViT-L/14, default) | ~1–10 rating | [1, 10] |
| `clipscore` | `openai/clip-vit-large-patch14`, `w·max(cos, 0)` with `w=100` (torchmetrics). Hessel et al.: `model_id: openai/clip-vit-base-patch32`, `params: {w: 2.5}` | 0–100 | [0, 50] |
| `imagereward` | ImageReward-v1.0 (BLIP), differentiable `score_gard` | standardised | [-2.5, 2.5] |
| `hpsv2` | `v2.1` (default) or `v2.0`, OpenCLIP ViT-H-14 | cosine | [0, 0.5] |
| `pickscore` | `yuvalkirstain/PickScore_v1` | `logit_scale·cos` | [0, 30] |

All scorers preprocess in torch (antialiased bicubic resize + centre crop + normalise), so they are
differentiable. Scores match the reference PIL pipelines within ~0.06 on the aesthetic scale.

**Combination:** `fitness = Σ wᵢ · nᵢ(sᵢ) / Σ |wᵢ|` with `normalization: range` (`(s−lo)/(hi−lo)`,
per-item `range: [lo, hi]` overrides the defaults above), `zscore` (needs per-item `mean`, `std`), or
`none`. Negative weights minimise. Raw scores are always logged. The default ranges are nominal
spans meant to put the scores on a comparable scale; for a study, calibrate them (or use `zscore`
with statistics from the baseline images of your prompt set).

Each objective can live on its own GPU (`device` per item, or `objectives.device`).

## Outputs

```
runs/<name>/prompts/0007_a_red_fox.../   (one directory per prompt; `eigo run` uses runs/<name>/single/<slug>)
  baseline.png  best.png  comparison.png  images/gen_0012.png ...
  history.csv          per generation: fitness best/mean/std/min/max, best-so-far, per-objective scores, timings, optimiser stats
  evaluations.csv      per candidate: fitness and raw scores
  best_genotype.npy  final_center.npy  best_embeddings.pt (decoded best embeddings + fixed tensors)
  summary.json  report.md  plots/{evolution,objectives,time}.png  checkpoint.pt
runs/<name>/
  per_prompt.csv  metrics.csv  time.csv  aggregate.json  report.md
  plots/{evolution,objectives,baseline_vs_best,time}.png
```

`metrics.csv` has, for the combined fitness and every objective, the average / min / max / std over
prompts of the baseline score, the best score, and the improvement, plus the percentage of prompts
that improved. `time.csv` has the total per prompt, per evaluation, and the generation / scoring /
optimiser split, each with avg / min / max / std.

`eigo compare` writes `comparison.csv`, `report.md` and charts with one line per experiment,
using only the prompts finished in every experiment, so the comparison is paired.

## Checkpoint / resume

* Run: `checkpoint.pt` is written atomically every `experiment.checkpoint_every` generations and at the
  end. Re-running the same command resumes. The config fingerprint (everything except budget, experiment,
  dataset and tuning) must match, so you can **extend the budget** of a finished run and it continues
  exactly as if it had never stopped.
* Batch: finished prompts (same fingerprint and budget) are skipped; interrupted ones resume.
* Tuning: the Optuna study is stored in `study.db`. Crashed trials are detected by heartbeat and
  re-queued with the same parameters, and trial directories are keyed by a parameter hash, so the
  re-queued trial resumes its per-prompt checkpoints. `n_trials` is a total target.

## Tuning (`tuning`)

`search_space` maps dotted config paths to `{type: float|int|categorical, low, high, log, step, choices}`.
It can tune any config value, not only optimiser parameters. `metric`: `improvement` (best − baseline,
default), `best_fitness`, or `auc` (mean best-so-far over the budget, which rewards fast progress).
Samplers: `tpe`, `random`, `cmaes`, `grid`. A median pruner runs at prompt granularity.
Outputs: `trials.csv`, `best.json` (with fANOVA importances), `best_config.yaml` (ready for `eigo batch`),
`tuning_history.png`, `param_importances.png`.

## Extending

Register a class and refer to it by name in the config:

```python
from eigo.registry import OPTIMIZERS
from eigo.optimizers.base import Optimizer

@OPTIMIZERS.register("my_es")
class MyES(Optimizer):
    param_names = ("sigma",)
    def __init__(self, dim, x0=None, seed=0, sigma=0.1, **kw): ...
    def ask(self): ...                 # (n, d) array
    def tell(self, X, fitness): ...; self._track(X, fitness)
```

Backends subclass `eigo.backends.base.DiffusionBackend` (`load`, `encode_prompt`, `_generate_batch`,
`latent_shape`); objectives subclass `eigo.objectives.base.Objective` (`_score(images, prompt) -> (B,)`).

## Layout

```
eigo/
  config.py              typed YAML config, strict keys, dotted overrides, fingerprint
  backends/              base (seeded noise, checkpointing), stable_diffusion (SD, SDXL), sana_sprint
  search/                prompt_embedding (token selection, projection, scaling)
  objectives/            aesthetic, alignment (CLIPScore, PickScore, HPSv2, ImageReward), combined
  optimizers/            cmaes (CMA-ES, sep-CMA-ES), snes, genetic (GA, CoSyNE), search (random, zero-order), adamw
  experiment/            evaluator, runner (checkpointing), datasets, batch, tuning
  reporting/             report (metrics/markdown), plots
configs/                 examples for every backend + a tuning study
tests/                   CPU tests with a toy backend
```
