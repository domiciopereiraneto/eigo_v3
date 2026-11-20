"""Command line interface.

    eigo run     -c cfg.yaml --prompt "a red fox in snow"     single prompt
    eigo batch   -c cfg.yaml --dataset parti --limit 50        prompt dataset
    eigo tune    -c cfg.yaml                                   Optuna study
    eigo report  <run_or_batch_dir>                            (re)build reports
    eigo compare <batch_dir> <batch_dir> ... --labels a b      compare experiments
    eigo list                                                  registered components

All commands accept ``--set dotted.key=value`` overrides (YAML-parsed values).
Re-running the same command resumes from checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .utils import slugify


def _common(p):
    p.add_argument("-c", "--config", help="YAML config file")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set optimizer.params.sigma0=0.3 (repeatable)")
    p.add_argument("-o", "--out", help="output directory (default derived from experiment.output_dir/name)")


def _cfg(args):
    return load_config(args.config, args.overrides)


def cmd_run(args):
    from .experiment import run_prompt

    cfg = _cfg(args)
    out = Path(args.out) if args.out else Path(cfg.experiment.output_dir) / cfg.experiment.name / "single" / slugify(args.prompt)
    s = run_prompt(cfg, args.prompt, out)
    print(f"best fitness {s['best']['fitness']:.4f} (baseline {s['baseline']['fitness']:.4f}) -> {out}")


def cmd_batch(args):
    from .experiment import run_batch

    cfg = _cfg(args)
    if args.dataset:
        if Path(args.dataset).exists():
            cfg.dataset.name, cfg.dataset.path = "file", args.dataset
        else:
            cfg.dataset.name = args.dataset
    if args.limit is not None:
        cfg.dataset.limit = args.limit
    if args.categories:
        cfg.dataset.categories = args.categories
    shard = None
    if args.shard:
        k, n = (int(v) for v in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit("--shard must be k/n with 0 <= k < n")
        shard = (k, n)
    out = Path(args.out) if args.out else Path(cfg.experiment.output_dir) / cfg.experiment.name
    run_batch(cfg, out, shard=shard, report=shard is None)
    if shard is not None:
        print(f"shard {args.shard} done; after all shards finish run: eigo report {out}")


def cmd_tune(args):
    from .experiment import run_tuning

    cfg = _cfg(args)
    if args.n_trials is not None:
        cfg.tuning.n_trials = args.n_trials
    out = Path(args.out) if args.out else (Path(cfg.experiment.output_dir) / cfg.experiment.name / "tuning"
                                           / cfg.tuning.study_name)
    run_tuning(cfg, out)


def cmd_report(args):
    from .reporting import report_batch, report_run

    d = Path(args.dir)
    if (d / "summary.json").exists():
        report_run(d)
        print(f"run report -> {d / 'report.md'}")
    elif (d / "prompts").exists():
        report_batch(d)
    else:
        raise SystemExit(f"{d} is neither a run directory (summary.json) nor a batch directory (prompts/)")


def cmd_compare(args):
    from .reporting import compare_batches

    out = Path(args.out or "comparison")
    table = compare_batches(args.dirs, out, args.labels, match=args.match)
    cols = [c for c in table.columns if c in ("fitness_matched_best_mean", "fitness_matched_best_ci95_low",
                                              "fitness_matched_best_ci95_high", "nfe_equiv_per_eval",
                                              "time_per_prompt_mean_s")]
    print(table[cols].to_string())


def cmd_list(args):
    from . import backends, objectives, optimizers  # noqa: F401
    from .registry import BACKENDS, OBJECTIVES, OPTIMIZERS

    for reg in (BACKENDS, OPTIMIZERS, OBJECTIVES):
        print(f"{reg.kind}s: {', '.join(reg.names())}")
    print("datasets: parti, drawbench, diffusiondb, file (.txt/.csv/.tsv/.jsonl/.json)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eigo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="optimise a single prompt")
    _common(p)
    p.add_argument("-p", "--prompt", required=True)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("batch", help="optimise every prompt of a dataset")
    _common(p)
    p.add_argument("--dataset", help="parti | drawbench | diffusiondb | path to a prompt file")
    p.add_argument("--limit", type=int)
    p.add_argument("--categories", nargs="+")
    p.add_argument("--shard", help="k/n: process prompts with index %% n == k (for multi-GPU)")
    p.set_defaults(fn=cmd_batch)

    p = sub.add_parser("tune", help="Optuna study over config parameters")
    _common(p)
    p.add_argument("--n-trials", type=int)
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("report", help="(re)build the report of a run or batch directory")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("compare", help="compare several batch directories")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("-o", "--out")
    p.add_argument("--match", choices=["evaluations", "nfe"], default="evaluations",
                   help="common budget for the comparison: evaluation count (default) or NFE-equivalents")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("list", help="list available backends / optimisers / objectives")
    p.set_defaults(fn=cmd_list)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
