#!/usr/bin/env python
"""Run a tuning + evaluation campaign (configs/campaign/*.yaml) over several GPUs and hosts.

A campaign is a grid of *units* ``<model>__<optimizer>__<metric>``. Each unit runs, on one GPU:
  1. tune  : ``eigo tune`` (Optuna study on the tuning prompts)
  2. batch : ``eigo batch`` on the evaluation dataset with the best trial's parameters
Both stages resume when re-run, and a finished stage is never re-run (``state/`` markers).

Subcommands
-----------
  generate  write every unit's tune/batch configs (validated) to <output_dir>/configs/
  plan      split the units over a list of host GPUs, balanced by estimated cost -> plan.yaml
  worker    run units on this host's GPUs (one process per GPU slot)
  status    progress of every unit (trials done, prompts done, who is running it)

Two ways to distribute the work
-------------------------------
* Shared filesystem (every host sees the same <output_dir>, e.g. NFS): no plan needed. Start a
  worker per host; slots claim units one at a time (atomic mkdir in <output_dir>/claims/), costliest
  first, until nothing is left. Hosts can join or leave at any time.

      python scripts/campaign.py worker --gpus 0,1,2          # on every host

* Separate filesystems: make a static plan, copy the repo (or just plan.yaml) to every host, run the
  host's share, then rsync <output_dir> back (units write to disjoint directories, so it merges).

      python scripts/campaign.py plan --workers crai04:0,1,2 otherhost:0,1@2.0 -o plan.yaml
      python scripts/campaign.py worker --plan plan.yaml --host otherhost   # on otherhost
      rsync -a otherhost:eigo_v2/runs/drawbench_campaign/ runs/drawbench_campaign/

  ``@2.0`` marks a GPU twice as fast as the reference. A GPU listed twice (``0,0``) runs two units at
  once on it. A host may still use claims with a plan, so re-planning never double-runs a unit locally.

Useful options (before the subcommand): ``--only 'sdxl_turbo__*,*__hpsv2'`` (globs), ``--stage tune`` (tune everything
first), ``--smoke`` (tiny trials/prompts into <output_dir>_smoke), ``--dry-run``, ``--retry-failed``.
Stop with Ctrl-C (or kill the worker): running units are terminated and their claims released; a
re-run resumes them from their checkpoints. Logs: <output_dir>/logs/<unit>.log.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "configs" / "campaign" / "drawbench.yaml"
SEP = "__"


# --------------------------------------------------------------------------- spec
def load_spec(path: Path, smoke: bool = False) -> Dict:
    spec = yaml.safe_load(Path(path).read_text())
    out = Path(spec["output_dir"])
    if smoke:
        s = spec.get("smoke", {})
        spec["tuning"]["n_trials"] = s.get("tuning", {}).get("n_trials", 2)
        spec["tuning"]["dataset"]["limit"] = s.get("tuning", {}).get("dataset_limit", 2)
        spec["evaluation_dataset"]["limit"] = s.get("evaluation_limit", 2)
        out = out.with_name(out.name + "_smoke")
    spec["_out"] = out if out.is_absolute() else ROOT / out
    return spec


def all_units(spec: Dict) -> List[str]:
    return [SEP.join((m, o, g)) for m in spec["models"] for o in spec["optimizers"] for g in spec["metrics"]]


def unit_cost(spec: Dict, unit: str) -> float:
    m, o, _ = unit.split(SEP)
    return float(spec["models"][m].get("cost", 1.0)) * float(spec["optimizers"][o].get("cost", 1.0))


def select_units(spec: Dict, only: Optional[List[str]]) -> List[str]:
    units = all_units(spec)
    if only:
        units = [u for u in units if any(fnmatch.fnmatch(u, pat) for pat in only)]
        if not units:
            raise SystemExit(f"--only {only} matches no unit")
    return sorted(units, key=lambda u: (-unit_cost(spec, u), u))  # costliest first (LPT)


def _merge(a: Dict, b: Dict) -> Dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _objectives(spec: Dict, guide: str, cross: bool) -> Dict:
    items = [{**spec["metrics"][guide], "name": guide, "weight": 1.0}]
    if cross:
        items += [{**it, "name": n, "weight": 0.0} for n, it in spec["metrics"].items() if n != guide]
        items += [{**it, "name": n, "weight": 0.0} for n, it in spec.get("independent_metrics", {}).items()]
    return {"normalization": spec.get("normalization", "zscore"), "items": items}


def build_configs(spec: Dict, unit: str) -> Tuple[Dict, Dict]:
    """(tune config, batch config without the tuned parameters) as plain dicts."""
    m, o, g = unit.split(SEP)
    model, out = spec["models"][m], spec["_out"]
    # per-model optimizer overrides (models.<m>.optimizer_overrides.<o>), e.g. a different budget
    opt = _merge(spec["optimizers"][o], model.get("optimizer_overrides", {}).get(o, {}))
    common = spec.get("common", {})
    base = {
        "experiment": _merge(common.get("experiment", {}), {"name": unit}),
        "backend": _merge(model["backend"], opt.get("backend", {})),
        "search_space": copy.deepcopy(model.get("search_space", {})),
        "optimizer": {"name": opt["name"], "seed": int(spec["seed"]), "params": copy.deepcopy(opt.get("params", {}))},
        "evaluation": copy.deepcopy(common.get("evaluation", {"seeds": [int(spec["seed"])]})),
        "budget": {"max_evaluations": int(opt["max_evaluations"])},
        "dataset": copy.deepcopy(spec["evaluation_dataset"]),
    }
    t = spec["tuning"]
    tune = _merge(base, {
        "experiment": {"output_dir": str(out / "tuning")},
        "objectives": _objectives(spec, g, bool(t.get("cross_evaluate", False))),
        "tuning": {"study_name": unit, "n_trials": int(t["n_trials"]), "metric": t.get("metric", "improvement"),
                   "sampler": t.get("sampler", "tpe"), "sampler_seed": int(spec["seed"]),
                   "pruner": t.get("pruner", "median"), "dataset": copy.deepcopy(t["dataset"]),
                   "search_space": copy.deepcopy(opt["search_space"])},
    })
    tune["objectives"] = _objectives(spec, g, bool(t.get("cross_evaluate", False)))
    batch = _merge(base, {"experiment": {"output_dir": str(out / "drawbench")}})
    batch["objectives"] = _objectives(spec, g, True)
    return tune, batch


class Paths:
    def __init__(self, spec: Dict, unit: str):
        out = spec["_out"]
        self.unit = unit
        self.cfg_dir = out / "configs" / unit
        self.tune_cfg = self.cfg_dir / "tune.yaml"
        self.batch_cfg = self.cfg_dir / "batch.yaml"
        self.batch_tuned_cfg = self.cfg_dir / "batch_tuned.yaml"
        self.tune_dir = out / "tuning" / unit
        self.batch_dir = out / "drawbench" / unit
        self.log = out / "logs" / f"{unit}.log"
        self.state = out / "state"
        self.claim = out / "claims" / unit

    def marker(self, stage: str) -> Path:
        return self.state / f"{self.unit}.{stage}"


def write_configs(spec: Dict, unit: str, validate: bool = True) -> Paths:
    p = Paths(spec, unit)
    tune, batch = build_configs(spec, unit)
    if validate:  # strict keys / values, as eigo will see them
        from eigo.config import config_from_dict
        config_from_dict(tune), config_from_dict(batch)
    p.cfg_dir.mkdir(parents=True, exist_ok=True)
    for path, data in ((p.tune_cfg, tune), (p.batch_cfg, batch)):
        text = yaml.safe_dump(data, sort_keys=False)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    return p


def tuned_batch_config(p: Paths) -> Path:
    from eigo.config import config_from_dict, set_by_path

    best = json.loads((p.tune_dir / "best.json").read_text())
    data = yaml.safe_load(p.batch_cfg.read_text())
    for path, value in best["params"].items():
        set_by_path(data, path, value)
    cfg = config_from_dict(data)
    text = cfg.to_yaml()
    header = f"# {p.unit}: tuned parameters from trial {best['trial']} ({best['metric']} = {best['value']:.6g})\n"
    if not p.batch_tuned_cfg.exists() or p.batch_tuned_cfg.read_text() != header + text:
        p.batch_tuned_cfg.write_text(header + text)
    return p.batch_tuned_cfg


# --------------------------------------------------------------------------- claims
class Claims:
    """Atomic per-unit claims (mkdir) with a heartbeat, safe on a shared filesystem."""

    def __init__(self, stale_after_s: float):
        self.stale_after_s = stale_after_s

    def acquire(self, p: Paths, owner: str, _retry: bool = True) -> bool:
        p.claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            p.claim.mkdir()
        except FileExistsError:
            hb = p.claim / "heartbeat"
            try:
                age = time.time() - (hb.stat().st_mtime if hb.exists() else p.claim.stat().st_mtime)
            except FileNotFoundError:
                age = float("inf")  # released meanwhile
            if age < self.stale_after_s or not _retry:
                return False
            stale = p.claim.with_name(f"{p.unit}.stale-{uuid.uuid4().hex[:8]}")
            try:
                os.rename(p.claim, stale)  # only one taker wins the rename
            except OSError:
                return False
            shutil.rmtree(stale, ignore_errors=True)
            print(f"[campaign] took over stale claim of {p.unit} (no heartbeat for {age / 60:.0f} min)", flush=True)
            return self.acquire(p, owner, _retry=False)
        (p.claim / "owner").write_text(owner + "\n")
        (p.claim / "heartbeat").touch()
        return True

    @staticmethod
    def owner(p: Paths) -> Optional[str]:
        try:
            return (p.claim / "owner").read_text().strip()
        except OSError:
            return None

    @staticmethod
    def beat(p: Paths) -> None:
        try:
            (p.claim / "heartbeat").touch()
        except OSError:
            pass

    @staticmethod
    def release(p: Paths) -> None:
        shutil.rmtree(p.claim, ignore_errors=True)


# --------------------------------------------------------------------------- worker
class Stop(Exception):
    pass


class Worker:
    def __init__(self, spec: Dict, args):
        self.spec, self.args = spec, args
        self.claims = Claims(args.stale_minutes * 60)
        self.stop = threading.Event()
        self.procs: Dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()
        self.host = args.host or socket.gethostname().split(".")[0]

    def log(self, slot: str, msg: str) -> None:
        print(f"[campaign {time.strftime('%H:%M:%S')}] [{slot}] {msg}", flush=True)

    def _run(self, slot: str, gpu: str, cmd: List[str], p: Paths) -> int:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
        p.log.parent.mkdir(parents=True, exist_ok=True)
        with open(p.log, "a") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {self.host} GPU {gpu}: {' '.join(cmd)}\n")
            f.flush()
            with self.lock:
                if self.stop.is_set():
                    raise Stop
                proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
                                        start_new_session=True)  # Ctrl-C is handled here, not by eigo
                self.procs[slot] = proc
            try:
                while proc.poll() is None:
                    Claims.beat(p)
                    if self.stop.wait(30):
                        break
                if self.stop.is_set() and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(60)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    raise Stop
                return proc.returncode
            finally:
                with self.lock:
                    self.procs.pop(slot, None)

    def run_unit(self, slot: str, gpu: str, unit: str) -> None:
        p = write_configs(self.spec, unit)
        py = [sys.executable, "-m", "eigo"]
        stages = ("tune", "batch") if self.args.stage == "all" else (self.args.stage,)
        if "tune" in stages and not p.marker("tune.done").exists():
            self.log(slot, f"{unit}: tuning ({self.spec['tuning']['n_trials']} trials)")
            t0 = time.time()
            rc = self._run(slot, gpu, py + ["tune", "-c", str(p.tune_cfg), "-o", str(p.tune_dir)], p)
            if rc != 0 or not (p.tune_dir / "best.json").exists():
                raise RuntimeError(f"tune exited with {rc} (see {p.log})")
            if self.spec["tuning"].get("delete_checkpoints", False):
                for ck in (p.tune_dir / "trials").glob("*/*/checkpoint.pt"):
                    ck.unlink(missing_ok=True)
            p.marker("tune.done").write_text(f"{self.host} gpu {gpu} {time.time() - t0:.0f}s\n")
        if "batch" in stages and not p.marker("batch.done").exists():
            if not p.marker("tune.done").exists():
                self.log(slot, f"{unit}: not tuned yet, skipping batch")
                return
            cfg = tuned_batch_config(p)
            self.log(slot, f"{unit}: batch on {self.spec['evaluation_dataset']['name']}")
            t0 = time.time()
            rc = self._run(slot, gpu, py + ["batch", "-c", str(cfg), "-o", str(p.batch_dir)], p)
            if rc != 0:
                raise RuntimeError(f"batch exited with {rc} (see {p.log})")
            p.marker("batch.done").write_text(f"{self.host} gpu {gpu} {time.time() - t0:.0f}s\n")
        self.log(slot, f"{unit}: done")

    def finished(self, p: Paths) -> bool:
        need = ("tune", "batch") if self.args.stage == "all" else (self.args.stage,)
        return all(p.marker(f"{s}.done").exists() for s in need)

    def slot_loop(self, slot: str, gpu: str, units: List[str]) -> None:
        owner = f"{self.host} gpu {gpu} slot {slot} pid {os.getpid()}"
        for unit in units:
            if self.stop.is_set():
                return
            p = Paths(self.spec, unit)
            if self.finished(p) or (p.marker("failed").exists() and not self.args.retry_failed):
                continue
            if not self.claims.acquire(p, owner):
                continue
            try:
                p.marker("failed").unlink(missing_ok=True)
                self.run_unit(slot, gpu, unit)
            except Stop:
                self.log(slot, f"{unit}: interrupted (resumes on the next run)")
                return
            except Exception as e:  # keep the slot alive for the other units
                self.log(slot, f"{unit}: FAILED: {e}")
                p.state.mkdir(parents=True, exist_ok=True)
                p.marker("failed").write_text(f"{owner}\n{e}\n")
            finally:
                Claims.release(p)
        self.log(slot, "no more units")

    def run(self, slots: List[Tuple[str, str, List[str]]]) -> None:
        (self.spec["_out"] / "state").mkdir(parents=True, exist_ok=True)
        if self.args.dry_run:
            for slot, gpu, units in slots:
                todo = [u for u in units if not self.finished(Paths(self.spec, u))]
                print(f"[{slot}] GPU {gpu}: {len(todo)} unit(s): {', '.join(todo) or '-'}")
            return

        def handler(signum, _frame):
            if not self.stop.is_set():
                print(f"\n[campaign] signal {signum}: stopping units and releasing claims...", flush=True)
            self.stop.set()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)
        threads = [threading.Thread(target=self.slot_loop, args=s, daemon=True) for s in slots]
        for t in threads:
            t.start()
            time.sleep(2)  # stagger model loading / dataset downloads
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(1.0)
        print("[campaign] worker finished", flush=True)


# --------------------------------------------------------------------------- plan
def parse_workers(specs: List[str]) -> List[Tuple[str, str, float]]:
    """['host:0,1@2.0', ...] -> [(host, gpu, speed), ...]"""
    out = []
    for s in specs:
        host, _, rest = s.partition(":")
        gpus, _, speed = rest.partition("@")
        if not host or not gpus:
            raise SystemExit(f"bad worker '{s}': expected host:gpu[,gpu...][@speed]")
        out += [(host, g.strip(), float(speed or 1.0)) for g in gpus.split(",")]
    return out


def make_plan(spec: Dict, workers: List[Tuple[str, str, float]], units: List[str]) -> Dict:
    loads = [0.0] * len(workers)
    assigned: List[List[str]] = [[] for _ in workers]
    for u in units:  # LPT: costliest unit to the slot that would finish it first
        i = min(range(len(workers)), key=lambda k: (loads[k] + unit_cost(spec, u) / workers[k][2], k))
        loads[i] += unit_cost(spec, u) / workers[i][2]
        assigned[i].append(u)
    return {"spec": spec["name"], "slots": [
        {"host": h, "gpu": g, "speed": s, "est_load": round(loads[i], 3), "units": assigned[i]}
        for i, (h, g, s) in enumerate(workers)]}


# --------------------------------------------------------------------------- status
def study_counts(db: Path) -> Dict[str, int]:
    if not db.exists():
        return {}
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        rows = con.execute("SELECT state, COUNT(*) FROM trials GROUP BY state").fetchall()
        con.close()
        return {str(s): int(n) for s, n in rows}
    except sqlite3.Error:
        return {}


def unit_status(spec: Dict, unit: str) -> Dict:
    p = Paths(spec, unit)
    c = study_counts(p.tune_dir / "study.db")
    trials = c.get("COMPLETE", 0) + c.get("PRUNED", 0)
    n_prompts = None
    if (p.batch_dir / "prompts.json").exists():
        n_prompts = len(json.loads((p.batch_dir / "prompts.json").read_text()))
    done_prompts = len(list((p.batch_dir / "prompts").glob("*/summary.json"))) if p.batch_dir.exists() else 0
    if p.marker("batch.done").exists():
        state = "done"
    elif p.marker("failed").exists():
        state = "FAILED"
    elif Claims.owner(p):
        state = "running"
    elif p.marker("tune.done").exists():
        state = "tuned"
    else:
        state = "pending"
    return {"unit": unit, "state": state, "trials": trials, "n_trials": spec["tuning"]["n_trials"],
            "prompts": done_prompts, "n_prompts": n_prompts, "owner": Claims.owner(p) or ""}


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=str(DEFAULT_SPEC), help="campaign YAML (default: %(default)s)")
    ap.add_argument("--smoke", action="store_true", help="tiny trials/prompt counts, into <output_dir>_smoke")
    ap.add_argument("--only", metavar="GLOB[,GLOB...]",
                    help="comma-separated unit filter, e.g. 'sd15__*,*__hpsv2'")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("generate", help="write and validate every unit's configs")

    p = sub.add_parser("plan", help="static assignment of units to host GPUs")
    p.add_argument("--workers", nargs="+", required=True, metavar="HOST:GPUS[@SPEED]")
    p.add_argument("-o", "--out", default="plan.yaml")

    p = sub.add_parser("worker", help="run units on this host's GPUs")
    p.add_argument("--gpus", help="GPU slots on this host, e.g. 0,1,2 (dynamic mode: claim any unit)")
    p.add_argument("--plan", help="plan.yaml from `plan` (static mode: run this host's share)")
    p.add_argument("--host", help="host name in the plan (default: this machine's hostname)")
    p.add_argument("--stage", choices=["all", "tune", "batch"], default="all")
    p.add_argument("--stale-minutes", type=float, default=20.0,
                   help="a claim without heartbeat for this long is taken over (default %(default)s)")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--dry-run", action="store_true")

    sub.add_parser("status", help="progress of every unit")

    args = ap.parse_args(argv)
    spec = load_spec(Path(args.spec), smoke=args.smoke)
    units = select_units(spec, args.only.split(",") if args.only else None)

    if args.cmd == "generate":
        for u in units:
            write_configs(spec, u)
        print(f"{len(units)} units -> {spec['_out'] / 'configs'}")

    elif args.cmd == "plan":
        plan = make_plan(spec, parse_workers(args.workers), units)
        plan["smoke"] = bool(args.smoke)
        Path(args.out).write_text(yaml.safe_dump(plan, sort_keys=False))
        for s in plan["slots"]:
            print(f"{s['host']}:{s['gpu']} (x{s['speed']}) load {s['est_load']:.2f}: {len(s['units'])} units")
        print(f"plan -> {args.out}")

    elif args.cmd == "worker":
        w = Worker(spec, args)
        if args.plan:
            plan = yaml.safe_load(Path(args.plan).read_text())
            if bool(plan.get("smoke")) != bool(args.smoke):
                raise SystemExit("the plan was made with a different --smoke setting")
            mine = [s for s in plan["slots"] if s["host"] == w.host]
            if not mine:
                hosts = sorted({s["host"] for s in plan["slots"]})
                raise SystemExit(f"host '{w.host}' is not in {args.plan} (hosts: {hosts}); pass --host")
            keep = set(units)
            slots = [(f"{w.host}:{s['gpu']}#{i}", str(s["gpu"]), [u for u in s["units"] if u in keep])
                     for i, s in enumerate(mine)]
        elif args.gpus:
            slots = [(f"{w.host}:{g}#{i}", g.strip(), units) for i, g in enumerate(args.gpus.split(","))]
        else:
            raise SystemExit("worker needs --gpus (dynamic) or --plan (static)")
        for u in units:  # validate everything before starting any GPU work
            write_configs(spec, u)
        w.run(slots)

    elif args.cmd == "status":
        rows = [unit_status(spec, u) for u in sorted(units)]
        width = max(len(r["unit"]) for r in rows)
        for r in rows:
            prompts = f"{r['prompts']}/{r['n_prompts']}" if r["n_prompts"] else f"{r['prompts']}/-"
            print(f"{r['unit']:<{width}}  {r['state']:<8} trials {r['trials']:>3}/{r['n_trials']:<3} "
                  f"prompts {prompts:<9} {r['owner']}")
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        print(" | ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + f" | total: {len(rows)}")


if __name__ == "__main__":
    main()
