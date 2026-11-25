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
      rsync -a otherhost:eigo_v3/runs/drawbench_campaign/ runs/drawbench_campaign/

  ``plan`` leaves out the units already finished in this copy of <output_dir>, keeps a derived unit on
  the host of the units it depends on, and takes ``--pin 'GLOB=HOST'`` for units that must stay on a
  host (their partial results are there). With ``cost_unit_days`` in the spec it prints days per slot.

  ``@2.0`` marks a GPU twice as fast as the reference. A GPU listed twice (``0,0``) runs two units at
  once on it. A host may still use claims with a plan, so re-planning never double-runs a unit locally.

Derived units
-------------
An optimizer entry of the spec may reuse another unit instead of running its own study:

  tune_from: <optimizer key>      no ``tune`` stage: the batch uses the tuned parameters of
                                  ``<model>__<that optimizer>__<metric>``
  match_time_of: <optimizer key>  (needs ``tune_from``) the batch budget is not ``max_evaluations`` but the whole
                                  generations that fit, on average, in the measured per-prompt search time of
                                  ``<model>__<that optimizer>__<metric>`` (see ``time_matched_budget``)

e.g. ``snes_ext: {name: snes, tune_from: snes, match_time_of: adamw240}``: SNES with the parameters tuned at the
standard budget, run for as long as AdamW with 240 steps takes. A derived unit starts once the units it depends on
are finished; a worker waits for them while they are running (or still to come in its own list) and otherwise leaves
the derived unit for a later run. Its budget is computed once and then kept (``configs/<unit>/batch_tuned.yaml``).

Useful options (before the subcommand): ``--only 'sdxl_turbo__*,*__hpsv2'`` (globs), ``--stage tune`` (tune everything
first), ``--smoke`` (tiny trials/prompts into <output_dir>_smoke), ``--dry-run``, ``--retry-failed``.
If the spec has ``gpu_name`` (e.g. "RTX A6000"), a worker refuses GPUs of another model, because the
campaign reports wall-clock times; ``--any-gpu`` overrides it.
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


def unit_opt(spec: Dict, unit: str) -> Dict:
    """Optimizer entry of a unit, with the model's overrides (models.<m>.optimizer_overrides.<o>) merged in."""
    m, o, _ = unit.split(SEP)
    return _merge(spec["optimizers"][o], spec["models"][m].get("optimizer_overrides", {}).get(o, {}))


def unit_cost(spec: Dict, unit: str) -> float:
    m, _, _ = unit.split(SEP)
    return float(spec["models"][m].get("cost", 1.0)) * float(unit_opt(spec, unit).get("cost", 1.0))


def unit_deps(spec: Dict, unit: str) -> Dict[str, Optional[str]]:
    """Units a derived unit depends on ("Derived units" in the module docstring); None where it has none."""
    m, _, g = unit.split(SEP)
    opt = unit_opt(spec, unit)
    src, ref = opt.get("tune_from"), opt.get("match_time_of")
    for key, name in (("tune_from", src), ("match_time_of", ref)):
        if name is not None and name not in spec["optimizers"]:
            raise SystemExit(f"{unit}: {key}: '{name}' is not an optimizer of this campaign")
    if ref is not None and src is None:
        raise SystemExit(f"{unit}: match_time_of needs tune_from (the unit whose time per generation is measured)")
    if src is not None and spec["optimizers"][src].get("tune_from"):
        raise SystemExit(f"{unit}: tune_from: '{src}' is itself a derived unit")
    return {"tune_from": SEP.join((m, src, g)) if src else None,
            "match_time_of": SEP.join((m, ref, g)) if ref else None}


def is_derived(spec: Dict, unit: str) -> bool:
    return unit_deps(spec, unit)["tune_from"] is not None


def select_units(spec: Dict, only: Optional[List[str]]) -> List[str]:
    units = all_units(spec)
    if only:
        units = [u for u in units if any(fnmatch.fnmatch(u, pat) for pat in only)]
        if not units:
            raise SystemExit(f"--only {only} matches no unit")
    # costliest first (LPT); derived units last, after the units they depend on
    return sorted(units, key=lambda u: (is_derived(spec, u), -unit_cost(spec, u), u))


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


def build_configs(spec: Dict, unit: str) -> Tuple[Optional[Dict], Dict]:
    """(tune config, batch config without the tuned parameters) as plain dicts.

    The tune config is None for a derived unit (``tune_from``): it has no study of its own.
    """
    m, o, g = unit.split(SEP)
    model, out = spec["models"][m], spec["_out"]
    # per-model optimizer overrides (models.<m>.optimizer_overrides.<o>), e.g. a different budget
    opt = unit_opt(spec, unit)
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
    batch = _merge(base, {"experiment": {"output_dir": str(out / "drawbench")}})
    batch["objectives"] = _objectives(spec, g, True)
    if opt.get("tune_from") is not None:
        return None, batch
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
    unit_deps(spec, unit)  # reject a bad tune_from / match_time_of before any GPU work
    tune, batch = build_configs(spec, unit)
    files = [(p.batch_cfg, batch)] + ([(p.tune_cfg, tune)] if tune is not None else [])
    if validate:  # strict keys / values, as eigo will see them
        from eigo.config import config_from_dict
        for _, data in files:
            config_from_dict(data)
    p.cfg_dir.mkdir(parents=True, exist_ok=True)
    for path, data in files:
        text = yaml.safe_dump(data, sort_keys=False)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    return p


def tuned_batch_config(p: Paths, source: Optional[Paths] = None, budget: Optional[Dict] = None) -> Path:
    """batch.yaml + the tuned parameters -> batch_tuned.yaml.

    ``source``: unit whose study is used (a derived unit's ``tune_from``; default: the unit itself).
    ``budget``: result of ``time_matched_budget`` replacing ``budget.max_evaluations``.
    """
    from eigo.config import config_from_dict, set_by_path

    src = source or p
    best = json.loads((src.tune_dir / "best.json").read_text())
    data = yaml.safe_load(p.batch_cfg.read_text())
    for path, value in best["params"].items():
        set_by_path(data, path, value)
    of = "" if source is None else f" of {src.unit}"
    header = f"# {p.unit}: tuned parameters from trial {best['trial']}{of} ({best['metric']} = {best['value']:.6g})\n"
    if budget is not None:
        data["budget"] = {"max_evaluations": int(budget["max_evaluations"])}
        header += f"# budget: {budget['note']}\n"
    cfg = config_from_dict(data)
    text = cfg.to_yaml()
    if not p.batch_tuned_cfg.exists() or p.batch_tuned_cfg.read_text() != header + text:
        p.batch_tuned_cfg.write_text(header + text)
    return p.batch_tuned_cfg


def time_matched_budget(ref: Paths, src: Paths) -> Dict:
    """Budget of a derived unit that should search for as long as the finished unit ``ref`` did.

    ``src`` is the finished unit with the derived unit's optimiser and parameters (its ``tune_from``);
    its batch gives the measured time per generation. The budget is the whole generations that fit in
    the mean per-prompt search time of ``ref`` (rounded down, and never fewer than ``src`` used), so on
    average the derived unit takes at most as long as ``ref``. Only runs that used their whole budget
    are averaged (a run stopped early, e.g. by a non-finite gradient, is shorter than the budget it was
    given). The times are wall-clock: measure both units on the same kind of GPU, one unit per GPU.
    """
    def full_runs(p: Paths) -> List[Dict]:
        runs = [json.loads(f.read_text()) for f in sorted((p.batch_dir / "prompts").glob("*/summary.json"))]
        if not runs:
            raise RuntimeError(f"{p.unit}: no finished runs in {p.batch_dir}")
        top = max(r["evaluations"] for r in runs)
        return [r for r in runs if r["evaluations"] == top]

    r, s = full_runs(ref), full_runs(src)
    gens, evals = int(s[0]["generations"]), int(s[0]["evaluations"])
    if gens < 1 or evals % gens or any(int(x["generations"]) != gens for x in s):
        raise RuntimeError(f"{src.unit}: generations are not all the same size; cannot derive a budget from it")
    per_gen = evals // gens
    t_ref = sum(float(x["time"]["total_s"]) for x in r) / len(r)
    t_gen = sum(float(x["time"]["total_s"]) for x in s) / len(s) / gens
    n = max(gens, int(t_ref // t_gen))
    note = (f"{n} generations x {per_gen} = {n * per_gen} evaluations = mean search time of {ref.unit} "
            f"({t_ref:.1f} s, {len(r)} prompts) / mean time per generation of {src.unit} ({t_gen:.2f} s, "
            f"{len(s)} prompts)")
    return {"max_evaluations": n * per_gen, "generations": n, "t_ref_s": t_ref, "t_generation_s": t_gen, "note": note}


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


class NotReady(Exception):
    """A derived unit whose source units are not finished yet."""


class Worker:
    def __init__(self, spec: Dict, args):
        self.spec, self.args = spec, args
        self.claims = Claims(args.stale_minutes * 60)
        self.stop = threading.Event()
        self.procs: Dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()
        self.host = args.host or socket.gethostname().split(".")[0]
        self.assigned: set = set()   # every unit in this worker's slots
        self.processed: set = set()  # units a slot of this worker has already been through

    def log(self, slot: str, msg: str) -> None:
        print(f"[campaign {time.strftime('%H:%M:%S')}] [{slot}] {msg}", flush=True)

    def _run(self, slot: str, gpu: str, cmd: List[str], p: Paths) -> int:
        # PCI_BUS_ID: CUDA numbers the GPUs as nvidia-smi does, so `gpu` is the GPU that check_gpus
        # verified. CUDA's default (FASTEST_FIRST) reorders mixed-model hosts (crai03: A4000 + A6000).
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu,
               "PYTHONUNBUFFERED": "1"}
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
        deps = unit_deps(self.spec, unit)
        src = Paths(self.spec, deps["tune_from"]) if deps["tune_from"] else None      # study to reuse
        ref = Paths(self.spec, deps["match_time_of"]) if deps["match_time_of"] else None  # time to match
        py = [sys.executable, "-m", "eigo"]
        stages = ("tune", "batch") if self.args.stage == "all" else (self.args.stage,)
        if src is None and "tune" in stages and not p.marker("tune.done").exists():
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
            if not (src or p).marker("tune.done").exists():
                if src is not None:
                    raise NotReady(f"{src.unit} is not tuned yet")
                self.log(slot, f"{unit}: not tuned yet, skipping batch")
                return
            if ref is not None and p.batch_tuned_cfg.exists():
                cfg = p.batch_tuned_cfg  # a time-matched budget is computed once, then kept
            else:
                budget = None
                if ref is not None:
                    missing = [q.unit for q in (ref, src) if not q.marker("batch.done").exists()]
                    if missing:
                        raise NotReady("the batch of " + " and ".join(missing) + " is not finished yet")
                    budget = time_matched_budget(ref, src)
                    self.log(slot, f"{unit}: budget {budget['note']}")
                cfg = tuned_batch_config(p, src, budget)
            self.log(slot, f"{unit}: batch on {self.spec['evaluation_dataset']['name']}")
            t0 = time.time()
            rc = self._run(slot, gpu, py + ["batch", "-c", str(cfg), "-o", str(p.batch_dir)], p)
            if rc != 0:
                raise RuntimeError(f"batch exited with {rc} (see {p.log})")
            p.marker("batch.done").write_text(f"{self.host} gpu {gpu} {time.time() - t0:.0f}s\n")
        self.log(slot, f"{unit}: done")

    def finished(self, p: Paths) -> bool:
        need = ("tune", "batch") if self.args.stage == "all" else (self.args.stage,)
        if is_derived(self.spec, p.unit):  # no study of its own
            need = tuple(s for s in need if s != "tune")
        return all(p.marker(f"{s}.done").exists() for s in need)

    def deps_state(self, unit: str) -> str:
        """Source units of a derived unit: 'ready' (finished), 'waiting' (running, or still to come
        in this worker) or 'blocked' (failed, or nobody is going to run them now)."""
        deps = unit_deps(self.spec, unit)
        need = []
        if deps["tune_from"]:
            need.append((Paths(self.spec, deps["tune_from"]), "batch.done" if deps["match_time_of"] else "tune.done"))
        if deps["match_time_of"]:
            need.append((Paths(self.spec, deps["match_time_of"]), "batch.done"))
        pending = [q for q, marker in need if not q.marker(marker).exists()]
        if not pending:
            return "ready"
        for q in pending:
            if q.marker("failed").exists():
                return "blocked"
            with self.lock:
                to_come = q.unit in self.assigned and q.unit not in self.processed
            if not (Claims.owner(q) or to_come):
                return "blocked"
        return "waiting"

    def _attempt(self, slot: str, gpu: str, unit: str, owner: str) -> str:
        """Run one unit if it is free and not finished: done | failed | skipped | deferred | stop."""
        p = Paths(self.spec, unit)
        try:
            if self.finished(p) or (p.marker("failed").exists() and not self.args.retry_failed):
                return "skipped"
            if not self.claims.acquire(p, owner):
                return "skipped"
            try:
                p.marker("failed").unlink(missing_ok=True)
                self.run_unit(slot, gpu, unit)
                return "done"
            except Stop:
                self.log(slot, f"{unit}: interrupted (resumes on the next run)")
                return "stop"
            except NotReady as e:
                self.log(slot, f"{unit}: deferred ({e})")
                return "deferred"
            except Exception as e:  # keep the slot alive for the other units
                self.log(slot, f"{unit}: FAILED: {e}")
                p.state.mkdir(parents=True, exist_ok=True)
                p.marker("failed").write_text(f"{owner}\n{e}\n")
                return "failed"
            finally:
                Claims.release(p)
        finally:
            with self.lock:
                self.processed.add(unit)

    def slot_loop(self, slot: str, gpu: str, units: List[str]) -> None:
        owner = f"{self.host} gpu {gpu} slot {slot} pid {os.getpid()}"
        deferred: List[str] = []
        for unit in units:
            if self.stop.is_set():
                return
            result = self._attempt(slot, gpu, unit, owner)
            if result == "stop":
                return
            if result == "deferred":
                deferred.append(unit)
        # derived units whose source units were not finished: run them as those finish
        while deferred and not self.stop.is_set():
            states = {u: self.deps_state(u) for u in deferred}
            ran = False
            for u in [u for u in deferred if states[u] == "ready"]:
                result = self._attempt(slot, gpu, u, owner)
                if result == "stop":
                    return
                if result != "deferred":
                    deferred.remove(u)
                    ran = True
            if ran:
                continue
            if not any(s == "waiting" for s in states.values()):
                self.log(slot, "left for a later run (their source units are not finished and are not running): "
                         + ", ".join(deferred))
                break
            if self.stop.wait(60):
                return
        self.log(slot, "no more units")

    def run(self, slots: List[Tuple[str, str, List[str]]]) -> None:
        (self.spec["_out"] / "state").mkdir(parents=True, exist_ok=True)
        # derived units last in every slot (stable: the plan's order is kept otherwise)
        slots = [(slot, gpu, sorted(units, key=lambda u: is_derived(self.spec, u))) for slot, gpu, units in slots]
        self.assigned = {u for _, _, units in slots for u in units}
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


def unit_groups(spec: Dict, units: List[str]) -> Dict[str, str]:
    """unit -> representative of its group. A derived unit and the units it depends on form a group:
    they need each other's results, so with separate filesystems they must run on the same host."""
    parent = {u: u for u in units}

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for u in units:
        for dep in unit_deps(spec, u).values():
            if dep is not None and dep in parent:
                parent[find(u)] = find(dep)
    return {u: find(u) for u in units}


def make_plan(spec: Dict, workers: List[Tuple[str, str, float]], units: List[str],
              pins: Optional[List[Tuple[str, str]]] = None) -> Dict:
    """Assign units to GPU slots, balanced by estimated cost.

    Units tied by derivations form a group that stays on one host (separate filesystems). Groups are
    spread over the hosts first, costliest first, each to the host that stays least loaded for its
    number of GPUs; then, within a host, units go costliest first to the slot that would finish them
    first (LPT).

    ``pins``: (glob, host) pairs: matching units (and the units tied to them) go to that host only,
    e.g. the units whose partial results already are on a host.
    """
    loads = [0.0] * len(workers)
    assigned: List[List[str]] = [[] for _ in workers]
    group = unit_groups(spec, units)
    hosts = list(dict.fromkeys(w[0] for w in workers))
    capacity = {h: sum(w[2] for w in workers if w[0] == h) for h in hosts}
    host_of: Dict[str, str] = {}
    for u in units:
        for pattern, host in pins or []:
            if fnmatch.fnmatch(u, pattern):
                if host not in hosts:
                    raise SystemExit(f"--pin {pattern}={host}: '{host}' is not one of the workers {sorted(hosts)}")
                if host_of.setdefault(group[u], host) != host:
                    raise SystemExit(f"--pin {pattern}={host}: {u} is tied to units pinned to "
                                     f"'{host_of[group[u]]}' (derived units stay with their sources)")
    cost: Dict[str, float] = {}
    for u in units:
        cost[group[u]] = cost.get(group[u], 0.0) + unit_cost(spec, u)
    host_load = {h: sum(c for g, c in cost.items() if host_of.get(g) == h) for h in hosts}
    for g in sorted((g for g in cost if g not in host_of), key=lambda g: (-cost[g], g)):
        h = min(hosts, key=lambda h: ((host_load[h] + cost[g]) / capacity[h], hosts.index(h)))
        host_of[g] = h
        host_load[h] += cost[g]
    # a worker runs the derived units of a slot after its other units, whatever their order here
    for u in sorted(units, key=lambda u: (-unit_cost(spec, u), u)):
        slots = [k for k in range(len(workers)) if workers[k][0] == host_of[group[u]]]
        i = min(slots, key=lambda k: (loads[k] + unit_cost(spec, u) / workers[k][2], k))
        loads[i] += unit_cost(spec, u) / workers[i][2]
        assigned[i].append(u)
    return {"spec": spec["name"], "slots": [
        {"host": h, "gpu": g, "speed": s, "est_load": round(loads[i], 3), "units": assigned[i]}
        for i, (h, g, s) in enumerate(workers)]}


# --------------------------------------------------------------------------- GPUs
def gpu_names() -> Dict[str, str]:
    """{index: model name} of this host's GPUs; empty when nvidia-smi cannot be run."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return {a.strip(): b.strip() for a, b in (line.split(",", 1) for line in out.splitlines() if "," in line)}


def check_gpus(spec: Dict, gpus: List[str], any_gpu: bool = False) -> None:
    """Refuse GPUs of another model than the spec's ``gpu_name`` (a case-insensitive substring of
    nvidia-smi's name): the campaign reports wall-clock times, which only compare on equal hardware."""
    want = spec.get("gpu_name")
    if not want or any_gpu:
        return
    names = gpu_names()
    for g in dict.fromkeys(gpus):
        name = names.get(str(g))
        if name is None:
            print(f"[campaign] warning: cannot read the model of GPU {g} (nvidia-smi); this campaign expects "
                  f"'{want}'", flush=True)
        elif str(want).lower() not in name.lower():
            raise SystemExit(f"GPU {g} of this host is a '{name}', but this campaign runs on '{want}' only "
                             "(gpu_name in the spec), so that wall-clock times are comparable. Use another "
                             "machine, or pass --any-gpu to run anyway (then do not report these times).")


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
    source = unit_deps(spec, unit)["tune_from"]  # a derived unit is "tuned" when its source unit is
    c = study_counts(p.tune_dir / "study.db")
    trials = None if source else c.get("COMPLETE", 0) + c.get("PRUNED", 0)
    tuned = (Paths(spec, source) if source else p).marker("tune.done")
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
    elif tuned.exists():
        state = "tuned"
    else:
        state = "pending"
    return {"unit": unit, "state": state, "trials": trials, "n_trials": spec["tuning"]["n_trials"],
            "prompts": done_prompts, "n_prompts": n_prompts, "owner": Claims.owner(p) or "",
            "source": source or ""}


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
    p.add_argument("--pin", action="append", metavar="GLOB=HOST",
                   help="keep the matching units on that host, e.g. units whose partial results already are "
                        "there: --pin 'sd15__ga__*=crai04' (repeatable)")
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
    p.add_argument("--any-gpu", action="store_true",
                   help="run even if a GPU is not of the spec's gpu_name (its wall-clock times will not compare)")

    sub.add_parser("status", help="progress of every unit")

    args = ap.parse_args(argv)
    spec = load_spec(Path(args.spec), smoke=args.smoke)
    units = select_units(spec, args.only.split(",") if args.only else None)

    if args.cmd == "generate":
        for u in units:
            write_configs(spec, u)
        print(f"{len(units)} units -> {spec['_out'] / 'configs'}")

    elif args.cmd == "plan":
        finished = {u for u in units if Paths(spec, u).marker("batch.done").exists()}
        pins = []
        for item in args.pin or []:
            pattern, _, host = item.rpartition("=")
            if not pattern or not host:
                raise SystemExit(f"bad --pin '{item}': expected GLOB=HOST")
            pins.append((pattern, host))
        plan = make_plan(spec, parse_workers(args.workers), [u for u in units if u not in finished], pins)
        plan["smoke"] = bool(args.smoke)
        Path(args.out).write_text(yaml.safe_dump(plan, sort_keys=False))
        days = spec.get("cost_unit_days")
        for s in plan["slots"]:
            est = f" ~ {s['est_load'] * float(days):.0f} days" if days else ""
            print(f"{s['host']}:{s['gpu']} (x{s['speed']}) load {s['est_load']:.2f}{est}: {len(s['units'])} units")
        if finished:
            print(f"{len(finished)} unit(s) already finished here: left out")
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
        check_gpus(spec, [gpu for _, gpu, _ in slots], args.any_gpu)
        w.run(slots)

    elif args.cmd == "status":
        rows = [unit_status(spec, u) for u in sorted(units)]
        width = max(len(r["unit"]) for r in rows)
        for r in rows:
            prompts = f"{r['prompts']}/{r['n_prompts']}" if r["n_prompts"] else f"{r['prompts']}/-"
            trials = (f"trials {r['trials']:>3}/{r['n_trials']:<3}" if r["trials"] is not None
                      else f"{'(' + r['source'].split(SEP)[1] + ')':<14}")  # derived: whose study it uses
            print(f"{r['unit']:<{width}}  {r['state']:<8} {trials} prompts {prompts:<9} {r['owner']}")
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        print(" | ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + f" | total: {len(rows)}")


if __name__ == "__main__":
    main()
