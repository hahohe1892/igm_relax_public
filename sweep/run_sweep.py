#!/usr/bin/env python3
"""Optuna sweep over an IGM experiment (igm.experiment, here relax_quad) for single glaciers and groups.

The config (sweep/*.yaml) uses the keys of IGM's Optuna sweeper (objectives, n_trials, n_jobs,
gpu_ids, gpu_allow_growth, trial_timeout, storage, study_name, sampler, overrides, parameters), plus igm, studies,
aggregate, sweep_dir, data_dir, miopen_db_dir, score_columns and profiles. Each trial samples one parameter set and runs
`igm_run` once per glacier of the study (in parallel, up to n_jobs processes); every run writes _igm_score.json, and
the trial value combines the glaciers' scores (aggregate). A NaN score of any glacier fails the trial (as Optuna does
with a NaN objective in IGM's sweeper); so does a run without a score file (crash, timeout). As with IGM's sweeper, a
call adds n_trials trials to the study. Trials still RUNNING from an interrupted call (e.g. a job time limit) are
marked FAIL when the next call starts: run at most one call per study at a time.

--profile <name> replaces top-level keys of the config by those of profiles.<name> (e.g. rocm: settings for AMD GPUs).
Relative data_dir and sweep_dir are relative to igm.workdir (the repository root).

studies.<name>.bounds_from: {config: <another sweep config, relative to this one>, study: <its study>} pins every
parameter (low = high) to the best completed trial of that study, read when the study starts (so a run started after
the calibration has finished gets its final best trial). Every parameter of this config must be in that
trial; studies.<name>.bounds, if also given, take precedence.

Output: <sweep_dir>/<study>/<trial>/<RGI6-ID>/ (Hydra run folder: output.nc, misfits.csv, _igm_score.json,
igm_stdout.log), <sweep_dir>/<study>/trials.csv and the study's Optuna database (storage).
"""
import argparse
import csv
import json
import math
import os
import shutil
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import optuna
import yaml

SCORE_COLUMNS = ["rmse_thk", "bias_thk", "n_thk", "rmse_topg", "bias_topg", "rmse_amb", "vol_km3"]   # default of
#   the config key score_columns: the keys of _igm_score.json written per glacier to trials.csv


def load_config(path, profile=None):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    if profile:
        profiles = cfg.get("profiles") or {}
        if profile not in profiles:
            raise SystemExit(f"unknown profile {profile!r}; defined: {', '.join(profiles) or 'none'}")
        cfg.update(profiles[profile])
    cfg["_config_path"], cfg["_profile"] = path, profile          # for bounds_from
    workdir = (path.parent / cfg["igm"]["workdir"]).resolve()
    cfg["workdir"] = workdir
    cfg["sweep_path"] = workdir / cfg.get("sweep_dir", "sweeps")          # an absolute sweep_dir stays absolute
    if cfg.get("data_dir"):                                               # ... as does an absolute data_dir
        cfg["data_dir"] = str(workdir / cfg["data_dir"])
    cfg["objective_names"] = [o["name"] for o in cfg["objectives"]]
    cfg["directions"] = [o["direction"] for o in cfg["objectives"]]
    return cfg


def select_studies(cfg, choice):
    studies = cfg["studies"]
    if choice == "all":
        return list(studies)
    if choice == "individual":
        return [s for s, v in studies.items() if len(v["glaciers"]) == 1]
    if choice not in studies:
        raise SystemExit(f"unknown study {choice!r}; choose from: all, individual, {', '.join(studies)}")
    return [choice]


def best_bounds(cfg, spec, dry_run):
    """bounds_from: the parameters of the best completed trial of another study, as bounds low = high."""
    src = load_config(cfg["_config_path"].parent / spec["config"], cfg["_profile"])
    url = src["storage"].format(workdir=src["workdir"], sweep_path=src["sweep_path"], study=spec["study"])
    name = f"{src['study_name']}_{spec['study']}"
    best = None
    if not url.startswith("sqlite:///") or Path(url.removeprefix("sqlite:///")).exists():  # (loading would create it)
        try:
            best = optuna.load_study(study_name=name, storage=url).best_trial
        except (KeyError, ValueError):    # no such study; no completed trial
            pass
    if best is None:
        msg = f"bounds_from: no completed trial of study {name} in {url}"
        if not dry_run:
            raise SystemExit(msg)
        print(f"  warning: {msg}; dry run: parameters sampled within this config's bounds instead")
        return {}
    missing = [p["name"] for p in cfg["parameters"] if p["name"] not in best.params]
    if missing:
        raise SystemExit(f"bounds_from: {missing} not among the parameters of {name} trial {best.number}")
    print(f"   parameters of {name} trial {best.number} (best, {src['objective_names'][0]} {best.value:.2f}): "
          + ", ".join(f"{k} {v!r}" for k, v in best.params.items()))
    return {k: (v, v) for k, v in best.params.items()}


def sample(trial, cfg, study_cfg):
    """Sample all parameters (per-study bounds from studies.<name>.bounds); return the Hydra overrides."""
    bounds = study_cfg.get("bounds") or {}
    overrides = []
    for p in cfg["parameters"]:
        name, kind = p["name"], p["type"]
        low, high = bounds.get(name, (p.get("low"), p.get("high")))
        if kind == "float":
            v = trial.suggest_float(name, float(low), float(high), log=p.get("log", False))
        elif kind == "int":
            v = trial.suggest_int(name, int(low), int(high), log=p.get("log", False))
        elif kind == "categorical":
            v = trial.suggest_categorical(name, p["choices"])
        else:
            raise ValueError(f"parameter {name}: unsupported type {kind!r}")
        overrides.append(f"{name}={v!r}" if isinstance(v, float) else f"{name}={v}")
    return overrides


def igm_command(cfg, rid, overrides, run_dir):
    g = cfg["igm"]
    data = [f"core.folder_data={cfg['data_dir']}"] if cfg.get("data_dir") else []
    fixed = [f"{k}={v}" for k, v in (cfg.get("overrides") or {}).items()]
    return [g["command"], f"+experiment={g['experiment']}",
            f"inputs.local.filename={g['file_pattern'].format(rid=rid)}",
            *data, *fixed, *overrides, f"hydra.run.dir={run_dir}"]


def run_env(cfg, slot, tag):
    """Environment of one igm_run; returns (env, its own MIOpen database folder or None)."""
    env = os.environ.copy()
    gpus = cfg.get("gpu_ids") or []
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[slot % len(gpus)])
    if cfg.get("gpu_allow_growth"):
        env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    db = None
    if cfg.get("miopen_db_dir"):      # ROCm: runs starting together on one GPU race on a shared MIOpen database
        db = Path(cfg["miopen_db_dir"]) / f"miopen_{os.getpid()}_{tag}"
        env["MIOPEN_USER_DB_PATH"] = env["MIOPEN_CUSTOM_CACHE_DIR"] = str(db)
    return env, db


def run_igm(cmd, run_dir, workdir, env, timeout, miopen_db=None):
    """Run one igm_run; return (score dict or None, return code)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if miopen_db:
        miopen_db.mkdir(parents=True, exist_ok=True)
    try:
        with open(run_dir / "igm_stdout.log", "w") as log:
            try:
                rc = subprocess.run(cmd, cwd=workdir, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
    finally:
        if miopen_db:                 # /tmp may be in memory on compute nodes
            shutil.rmtree(miopen_db, ignore_errors=True)
    f = run_dir / "_igm_score.json"
    try:
        return (json.loads(f.read_text()) if f.exists() else None), rc
    except ValueError:                # unreadable score file
        return None, f"{rc}, bad _igm_score.json"


def aggregate(scores, name, how):
    """Combine the glaciers' scores; NaN if any glacier's score is NaN. pooled applies to rmse_<x> with
    sse_<x> and n_<x> in the score (rmse_thk, rmse_topg); other objectives are averaged."""
    x = name.removeprefix("rmse_")
    if how == "pooled" and name.startswith("rmse_") and all(f"sse_{x}" in s for s in scores):
        n = sum(s[f"n_{x}"] for s in scores)
        return math.sqrt(sum(s[f"sse_{x}"] for s in scores) / n) if n else float("nan")
    return sum(s[name] for s in scores) / len(scores)


def write_trials_csv(study, cfg, members, path):
    params = list(dict.fromkeys(p for t in study.trials for p in t.params))
    names = cfg["objective_names"]
    columns = cfg.get("score_columns") or SCORE_COLUMNS
    cols = ["number", "state", "duration_s", *names, *params] + \
           [f"{c}_{rid}" for rid in members for c in columns]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in study.trials:
            row = {"number": t.number, "state": t.state.name,
                   "duration_s": round(t.duration.total_seconds()) if t.duration else None, **t.params}
            row.update(dict(zip(names, t.values or [])))
            for rid in members:
                s = t.user_attrs.get(rid) or {}
                row.update({f"{c}_{rid}": s.get(c) for c in columns})
            w.writerow(row)


def make_sampler(cfg):
    s = dict(cfg.get("sampler") or {})
    return getattr(optuna.samplers, s.pop("method", "TPESampler"))(**s)


def run_study(cfg, name, n_trials, dry_run):
    scfg = cfg["studies"][name]
    members = scfg["glaciers"]
    workdir = cfg["workdir"]
    sdir = cfg["sweep_path"] / name
    names, directions = cfg["objective_names"], cfg["directions"]
    how = cfg.get("aggregate", "mean")
    n_jobs = int(cfg.get("n_jobs", 1))

    if cfg.get("data_dir"):
        missing = [rid for rid in members
                   if not (Path(cfg["data_dir"]) / cfg["igm"]["file_pattern"].format(rid=rid)).exists()]
        if missing:
            msg = f"study {name}: no input file for {missing} in {cfg['data_dir']}"
            if not dry_run:
                raise SystemExit(msg)
            print(f"  warning: {msg}")

    storage_url = cfg["storage"].format(workdir=workdir, sweep_path=cfg["sweep_path"], study=name)
    storage = None
    if not dry_run:
        sdir.mkdir(parents=True, exist_ok=True)
        if storage_url.startswith("sqlite:///"):
            Path(storage_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        storage = storage_url
    study = optuna.create_study(study_name=f"{cfg['study_name']}_{name}", storage=storage,
                                sampler=make_sampler(cfg), directions=directions, load_if_exists=True)
    stale = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,))
    for t in stale:                   # left by an interrupted call
        study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    print(f"== study {name}: {len(members)} glacier(s) {members}; {n_trials} more trials "
          f"({len(study.trials)} in the study so far"
          + (f", {len(stale)} interrupted ones marked FAIL" if stale else "") + ")\n"
          f"   storage {storage or 'in memory (dry run)'}; trial folders {sdir}")
    if scfg.get("bounds_from"):
        scfg = dict(scfg, bounds={**best_bounds(cfg, scfg["bounds_from"], dry_run), **(scfg.get("bounds") or {})})

    if dry_run:
        trial = study.ask()
        overrides = sample(trial, cfg, scfg)
        for rid in members:
            cmd = igm_command(cfg, rid, overrides, sdir / f"{trial.number:04d}" / rid)
            print(f"  (cwd {workdir})\n  " + " ".join(cmd))
        return

    per_batch = max(1, n_jobs // len(members))
    done = 0
    while done < n_trials:
        batch = [study.ask() for _ in range(min(per_batch, n_trials - done))]
        jobs = []
        for t in batch:
            overrides = sample(t, cfg, scfg)
            for rid in members:
                run_dir = sdir / f"{t.number:04d}" / rid
                jobs.append((t, rid, igm_command(cfg, rid, overrides, run_dir), run_dir))
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            futures = []
            for i, (t, rid, cmd, rd) in enumerate(jobs):
                env, db = run_env(cfg, i, f"{name}_{t.number:04d}_{rid}")
                futures.append(ex.submit(run_igm, cmd, rd, workdir, env, cfg.get("trial_timeout"), db))
            results = [f.result() for f in futures]

        by_trial = {}
        for (t, rid, _, _), res in zip(jobs, results):
            by_trial.setdefault(t.number, (t, {}))[1][rid] = res
        for t, res in by_trial.values():
            failed = {rid: str(rc) for rid, (s, rc) in res.items() if s is None}
            if failed:
                t.set_user_attr("failed", failed)
                study.tell(t, state=optuna.trial.TrialState.FAIL)
                print(f"  trial {t.number}: FAILED {failed}")
                continue
            scores = {rid: s for rid, (s, _) in res.items()}
            for rid, s in scores.items():
                t.set_user_attr(rid, s)
            values = [aggregate(list(scores.values()), n, how) for n in names]
            per = ", ".join(f"{rid[-5:]} {s[names[0]]:.1f}" for rid, s in scores.items())
            if any(math.isnan(v) for v in values):          # as Optuna does with a NaN objective
                t.set_user_attr("nan_score", [rid for rid, s in scores.items()
                                              if any(math.isnan(s[n]) for n in names)])
                study.tell(t, state=optuna.trial.TrialState.FAIL)
                print(f"  trial {t.number}: FAILED, NaN score ({names[0]} per glacier: {per})")
                continue
            study.tell(t, values if len(values) > 1 else values[0])
            print(f"  trial {t.number}: " + ", ".join(f"{n} = {v:.2f}" for n, v in zip(names, values))
                  + f" ({names[0]} per glacier: {per})")
        done += len(batch)
        write_trials_csv(study, cfg, members, sdir / "trials.csv")

    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print(f"== {name}: no completed trial")
    elif len(names) == 1:
        b = study.best_trial
        print(f"== {name}: best trial {b.number}, {names[0]} = {b.value:.2f}, {b.params}")
    else:
        print(f"== {name}: {len(study.best_trials)} Pareto-optimal trials")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--study", required=True, help="study name, 'individual' or 'all'")
    ap.add_argument("--profile", help="profiles.<name> of the config replaces top-level keys (e.g. rocm)")
    ap.add_argument("--n-trials", type=int, help="override n_trials (trials added per call)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the igm_run commands of one trial; run nothing, write nothing")
    a = ap.parse_args()
    cfg = load_config(a.config, a.profile)
    print(f"run_sweep.py on {socket.gethostname()}, profile {a.profile or '-'}: igm_run in {cfg['workdir']}, "
          f"inputs from {cfg.get('data_dir') or 'core.folder_data of the experiment'}, outputs in {cfg['sweep_path']}")
    for name in select_studies(cfg, a.study):
        run_study(cfg, name, a.n_trials or cfg["n_trials"], a.dry_run)


if __name__ == "__main__":
    main()
