#!/usr/bin/env python3
"""Score the relaxed geometry against radar observations (thkobs, topgobs).

time_relaxation runs its whole loop in initialize(); finalize() here sees the
final state and sets state.score, which igm_run writes to _igm_score.json:

  rmse_thk, mae_thk, bias_thk (model - obs, m), sse_thk, n_thk     : thk vs thkobs
  rmse_topg, mae_topg, bias_topg (model - obs, m), sse_topg, n_topg : topg vs topgobs
  rmse_amb  : |divflux - amb| on icemask (m/yr), how close to steady state
  vol_km3   : ice volume (km3)
  n_free, f_free : icemask cells with thk < free.thk_m (ice-free), number and fraction of the mask
  pen_free  : free.weight_m * max(0, f_free - free.tol), m: penalty for ice-free cells beyond a tolerated fraction
  cost      : rmse_topg + pen_free (m), the objective of sweep_quad.yaml
  ela_q, leak_q, target_q, mean_amb_q : last ELA* (m), smoothed outflow through the mask boundary, net-balance
              target and mean amb over the mask (m/a) of smb_quad (NaN without smb_quad)

topgobs (radar ELEVATION - THICKNESS, converted to the datum of usurf) does not depend on
the surface: unlike thkobs, it is unaffected by the difference between the DEM date and
the survey date. Inputs without topgobs get NaN topg scores.

sse_* and n_* let the sweep pool several glaciers (sqrt(sum sse / sum n)).
Every key is always written; non-finite values (blown-up run, no observations on the mask) as NaN: Optuna counts a
trial with a NaN objective as failed, while a missing key would stop the sweep.
"""

import numpy as np


def initialize(cfg, state):
    pass


def update(cfg, state):
    pass


def misfit_stats(model, obs, sel, suffix):
    """rmse, mae, bias (model - obs), sse and n over the cells sel & finite obs."""
    sel = sel & np.isfinite(obs)
    d = (model - obs)[sel]
    n = int(sel.sum())
    if not n:
        return {f"{k}_{suffix}": np.nan for k in ("rmse", "mae", "bias", "sse")} | {f"n_{suffix}": 0}
    return {f"rmse_{suffix}": float(np.sqrt(np.mean(d ** 2))),
            f"mae_{suffix}": float(np.mean(np.abs(d))),
            f"bias_{suffix}": float(np.mean(d)),
            f"sse_{suffix}": float(np.sum(d ** 2)),
            f"n_{suffix}": n}


def finalize(cfg, state):
    p = cfg.processes.score_thkobs
    ice = state.icemask.numpy() > 0.5
    thk = state.thk.numpy()
    sel = ice if p.on_icemask_only else np.ones_like(ice)

    thkobs = state.thkobs.numpy()
    score = misfit_stats(thk, thkobs, sel & (np.nan_to_num(thkobs, nan=-1.0) >= 0.0), "thk")

    topgobs = state.topgobs.numpy() if hasattr(state, "topgobs") else np.full_like(thk, np.nan)
    score |= misfit_stats(state.topg.numpy(), topgobs, sel, "topg")

    if hasattr(state, "divflux") and hasattr(state, "amb"):
        r = (state.divflux.numpy() - state.amb.numpy())[ice]
        score["rmse_amb"] = float(np.sqrt(np.mean(r ** 2)))
    else:
        score["rmse_amb"] = np.nan

    dx = float(np.asarray(state.dx))
    score["vol_km3"] = float(np.sum(thk) * dx * dx / 1e9)

    f = p.free
    n_free = int(np.sum(ice & (thk < float(f.thk_m))))
    score["n_free"] = n_free
    score["f_free"] = n_free / max(int(ice.sum()), 1)
    score["pen_free"] = float(f.weight_m) * max(0.0, score["f_free"] - float(f.tol))
    score["cost"] = score["rmse_topg"] + score["pen_free"]

    q = getattr(state, "smb_quad", None) or {}
    for k in ("ela", "leak", "target", "mean_amb"):
        score[f"{k}_q"] = float(q.get(k, np.nan))

    for k, v in score.items():
        if not np.isfinite(v):
            score[k] = float("nan")       # inf -> NaN; the trial counts as failed in Optuna
    state.score = score

    print("[score_thkobs] " + "  ".join(f"{k}={v:.4g}" for k, v in score.items()))
