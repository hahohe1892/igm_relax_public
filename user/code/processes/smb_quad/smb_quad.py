#!/usr/bin/env python3
"""Apparent mass balance = elevation profile + quadratic in x and y, with a constraint on its integral.

    amb(x, y, z) = b(z; gradabl, gradacc, ELA*) + c_x·f_x + c_y·f_y + c_xx·f_xx + c_xy·f_xy + c_yy·f_yy
    b(z)  = gradabl·(z - ELA*) below ELA*, gradacc·(z - ELA*) above          (m ice eq./a; clipped to [-100, accmax])
    f_k   = (g_k - <g_k>) / sd(g_k),   g = ξ, η, ξ², ξη, η²
    ξ = (x - x̄)/L, η = (y - ȳ)/L : x̄, ȳ the centroid of the ice mask, L the largest distance from it to a mask cell;
          <.> and sd(.) = mean and standard deviation over the mask
Every horizontal term has zero mean and unit RMS on the mask, so c_k (m ice eq./a) is the RMS amb that term adds over
the mask, with the same meaning for every term and glacier (unscaled, the terms differ by up to 6x: sd of ξ ~0.4,
of ξη ~0.1, depending on the shape of the glacier). The scaling does not change which fields are possible, only the
parametrisation (and thus the sweep's prior). The peak of a term is 2-5x its RMS: 2-2.5x for f_x, f_y (at the far
ends), up to ~5x for f_xx, f_yy (at one end of the glacier).

ELA* is not a parameter: at every update it is set (bisection) so that the mean of amb over the mask equals

    target = min(max(0, leak), leak.max)

leak = the ice flux leaving the mask across its boundary, per unit mask area (m/a): the mean of divflux over the mask
(with IGM's upwind divflux the interior terms cancel, so this is exactly the boundary outflow; ice that leaves the
mask disappears, as no step updates thk outside it), smoothed in time (exponential moving average, timescale
leak.tau). Without leakage the glacier can then reach a steady state (net balance 0); with leakage the net balance
supplies just the mass that is lost through the outline. leak.max caps the allowance (no runaway feedback
"more amb -> more outflow -> more amb"). leak.enabled false: target 0.

The horizontal field is computed once from the mask; b(z) is evaluated on the evolving surface.

As IGM's smb 'simple': update every update_freq years; outside the mask the smb is b(z) where that is negative and
smb_outside_icemask elsewhere (time_relaxation masks amb with icemask anyway). Use with prep_relaxation
amb_is_profile (dhdt_obs = 0), so that time_relaxation's amb = smb.

Diagnostics in state.smb_quad (ela, target, leak, mean amb over the mask), read by score_thkobs.
"""

import numpy as np
import tensorflow as tf

import user_common as uc

uc.register(__name__, "smb_quad")           # time_relaxation imports it as igm.processes.smb_quad


def initialize(cfg, state):
    # time_relaxation initialises its pre_processes, runs the whole relaxation, and IGM then initialises the
    # /processes modules again: keep the state of the first initialisation
    if hasattr(state, "smb_quad"):
        return
    p = cfg.processes.smb_quad
    mask = np.asarray(getattr(state, p.mask_variable)) > 0.5
    X, Y = np.meshgrid(np.asarray(state.x, dtype="float64"), np.asarray(state.y, dtype="float64"))
    xc, yc = X[mask].mean(), Y[mask].mean()
    L = np.sqrt((X - xc) ** 2 + (Y - yc) ** 2)[mask].max()
    xi, eta = (X - xc) / L, (Y - yc) / L
    unit = lambda f: (f - f[mask].mean()) / f[mask].std()           # zero mean, unit RMS on the mask
    terms = {"c_x": unit(xi), "c_y": unit(eta), "c_xx": unit(xi ** 2), "c_xy": unit(xi * eta), "c_yy": unit(eta ** 2)}
    horiz = sum(float(p[k]) * f for k, f in terms.items())
    state.smb_quad = {"mask": mask, "horiz": horiz, "tlast": -1.0e30, "leak": 0.0, "ela": np.nan, "target": 0.0,
                      "mean_amb": np.nan, "leak_now": 0.0}
    print(" smb_quad: profile gradabl %g, gradacc %g /m; horizontal c_x %+g c_y %+g c_xx %+g c_xy %+g c_yy %+g m/a "
          "(centroid %.0f, %.0f; L %.0f m; horizontal term %+.2f..%+.2f m/a on the mask); net balance = "
          "leakage%s" % (float(p.gradabl), float(p.gradacc), *(float(p[k]) for k in terms), xc, yc, L,
                         horiz[mask].min(), horiz[mask].max(),
                         f" (smoothed over {float(p.leak.tau):g} a, at most {float(p.leak.max):g} m/a)"
                         if p.leak.enabled else " off (net balance 0)"))


def solve_ela(z, horiz, gradabl, gradacc, accmax, target, iterations=60):
    """ELA* such that mean(clip(b(z; ELA*) + horiz, -100, accmax)) = target (the mean decreases with the ELA)."""
    def mean_amb(e):
        return np.clip(np.where(z < e, gradabl * (z - e), gradacc * (z - e)) + horiz, -100.0, accmax).mean()
    lo, hi = z.min() - 5000.0, z.max() + 5000.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if mean_amb(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def update(cfg, state):
    if uc.after_relaxation(state):
        return
    p, g = cfg.processes.smb_quad, state.smb_quad
    t = float(state.t.numpy()) if hasattr(state.t, "numpy") else float(state.t)
    if t - g["tlast"] < float(p.update_freq):
        return
    mask = g["mask"]
    if p.leak.enabled and hasattr(state, "divflux"):
        g["leak_now"] = float(np.mean(np.asarray(state.divflux)[mask]))
        w = 1.0 if g["tlast"] < -1.0e29 else min(1.0, (t - g["tlast"]) / max(float(p.leak.tau), 1e-9))
        g["leak"] += w * (g["leak_now"] - g["leak"])
        g["target"] = min(max(0.0, g["leak"]), float(p.leak.max))
    else:
        g["target"] = 0.0

    z = np.asarray(state.usurf, dtype="float64")
    gradabl, gradacc, accmax = float(p.gradabl), float(p.gradacc), float(p.accmax)
    g["ela"] = solve_ela(z[mask], g["horiz"][mask], gradabl, gradacc, accmax, g["target"])
    prof = np.where(z < g["ela"], gradabl * (z - g["ela"]), gradacc * (z - g["ela"]))
    smb = np.clip(prof + g["horiz"], -100.0, accmax)
    smb = np.where(mask | (prof < 0), np.where(mask, smb, np.clip(prof, -100.0, accmax)),
                   float(p.smb_outside_icemask))
    g["mean_amb"] = float(smb[mask].mean())
    state.smb = tf.constant(smb, dtype=tf.float32)
    g["tlast"] = t


def finalize(cfg, state):
    pass
