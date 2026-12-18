#!/usr/bin/env python3
"""User input module, runs after `local`: prepares the per-glacier input for
time_relaxation (see user/conf/inputs/prep_relaxation.yaml)."""

import numpy as np
import tensorflow as tf


def run(cfg, state):
    p = cfg.inputs.prep_relaxation

    if not hasattr(state, "icemask"):
        src = getattr(state, p.mask_variable)
        state.icemask = tf.Variable(tf.cast(src > 0.5, tf.float32), trainable=False)
    ice = state.icemask > 0.5

    if p.zero_thk_outside_icemask:
        thk = tf.where(ice, tf.maximum(state.thk, 0.0), 0.0)
        state.thk = tf.Variable(thk, trainable=False)
        state.topg = tf.Variable(state.usurf - thk, trainable=False)

    if p.thkobs_on_icemask_only:
        for v in ("thkobs", "topgobs"):
            if hasattr(state, v):
                setattr(state, v, tf.Variable(tf.where(ice, getattr(state, v), np.nan), trainable=False))

    if p.amb_is_profile:
        # time_relaxation snapshots dhdt_obs from dhdt only if dhdt_obs is absent
        state.dhdt_obs = tf.zeros_like(state.usurf)
