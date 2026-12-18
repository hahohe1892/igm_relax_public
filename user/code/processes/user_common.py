#!/usr/bin/env python3
"""Helpers for user processes run inside IGM's time_relaxation.

Not a process itself (IGM only loads the processes listed in the config). IGM puts this
folder on sys.path before it loads the user processes, so they can ``import user_common``.

Lifecycle with time_relaxation (the reason for register / after_relaxation): time_relaxation
imports its pre/post_processes as igm.processes.<name>, initialises them, runs the WHOLE
relaxation inside its own initialize, then IGM initialises the /processes modules again and
makes one more update pass (state.continue_run False, state.dt 0). The processes therefore
skip a repeated initialize and do nothing in that last pass.
"""

import sys


def register(module_name, name):
    """Make the user module importable as igm.processes.<name> (as time_relaxation imports its
    pre/post_processes; the user-module loader does not provide that name). Call at import:
    register(__name__, "<name>")."""
    sys.modules["igm.processes." + name] = sys.modules[module_name]


def after_relaxation(state):
    """True in IGM's update pass after the time_relaxation loop: the processes do nothing there."""
    return hasattr(state, "continue_run") and not state.continue_run
