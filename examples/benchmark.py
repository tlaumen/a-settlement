# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Calculation time and error per grid for profile_20m.py, 100 runs per variant."""
import time

import numpy as np

from asettlement import Settings
from profile_20m import TIMES, model

RUNS = 100


def variant(sand=None, **settings):
    profile = model.profile
    layers = tuple(l.model_copy(update={"cell_size": sand if l.soil.drained else None}) for l in profile.layers)
    return model.model_copy(update={"profile": profile.model_copy(update={"layers": layers}), "settings": Settings(**settings)})


variants = {
    "uniform 0.1 m": variant(),
    "uniform 0.5 m": variant(cell_size=0.5),
    "graded 0.1-0.5 m": variant(1.0, max_cell_size=0.5),
    "graded 0.1-1 m": variant(1.0, max_cell_size=1.0),
    "graded 0.05-1 m": variant(1.0, cell_size=0.05, max_cell_size=1.0),
}
reference = variant(cell_size=0.0125, tolerance=1e-3).calculate(TIMES).settlement
ms = {name: [] for name in variants}
for _ in range(RUNS):  # take turns, so that background load is shared equally
    for name, m in variants.items():
        start = time.perf_counter()
        m.calculate(TIMES)
        ms[name].append(1e3 * (time.perf_counter() - start))
print(f"{'':18s}{'cells':>6s}{'steps':>7s}{'median ms':>11s}{'error mm':>10s}")
for name, m in variants.items():
    r = m.calculate(TIMES)
    print(f"{name:18s}{len(r.levels):6d}{r.steps:7d}{np.median(ms[name]):11.2f}{1e3 * np.abs(r.settlement - reference).max():10.2f}")
