# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Calculation time and error per grid for profile_20m.py, 100 runs per variant."""
import time

import numpy as np

from asettlement import Settings
from profile_20m import TIMES, model

RUNS = 100


def variant(**settings):
    return model.model_copy(update={"settings": Settings(**settings)})


def settlement(result):
    return np.array([result.settlement_at(day) for day in TIMES])


variants = {
    "uniform 0.1 m": variant(cell_size=0.1, max_cell_size=None),
    "uniform 0.5 m": variant(cell_size=0.5, max_cell_size=None),
    "0.1-1 m": variant(cell_size=0.1),
    "0.05-1 m (default)": variant(),
    "0.05-2 m": variant(max_cell_size=2.0),
}
reference = settlement(variant(cell_size=0.0125, max_cell_size=0.1, tolerance=1e-3).calculate(TIMES[-1]))
ms = {name: [] for name in variants}
for _ in range(RUNS):  # take turns, so that background load is shared equally
    for name, m in variants.items():
        start = time.perf_counter()
        m.calculate(TIMES[-1])
        ms[name].append(1e3 * (time.perf_counter() - start))
print(f"{'':18s}{'cells':>6s}{'steps':>7s}{'median ms':>11s}{'error mm':>10s}")
for name, m in variants.items():
    r = m.calculate(TIMES[-1])
    print(f"{name:18s}{len(r.levels):6d}{r.steps:7d}{np.median(ms[name]):11.2f}{1e3 * np.abs(settlement(r) - reference).max():10.2f}")
