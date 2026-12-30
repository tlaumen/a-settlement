# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Fill that sinks below the groundwater also lightens the load beside it (2D).

The solver knows the settlement of one vertical only, so on its own it uses the local weight loss everywhere. Here:

  1. auxiliary verticals at the kinks of the fill and in between give the settlement along the fill; coarse and on
     their own, because only the weight loss is needed (`calculate`);
  2. each requested vertical is loaded with the difference (`Sinking.apply`):

         q = q_fill - share·L(s)                         what the solver does: s is its own settlement, implicit
             - [ spread of L(x') - share·L(s_aux) ]      correction, a known function of time

L is the weight loss of the fill [kPa]. Far from a slope the correction vanishes.
"""
from __future__ import annotations

import warnings

import numpy as np

from ._loads import buisman
from ._soil import level_at


class Sinking:
    """How far the ground surface lies below the groundwater, negative while it is still above.

    From depth [time, x], or from the settlement [time, x] and the initial `height` above the groundwater as f(x).
    """

    def __init__(self, x, times, depth, height=None):
        self.x, self.times, self.depth = np.asarray(x), np.asarray(times), np.asarray(depth)
        self.height = height or np.zeros_like

    def at(self, x, times):
        """Depth at every x and time; the settlement is smooth in x, linear in time and constant beyond the outer verticals."""
        height = self.height(x)
        x = np.clip(x, self.x[0], self.x[-1])
        i = np.clip(np.searchsorted(self.times, times, side="right") - 1, 0, len(self.times) - 2)
        f = np.clip((times - self.times[i]) / (self.times[i + 1] - self.times[i]), 0, 1)[:, None]
        return _monotone(self.x, (1 - f) * self.depth[i] + f * self.depth[i + 1], x) - height

    def apply(self, model, x, ground, z, b_t, b_thickness, lift_loss, b_q, b_share):
        """Adds the correction to the load table of the vertical at x, with extra rows because it changes gradually."""
        fills = _fills(model)
        gamma_w = model.gamma_water
        jumps = np.unique(b_t)
        smooth = np.setdiff1d(self.times, jumps)
        rows = np.r_[np.arange(len(b_t)), np.maximum(np.searchsorted(b_t, smooth, side="right") - 1, 0)]
        order = np.argsort(np.r_[b_t, smooth], kind="stable")
        t, rows = np.r_[b_t, smooth][order], rows[order]
        b_thickness, b_q, b_share = b_thickness[rows], b_q[rows], b_share[rows]

        # Pieces of fill, wider further away. The loss runs linearly from node to node; nodes lie just inside a piece,
        # because the thickness can jump at a vertical edge.
        edges = np.unique([p[0] for f in fills for p in f.points])
        steps = np.r_[np.arange(0, 5, 0.5), np.geomspace(5, 5 + np.ptp(edges) + abs(x - edges).max(), 60)]
        edges = np.unique(np.r_[edges, np.clip(np.r_[x - steps, x + steps], edges[0], edges[-1])])
        edges = edges[np.r_[True, np.diff(edges) > 1e-9]]
        a, b = edges[:-1], edges[1:]
        nodes = np.r_[a + 1e-6 * (b - a), b - 1e-6 * (b - a)]
        full, under = (np.stack(v, axis=1) for v in zip(*(_shape(f.points, ground, nodes) for f in fills)))  # [node, fill]
        loss = np.array([f.soil.gamma_nat - (f.soil.gamma_sat - gamma_w) for f in fills])

        # Which fill is present in each row; two rows with the same time are just before and just after a jump
        after = np.r_[False, np.diff(t) == 0]
        before = np.r_[np.diff(t) == 0, False]
        present = np.array([(f.start < t) & (t < f.end) | (t == f.start) & after | (t == f.end) & before for f in fills]).T

        # Weight loss per node and fill: the lowest fill sinks first
        up = np.argsort(under, axis=1, kind="stable")
        sorted_ = lambda v: np.take_along_axis(v, up, axis=1)
        thickness = present[:, up] * sorted_(full)  # [row, node, fill]
        foot = np.cumsum(thickness, axis=2) - thickness
        L = loss[up] * np.clip(self.at(nodes, t)[:, :, None] - foot, 0, thickness)

        height = sorted_(under)
        height = (height[:len(a)] + height[len(a):]) / 2
        depth = z + height[:, :, None]
        a, b, n = a[:, None, None], b[:, None, None], len(a)
        spread = (np.einsum("rpf,pfz->rz", L[:, :n], buisman(a, b, 1.0, 0.0, x, depth))
                  + np.einsum("rpf,pfz->rz", L[:, n:], buisman(a, b, 0.0, 1.0, x, depth)))

        foot = np.cumsum(b_thickness, axis=1) - b_thickness
        own = (lift_loss * np.clip(self.at(np.array([x]), t) - foot, 0, b_thickness)).sum(axis=1)
        return t, b_thickness, b_q - spread + own[:, None] * b_share, b_share


def calculate(model, end, model_at=None, points=None, settings=None, previous=None) -> Sinking | None:
    """Settlement along the fill, from auxiliary verticals. None if nothing can sink.

    model_at gives the model at x if the soil varies along the fill. The tests use the other arguments for a fine
    and repeated reference calculation.
    """
    from . import _core  # _core.run calls back into Sinking

    fills = _fills(model)
    if not model.submerging or not fills:
        return None
    coarse = settings or model.settings.model_copy(update={"cell_size": 0.25, "max_cell_size": 1.0, "tolerance": 0.05})
    x_ok, results = [], []
    for x in auxiliary_verticals(model) if points is None else points:
        m = (model_at(x) if model_at else model).model_copy(update={"settings": coarse})
        try:
            result = _core.run(m, end, x, previous)
        except RuntimeError as e:
            warnings.warn(f"the submerging of the fill is estimated without x = {x:g}: {e}", stacklevel=3)
            continue
        x_ok.append(x)
        results.append(result)
    if len(x_ok) < 2:
        raise RuntimeError("the settlement along the fill cannot be calculated, because the ground heaves nearly everywhere")
    t = np.unique(np.concatenate([r.times for r in results]))  # these differ if only some verticals have drains
    height = lambda x: level_at(model.profile.ground_level, x) - level_at(model.profile.groundwater_level, x)
    return Sinking(x_ok, t, np.array([np.interp(t, r.times, r.settlement) for r in results]).T, height)


def auxiliary_verticals(model):
    """The kinks in the outline of the fill and in the soil below it, and the middle of every part in between. Parts that
    are wide compared with the depth of the soil get a point near both ends instead, because the middle no longer feels
    the ends."""
    e = 1e-3
    corners = np.unique([p[0] for f in _fills(model) for p in f.points])
    corners = corners[np.r_[True, np.diff(corners) > 4 * e]]
    total = lambda x: sum(_shape(f.points, 0.0, x)[0] for f in _fills(model))
    left2, left, right, right2 = (total(corners + k * e) for k in (-2, -1, 1, 2))
    kink = (abs(right - left) > 0.02) | (abs((right2 - right) - (left - left2)) > 1e-3 * e)
    kink[[0, -1]] = True
    kinks = corners[kink]
    soil = [x for x in model.profile.corners if kinks[0] < x < kinks[-1] and abs(kinks - x).min() > 0.1]
    kinks = np.unique(np.r_[kinks, soil])
    reach = 0.75 * np.max(level_at(model.profile.ground_level, kinks) - level_at(model.profile.layers[-1].bottom, kinks))
    points = set(kinks.tolist())
    for a, b in zip(kinks[:-1], kinks[1:]):
        points |= {(a + b) / 2} if b - a <= 2 * reach else {a + reach, b - reach}
    return sorted(points)


# ---------------------------------------------------------------- Helpers

def _fills(model):
    return [load for load in model.loads if load.type == "polygon"]


def _shape(points, ground_level, x):
    """Thickness of a polygon and height of its underside above ground level, at every x."""
    p = np.array(points, dtype=float) - [0, ground_level]
    q = np.roll(p, -1, axis=0)
    slanted = p[:, 0] != q[:, 0]
    p, q = p[slanted], q[slanted]
    x = np.asarray(x)[:, None]
    low, high = np.minimum(p[:, 0], q[:, 0]), np.maximum(p[:, 0], q[:, 0])
    y = p[:, 1] + (x - p[:, 0]) / (q[:, 0] - p[:, 0]) * (q[:, 1] - p[:, 1])
    y = np.sort(np.where((low <= x) & (x < high), y, np.inf), axis=1)
    y = np.where(np.isfinite(y), y, 0.0)
    return y[:, 1::2].sum(axis=1) - y[:, ::2].sum(axis=1), y[:, 0]


def _monotone(x, y, at):
    """Monotone cubic interpolation (Fritsch-Butland) of y [row, x]: smooth, and no overshoot at a slope."""
    if len(x) == 2:
        return y[:, :1] + (at - x[0]) / (x[1] - x[0]) * (y[:, 1:] - y[:, :1])
    h, d = np.diff(x), np.diff(y, axis=1) / np.diff(x)
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    same = d[:, :-1] * d[:, 1:] > 0
    safe = np.where(same, d[:, :-1], 1.0), np.where(same, d[:, 1:], 1.0)
    inner = np.where(same, (w1 + w2) / (w1 / safe[0] + w2 / safe[1]), 0.0)

    def end(h0, h1, d0, d1):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        s = np.where(s * d0 <= 0, 0.0, s)
        return np.where((d0 * d1 <= 0) & (abs(s) > 3 * abs(d0)), 3 * d0, s)

    m = np.c_[end(h[0], h[1], d[:, 0], d[:, 1]), inner, end(h[-1], h[-2], d[:, -1], d[:, -2])]
    i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    s = (at - x[i]) / h[i]
    return (y[:, i] * (1 + 2 * s) * (1 - s) ** 2 + y[:, i + 1] * s**2 * (3 - 2 * s)
            + h[i] * (m[:, i] * s * (1 - s) ** 2 - m[:, i + 1] * s**2 * (1 - s)))
