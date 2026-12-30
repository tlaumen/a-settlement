# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Loads per cell, and their spreading according to Buisman. Here x is horizontal and z the depth below ground."""
from __future__ import annotations

import math

import numpy as np

from ._soil import corners, level_at


# ---------------------------------------------------------------- Spreading

def buisman(xa, xb, pa, pb, x, z):
    """Δσ at (x, z) from a pressure that runs linearly from pa (at xa) to pb (at xb).

    Buisman (concentration index 4) gives dσ = 3/4·p·cos³φ dφ per strip, with x' = x + z·tan φ. With
    p = A + B·tan φ this integrates exactly.
    """
    slope = (pb - pa) / (xb - xa)
    z = np.maximum(z, 1e-9)  # no stress above the load itself
    A, B = pa + slope * (x - xa), slope * z
    fa, fb = np.arctan2(xa - x, z), np.arctan2(xb - x, z)
    F = lambda f: 0.75 * A * (np.sin(f) - np.sin(f) ** 3 / 3) - 0.25 * B * np.cos(f) ** 3
    return F(fb) - F(fa)


def pieces(points, ground_level=0.0):
    """Cuts a polygon vertically at its corners: [(xa, xb, underside at xa, at xb, top at xa, at xb), ...]"""
    p = np.array(points, dtype=float) - [0, ground_level]
    edges = [(a, b) for a, b in zip(p, np.roll(p, -1, axis=0)) if a[0] != b[0]]
    out = []
    xs = np.unique(p[:, 0])
    if len(xs) < 2:
        raise ValueError("the polygon has no width")
    for xa, xb in zip(xs[:-1], xs[1:]):
        ys = []
        for a, b in edges:
            if min(a[0], b[0]) <= xa and max(a[0], b[0]) >= xb:
                y = lambda x: a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
                ys.append((y(xa), y(xb)))
        ys.sort(key=sum)
        for (la, lb), (ua, ub) in zip(ys[::2], ys[1::2]):
            if ua < la - 1e-9 or ub < lb - 1e-9:
                raise ValueError("the polygon intersects itself")
            out.append((xa, xb, la, lb, ua, ub))
    return out


def segments(points, ground_level, x=None):
    """The same as [(xa, xb, thickness at xa, thickness at xb, height of the underside), ...]. With x, a slanted underside
    is cut into short pieces that become wider away from x, because every piece spreads from one height."""
    out = []
    for xa, xb, la, lb, ua, ub in pieces(points, ground_level):
        cuts = np.array([xa, xb])
        if x is not None and abs(lb - la) > 1e-9:
            steps = 0.01 * 1.3 ** np.arange(math.ceil(math.log(max(abs(x - xa), abs(x - xb), 1) / 0.01) / math.log(1.3)))
            cuts = np.unique(np.clip(np.r_[xa, xb, x, x - steps, x + steps], xa, xb))
        f = (cuts - xa) / (xb - xa)
        under, top = la + f * (lb - la), ua + f * (ub - ua)
        d = top - under
        out += zip(cuts[:-1], cuts[1:], d[:-1], d[1:], (under[:-1] + under[1:]) / 2)
    return out


def thickness_at(segs, x):
    """Thickness at x; at a vertical edge the average of both sides."""
    left = sum(da + (x - xa) / (xb - xa) * (db - da) for xa, xb, da, db, _ in segs if xa < x <= xb)
    right = sum(da + (x - xa) / (xb - xa) * (db - da) for xa, xb, da, db, _ in segs if xa <= x < xb)
    return (left + right) / 2


# --------------------------------------------------------- Table for the solver

def _share(load, t, after):
    """Part of the load that is present on day t, just before or just after a change."""
    if not (load.start <= t < load.end if after else load.start < t <= load.end):
        return 0.0
    duration = getattr(load, "duration", 0.0)
    return min(1.0, (t - load.start) / duration) if duration else 1.0


def table(loads, z, x, ground_level, gamma_water, surface=None):
    """Load per cell at every moment it changes, with two rows (before, after) per moment.

    Returns (times, thickness of each lift at x, weight loss of each lift [kN/m³], load per cell [kPa], share of the
    weight loss per cell). The lifts run from bottom to top, because the lowest one sinks into the water first. The
    solver interpolates linearly between rows. `surface` is the ground surface as a Line, if it slopes.
    """
    fills, others = [], []  # (load, height of the underside, thickness, stress per cell) and (load, stress per cell)
    for load in loads:
        if load.type == "lift":
            fills.append((load, load.start, load.thickness, np.full_like(z, load.soil.gamma_nat * load.thickness)))
        elif load.type == "polygon":
            segs = segments(load.points, ground_level, x)
            q = sum(load.soil.gamma_nat * buisman(xa, xb, da, db, x, z + under) for xa, xb, da, db, under in segs)
            here = [under for xa, xb, _, _, under in segs if xa <= x <= xb]
            fills.append((load, min(here, default=0.0), thickness_at(segs, x), q))
        elif load.type == "strip":
            if surface is None:
                q = buisman(load.x1, load.x2, 1.0, 1.0, x, z)
            else:  # as a layer of 1 m on the sloping surface, that weighs 1 kN/m³
                xs = [load.x1, *(c for c in corners(surface) if load.x1 < c < load.x2), load.x2]
                ys = [float(level_at(surface, c)) for c in xs]
                band = [*zip(xs, ys), *((c, y + 1) for c, y in zip(reversed(xs), reversed(ys)))]
                q = sum(buisman(xa, xb, da, db, x, z + under) for xa, xb, da, db, under in segments(band, ground_level, x))
            others.append((load, load.q * q))
        else:
            others.append((load, np.full_like(z, load.q)))
    fills.sort(key=lambda f: f[1])  # infinitely wide lifts are stacked in order of time
    losses = [f.soil.gamma_nat - (f.soil.gamma_sat - gamma_water) for f, *_ in fills]

    moments = {m for load in loads for m in (load.start, load.start + getattr(load, "duration", 0.0), load.end)}
    times, thickness, q, spread = [], [], [], []
    for t in sorted(m for m in moments if math.isfinite(m)) or [0.0]:
        for after in (False, True):
            part = [_share(f, t, after) for f, *_ in fills]
            q_fill = sum((a * p for a, (*_, p) in zip(part, fills)), np.zeros_like(z))
            q_here = sum(a * f.soil.gamma_nat * d for a, (f, _, d, _) in zip(part, fills))  # without spreading
            times.append(t)
            thickness.append([a * d for a, (_, _, d, _) in zip(part, fills)])
            q.append(q_fill + sum((_share(load, t, after) * p for load, p in others), np.zeros_like(z)))
            # The loss under water spreads like the fill itself, but never exceeds the 1D value
            spread.append(np.minimum(1, q_fill / q_here) if q_here > 1e-9 else np.zeros_like(z))
    return np.array(times, float), np.array(thickness, float), np.array(losses, float), np.array(q), np.array(spread)


def moments(jumps, end):
    """Times that follow the settlement after every jump: 8 per decade, from 0.1 day."""
    out = []
    for a, b in zip(jumps, [*jumps[1:], max(end, jumps[-1])]):
        if b - a > 0.1:
            out.append(a + np.geomspace(0.1, b - a, 2 + math.ceil(8 * math.log10((b - a) / 0.1))))
    return np.concatenate(out) if out else np.array([])


def stored_times(model, end):
    """The days on which results are kept: every change (loads, drains), a series after each, and the end."""
    changes = {t for load in model.loads for t in (load.start, load.start + getattr(load, "duration", 0.0), load.end)}
    if model.drains:
        changes.add(model.drains.start)
    changes = np.unique([0.0, *(t for t in changes if t < end)])
    return np.unique(np.r_[changes, moments(changes, end), end])
