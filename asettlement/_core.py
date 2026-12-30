# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""From model to solver: grid, initial stresses and the link to the Zig library through ctypes."""
from __future__ import annotations

import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np

from ._loads import stored_times, table
from ._result import Result1D

_LN10 = math.log(10)
_DAY = 86400.0  # s
_ERRORS = {1: "out of memory", 2: "Newton does not converge", 3: "maximum number of steps reached"}
_NO_EFFECTIVE_STRESS = 4
_D = ct.POINTER(ct.c_double)


# The field order must match `Invoer` and `Uitvoer` in src/solver.zig
class _Input(ct.Structure):
    _fields_ = (
        [("n", ct.c_size_t)]
        + [(v, _D) for v in ("h", "sigma0", "sigma_p", "rr", "cr", "ca", "t0", "kv", "loss", "drained", "drain")]
        + [("t_drain", ct.c_double), ("top_drained", ct.c_int32), ("bottom_drained", ct.c_int32)]
        + [("n_b", ct.c_size_t), ("b_t", _D), ("n_lifts", ct.c_size_t)]
        + [(v, _D) for v in ("b_thickness", "lift_loss", "b_q", "b_share")]
        + [("h_dry", ct.c_double)]
        + [("submerging", ct.c_int32)]
        + [("n_out", ct.c_size_t), ("t_out", _D)]
        + [(v, ct.c_double) for v in ("gamma_w", "first_step", "tolerance")]
        + [("max_steps", ct.c_size_t)]
    )


class _Output(ct.Structure):
    _fields_ = ([(v, _D) for v in ("settlement", "load", "u", "strain", "sigma")]
                + [(v, ct.c_size_t) for v in ("steps", "iterations", "rejected")]
                + [("error_time", ct.c_double), ("error_cell", ct.c_size_t)])


def _load_library():
    name = {"win32": "asettlement.dll", "darwin": "libasettlement.dylib"}.get(sys.platform, "libasettlement.so")
    path = Path(__file__).with_name(name)
    if not path.exists():
        raise ImportError(f"{name} is missing; first run: python build.py")
    lib = ct.CDLL(str(path))
    lib.asettlement_bereken.argtypes = [ct.POINTER(_Input), ct.POINTER(_Output)]
    lib.asettlement_bereken.restype = ct.c_int32
    return lib


_lib = _load_library()


def _cells(thickness, size, max_size, growth):
    """Cell sizes of one layer. Uniform without max_size; otherwise `size` at both edges, growing by `growth`
    to at most max_size in the middle."""
    if max_size is None or max_size <= size:
        m = max(2, math.ceil(thickness / size - 1e-9))
        return np.full(m, thickness / m)
    half, d = [], size
    while sum(half) < thickness / 2 - 1e-9:
        half.append(d)
        d = min(d * growth, max_size)
    half = np.array(half) * (thickness / 2 / sum(half))  # make it fit exactly
    return np.r_[half, half[::-1]]


def _drain_mu(drains, z, length, kh):
    n = drains.influence_diameter / drains.diameter
    s = (drains.smear_diameter or drains.diameter) / drains.diameter
    well = math.pi * z * (2 * length - z) * kh / drains.discharge_capacity
    return math.log(n / s) + drains.smear_ratio * math.log(s) - 0.75 + well


def run(model, end, x=0.0, sinking=None, times=()) -> Result1D:
    """Calculates one vertical of a Model1D or Model2D up to day `end`. `sinking` adds the weight loss of the fill
    beside it (2D). `times` are extra days to keep; for comparisons that must not interpolate."""
    end = float(end)
    if not math.isfinite(end) or end <= 0:
        raise ValueError("end must be a positive number of days")
    t = np.unique(np.r_[stored_times(model, end), times])
    drains, settings, gamma_w = model.drains, model.settings, model.gamma_water
    profile, positions = model.profile._at(x)
    layers, ground = profile.layers, profile.ground_level
    water = ground - profile.groundwater_level  # depth

    # Grid, fine at the edges of the layers and at kinks in the head; z is the depth below ground level
    parts = profile._head_parts()
    cells = [np.concatenate([_cells(a - b, l.cell_size or settings.cell_size, settings.max_cell_size, settings.cell_growth)
                             for _, a, b, *_ in parts if b >= l.bottom and a <= top])
             for top, l in zip(profile.tops, layers)]
    counts = [len(c) for c in cells]
    per_cell = lambda f: np.repeat([float(f(l.soil)) for l in layers], counts)
    h = np.concatenate(cells)
    bottom = np.cumsum(h)
    top = bottom - h
    z = bottom - h / 2

    # Initial effective stress in the cell centres
    g_sat = per_cell(lambda l: l.gamma_sat)
    g_nat = per_cell(lambda l: l.gamma_sat if l.gamma_nat is None else l.gamma_nat)
    weight = lambda a, b: (g_nat * np.clip(np.minimum(b, water) - a, 0, None)
                           + (g_sat - gamma_w) * np.clip(b - np.maximum(a, water), 0, None))
    own = weight(top, bottom)
    sigma0 = model.initial_load + np.cumsum(own) - own + weight(top, z)
    # Another head than the groundwater level changes the pore pressure below it, but never to a negative value
    level = ground - z
    part = np.minimum(np.searchsorted([-b for _, _, b, *_ in parts], z - ground), len(parts) - 1)
    above, below, head_above, head_below = np.array([p[1:] for p in parts]).T[:, part]
    above = np.where(below < profile.groundwater_level, np.minimum(above, profile.groundwater_level), above)
    head = head_above + (above - level) / (above - below) * (head_below - head_above)
    hydrostatic = gamma_w * (profile.groundwater_level - level)
    sigma0 += np.where((hydrostatic > 0) & (head != profile.groundwater_level),
                       hydrostatic - np.maximum(0, gamma_w * (head - level)), 0)
    if (sigma0 <= 0).any():
        raise ValueError(f"the initial effective stress is not positive at level {level[np.argmax(sigma0 <= 0)]:.2f} m; "
                         "check the unit weights and the hydraulic heads")
    sigma_p = np.where(per_cell(lambda l: l.OCR is not None),
                       sigma0 * per_cell(lambda l: l.OCR or 1), sigma0 + per_cell(lambda l: l.POP or 0))

    # Permeability from cv, so that cv = k·σ'·ln(10) / (γw·CR) is constant beyond the preconsolidation stress.
    # There ε = ε_p + CR·log(σ'/σp), so k ~ 1/σ' follows from k = k0·10^(-ε/CR).
    drained = per_cell(lambda l: l.drained)
    rr, cr = per_cell(lambda l: l.RR), per_cell(lambda l: l.CR)
    cv = _DAY * per_cell(lambda l: math.inf if l.drained else l.cv)
    to_k0 = gamma_w * cr / _LN10 / sigma_p * (sigma_p / sigma0) ** (rr / cr)
    ch = _DAY * per_cell(lambda l: 0 if l.drained else l.cv if l.ch is None else l.ch)
    kh = ch * to_k0

    # Drains: only the part of a cell above the drain tip counts
    drain = np.zeros_like(h)
    if drains is not None:
        length = ground - drains.bottom
        part = np.clip((length - top) / h, 0, 1)
        mu = _drain_mu(drains, np.minimum(z, length), length, kh)
        drain = part * 8 * kh / (gamma_w * drains.influence_diameter**2 * mu)

    loss = g_nat - (g_sat - gamma_w)
    if model.submerging and (loss[top < water] < 0).any():
        raise ValueError("gamma_nat of a layer is less than its weight under water")

    # The first column is the ground surface; the solver only gets the cells
    z0 = np.r_[1e-6, z]
    b_t, b_thickness, lift_loss, b_q, b_share = table(model.loads, z0, x, ground, gamma_w,
                                                       model.profile.ground_level if model.profile.corners else None)
    if sinking is not None:
        b_t, b_thickness, b_q, b_share = sinking.apply(model, x, ground, z0, b_t, b_thickness, lift_loss, b_q, b_share)
    q_surface, share_surface = b_q[:, 0], b_share[:, 0]
    b_q, b_share = b_q[:, 1:].copy(), b_share[:, 1:].copy()

    arrays = dict(h=h, sigma0=sigma0, sigma_p=sigma_p, rr=rr, cr=cr, ca=per_cell(lambda l: l.Ca),
                  t0=per_cell(lambda l: l.t0), kv=cv * to_k0, loss=loss, drained=drained, drain=drain,
                  b_t=b_t, b_thickness=b_thickness, lift_loss=lift_loss, b_q=b_q, b_share=b_share, t_out=t)
    ptr = lambda a: a.ctypes.data_as(_D)
    inp = _Input(n=len(h), n_b=len(b_t), n_lifts=len(lift_loss), n_out=len(t), t_drain=drains.start if drains else 0.0,
                 top_drained=profile.top_drained, bottom_drained=profile.bottom_drained, submerging=model.submerging,
                 h_dry=water, gamma_w=gamma_w, first_step=settings.first_step, tolerance=settings.tolerance,
                 max_steps=settings.max_steps, **{k: ptr(v) for k, v in arrays.items()})
    settlement, load = np.zeros(len(t)), np.zeros(len(t))
    u, strain, sigma = (np.zeros((len(t), len(h))) for _ in range(3))
    out = _Output(ptr(settlement), ptr(load), ptr(u), ptr(strain), ptr(sigma))

    code = _lib.asettlement_bereken(ct.byref(inp), ct.byref(out))
    if code == _NO_EFFECTIVE_STRESS:
        i = out.error_cell
        layer = layers[np.searchsorted(np.cumsum(counts), i, side="right")]
        where = f"at level {ground - z[i]:.2f} m in {layer.soil.name!r}" + (f", x = {x:g}" if hasattr(model, "verticals") else "")
        raise RuntimeError(f"the soil loses its effective stress on day {out.error_time:.4g} {where}: the excess pore pressure "
                           "there equals the total stress, so the ground heaves and no equilibrium exists. Load more slowly, "
                           "or add drains")
    if code:
        raise RuntimeError(f"calculation failed: {_ERRORS.get(code, code)}")

    # Fill and load at ground level, on a day of change just before it
    j = np.clip(np.searchsorted(b_t, t, side="left"), 0, len(b_t) - 1)
    i = np.maximum(j - 1, 0)
    width = b_t[j] - b_t[i]
    f = np.where(width > 0, np.clip((t - b_t[i]) / np.where(width > 0, width, 1), 0, 1), 1)
    at = lambda a: a[i] + (f if a.ndim == 1 else f[:, None]) * (a[j] - a[i])
    thickness = at(b_thickness)
    foot = np.cumsum(thickness, axis=1) - thickness
    sunk = (lift_loss * np.clip((settlement - water)[:, None] - foot, 0, thickness)).sum(axis=1) * model.submerging

    return Result1D(times=t, settlement=settlement, fill_height=thickness.sum(axis=1),
                  surface_load=at(q_surface) - at(share_surface) * sunk, bottom_load=load, levels=ground - z, cell_sizes=h,
                  layers=model.profile.layers, cell_layers=tuple(np.repeat(positions, counts).tolist()), initial_stress=sigma0,
                  effective_stress=sigma, excess_pressure=u, strain=strain,
                  steps=out.steps, iterations=out.iterations, rejected_steps=out.rejected)
