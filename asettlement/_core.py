# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""From model to solver: grid, initial stresses and the link to the Zig library through ctypes."""
from __future__ import annotations

import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np

from ._loads import moments, table
from ._result import History, Result1D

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


def run(model, times, x=0.0, sinking=None, history=True) -> Result1D:
    """Calculates one vertical of a Model1D or Model2D. `sinking` adds the weight loss of the fill beside it (2D).
    Without `history` only the given times are calculated."""
    t = np.atleast_1d(np.asarray(times, dtype=float)).copy()
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (t < 0).any() or (np.diff(t) < 0).any():
        raise ValueError("times must be finite, not negative and in ascending order")
    profile, drains, settings, gamma_w = model.profile, model.drains, model.settings, model.gamma_water
    layers, ground = profile.layers, profile.ground_level
    water = ground - profile.groundwater_level  # depth

    # Grid; z is the depth below ground level
    cells = [_cells(top - l.bottom, l.cell_size or settings.cell_size, settings.max_cell_size, settings.cell_growth)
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
    if (sigma0 <= 0).any():
        raise ValueError("the initial effective stress is not positive everywhere; check the unit weights")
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
    b_t, b_thickness, lift_loss, b_q, b_share = table(model.loads, z0, x, ground, gamma_w, model.submerging)
    jumps = np.unique(b_t[b_t < t[-1]])
    if sinking is not None:
        b_t, b_thickness, b_q, b_share = sinking.apply(model, x, z0, b_t, b_thickness, lift_loss, b_q, b_share)
    q_surface, share_surface = b_q[:, 0], b_share[:, 0]
    b_q, b_share = b_q[:, 1:].copy(), b_share[:, 1:].copy()

    # Extra times for a smooth history
    requested = t
    t = np.unique(np.r_[0.0, moments(jumps, t[-1]), jumps, t]) if history else t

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

    # History, with two points on a day the load jumps: just before and just after
    double = np.sort(np.r_[t, jumps])
    after = np.r_[False, np.diff(double) == 0]
    row = np.where(after, np.searchsorted(b_t, double, side="right"), np.searchsorted(b_t, double, side="left"))
    i, j = np.clip(row - 1, 0, len(b_t) - 1), np.clip(np.where(after, row - 1, row), 0, len(b_t) - 1)
    f = np.where(b_t[j] > b_t[i], (double - b_t[i]) / np.where(b_t[j] > b_t[i], b_t[j] - b_t[i], 1), 0)
    f = np.where(b_t[j] > b_t[i], f, (double >= b_t[j]) * 1.0)
    at = lambda a: a[i] + (f if a.ndim == 1 else f[:, None]) * (a[j] - a[i])
    thickness, s = at(b_thickness), np.interp(double, t, settlement)
    foot = np.cumsum(thickness, axis=1) - thickness
    sunk = (lift_loss * np.clip((s - water)[:, None] - foot, 0, thickness)).sum(axis=1) * model.submerging
    past = History(times=double, settlement=s, fill_height=thickness.sum(axis=1), surface_load=at(q_surface) - at(share_surface) * sunk)

    pick = np.searchsorted(t, requested) if history else slice(None)
    settlement, load, sigma, u, strain = (a[pick] for a in (settlement, load, sigma, u, strain))
    return Result1D(times=requested, history=past, settlement=settlement, load=load, levels=ground - z, cell_sizes=h,
                  layers=layers, cell_layers=tuple(np.repeat(np.arange(len(layers)), counts).tolist()), initial_stress=sigma0,
                  effective_stress=sigma, excess_pressure=u, strain=strain,
                  steps=out.steps, iterations=out.iterations, rejected_steps=out.rejected)
