# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Translates D-Settlement input (.sli text) to a Model2D per vertical.

Whatever our solver cannot do raises NotSupported; nothing is approximated silently.
"""
from __future__ import annotations

import re

import numpy as np

from . import _core, _submerging
from ._models import Drains, FillPolygon, Model2D, Settings, UniformLoad
from ._soil import Layer, Soil, SoilProfile


class NotSupported(ValueError):
    """This calculation uses something our solver cannot do."""


# -------------------------------------------------------------------- Reading

def section(text, name):
    m = re.search(rf"^\[{re.escape(name)}\]\s*\n(.*?)^\[END OF {re.escape(name)}\]", text, re.S | re.M | re.I)
    return m.group(1) if m else ""


def numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", text)]


def option(text, label):
    return next(int(r.split(":")[0]) for r in text.splitlines() if ":" in r and label in r)


def value(text, label):
    return next(float(r.split("=")[0]) for r in text.splitlines() if "=" in r and label in r.split("=", 1)[1])


def lines(text, name):
    """Curves per boundary or piezometric line: [[number, ...], ...]"""
    rows = [numbers(r.split("-")[0]) for r in section(text, name).splitlines()[1:] if r.strip()]
    i, out = 0, []
    while i < len(rows):
        n, i = int(rows[i + 1][0]), i + 2
        c = []
        while len(c) < n:
            c += [int(x) for x in rows[i]]
            i += 1
        out.append(c)
    return out


def read_input(s):
    """Reads the model choices from .sli text and refuses what our solver cannot do."""
    names = ("2D geometry", "consolidation", "model", "natural strain", "drains", "fit", "probabilistic",
             "horizontal", "secondary swelling")
    m = dict(zip(names, [int(r.split(":")[0]) for r in section(s, "MODEL").splitlines() if ":" in r]))
    if not m["2D geometry"]:
        raise NotSupported("1D input without geometry")
    if m["consolidation"] != 0:
        raise NotSupported("Terzaghi consolidation")
    if m["model"] != 1:
        raise NotSupported({0: "NEN-Koppejan", 2: "a/b/c isotachs (natural strain)"}[m["model"]])
    if m["natural strain"]:
        raise NotSupported("NEN-Bjerrum with natural strain")
    if m["horizontal"] or m["secondary swelling"]:
        raise NotSupported("horizontal displacements or secondary swelling")
    if m["fit"] or m["probabilistic"]:
        raise NotSupported("fit for settlement plate or probabilistic calculation")

    opt = section(s, "CALCULATION OPTIONS")
    if option(opt, "Maintain profile"):
        raise NotSupported("maintain profile")
    if option(opt, "Imaginary surface"):
        raise NotSupported("imaginary surface")
    if int(numbers(section(s, "WATER LOADS"))[0]):
        raise NotSupported("water loads (changing piezometric level)")
    return s, m, opt


# ---------------------------------------------------------------- Translating

def soils(s):
    out = {}
    for block in re.findall(r"^\[SOIL\]\s*\n(.*?)^\[END OF SOIL\]", s, re.S | re.M):
        name, *rest = block.splitlines()
        out[name.strip()] = dict(r.strip().split("=", 1) for r in rest if "=" in r)
    return out


def make_model(s, m, opt, x) -> Model2D:
    """Translates one vertical. Each vertical gets its own model, because layers may slope in D-Settlement."""
    points = {int(p[0]): p[1:3] for p in map(numbers, section(s, "POINTS").splitlines()[1:]) if p}
    curves = {i + 1: c for i, c in enumerate(lines(s, "CURVES"))}

    def height(line):
        p = np.array([points[q] for c in line for q in curves[c]])
        p = p[np.argsort(p[:, 0], kind="stable")]
        return float(np.interp(x, p[:, 0], p[:, 1]))

    boundary = [height(b) for b in lines(s, "BOUNDARIES")]
    pl = [height(b) for b in lines(s, "PIEZO LINES")]
    phreatic = pl[int(numbers(section(s, "PHREATIC LINE"))[0]) - 1]
    gw = numbers(section(s, "WATER"))[0]
    ground = max(boundary)
    t0 = value(opt, "Reference time")

    materials, layers, heads = soils(s), [], []
    rows = [r.strip() for r in section(s, "LAYERS").splitlines()[1:] if r.strip()]
    for i in range(0, len(rows), 6):
        pt, pb, bt, bb = (int(r.split()[0]) for r in rows[i + 2:i + 6])
        soil, top, bottom = materials[rows[i + 1]], boundary[bt], boundary[bb]
        thickness = top - bottom
        if thickness < 1e-6:
            continue
        f = lambda k: float(soil["Soil" + k])
        if 99 in (pt, pb):
            raise NotSupported("piezometric line 99")
        if f("CompRatio"):
            RR, CR, Ca = f("RRatio"), f("CRatio"), f("Ca")
        else:
            e = 1 + f("InitialVoidRatio")
            RR, CR, Ca = f("CrIndex") / e, f("CcIndex") / e, f("Ca")
        kw = {}
        if f("UseEquivalentAge"):
            kw["OCR"] = max(1.0, (f("EquivalentAge") / t0) ** (Ca / (CR - RR)))
        elif f("PreconIsotacheType") == 0:
            kw["OCR"] = f("OCR")
        elif f("PreconIsotacheType") == 2:
            kw["POP"] = f("POP")
        else:
            kw["sigma_p"] = f("Pc")
        if f("Drained"):
            kw["drained"] = True
        elif f("StorageType") == 0:
            kw.update(cv=f("Cv"), ch=f("Cv") * f("PermeabilityHorFactor"))
        else:
            raise NotSupported("permeability as input instead of cv")
        heads.append((top, pl[pt - 1], pl[pb - 1]))
        if abs(pl[pb - 1] - pl[pt - 1]) > 1e-6 and top > phreatic + 1e-6:
            raise NotSupported("piezometric difference in a layer that is partly dry")
        # A piezometric difference over the layer changes σ' linearly; that equals an adjusted unit weight under water
        gamma_sat = f("GamWet") - gw * (pl[pb - 1] - pl[pt - 1]) / thickness
        layers.append((top, bottom, dict(name=rows[i + 1], gamma_sat=gamma_sat, gamma_nat=f("GamDry"),
                                 RR=RR, CR=max(CR, RR), Ca=max(Ca, 1e-7), t0=t0, **kw)))
    layers = sorted(layers, key=lambda l: -l[0])
    if not layers:
        raise NotSupported("no layers at this vertical")
    # The pore pressure must be continuous: from the phreatic level down, without jumps
    above = phreatic
    for _, h_top, h_bottom in sorted(heads, reverse=True):
        if abs(h_top - above) > 1e-6:
            raise NotSupported("jump in piezometric level between two layers")
        above = h_bottom

    # Fill: D-Settlement gives the top; the underside is the ground surface or the lift below
    def function(p):
        """Tilts vertical edges very slightly, so that y is a function of x."""
        p = np.array(p, dtype=float)
        for k in np.flatnonzero(np.diff(p[:, 0]) == 0):
            p[(k + 1 if k == 0 else k), 0] += 1e-6 if k == 0 else -1e-6
        return p

    at = lambda p, q: np.interp(q, p[:, 0], p[:, 1])
    surface = function(sorted(points[q] for c in max(lines(s, "BOUNDARIES"), key=height) for q in curves[c]))
    block = [r for r in section(s, "NON-UNIFORM LOADS").splitlines()[1:] if r.strip()]
    lifts, i = [], 0
    while i < len(block):
        time = numbers(block[i + 1].split("=")[0])
        n = int(numbers(block[i + 2])[0])
        lifts.append((time, function([numbers(r.split("=")[0]) for r in block[i + 3:i + 3 + n]])))
        i += 3 + n
    under, fills = surface, []  # fills: (start, end, points relative to the local surface, gamma_nat, gamma_sat)
    for (t1, g_nat, g_sat, temporary, t2), upper in sorted(lifts, key=lambda l: l[0][0]):  # stack in order of time
        xs = np.unique(np.r_[upper[:, 0], under[:, 0]])
        xs = xs[(xs >= upper[0, 0]) & (xs <= upper[-1, 0])]
        thickness = np.maximum(0, at(upper, xs) - at(under, xs))
        y = np.maximum(0, at(under, xs) - at(surface, xs))  # height above the local ground surface
        fills.append((t1, t2 if temporary else np.inf, [*zip(xs, y + thickness)] + [*zip(xs, y)][::-1], g_nat, g_sat))
        every = np.unique(np.r_[xs, under[:, 0]])
        under = np.c_[every, np.maximum(at(under, every), np.interp(every, *upper.T, left=-np.inf, right=-np.inf))]

    # Other loads: name, type, and then one or two rows of numbers
    uniform, i = [], 0
    rows = [r for r in section(s, "OTHER LOADS").splitlines()[1:] if r.strip()]
    while i < len(rows):
        kind = int(rows[i + 1].split(":")[0])
        row = numbers(rows[i + 2].split("=")[0])
        if kind == 3:  # uniform
            t1, g, hh, level = row
            if level < ground - 1e-6:
                raise NotSupported("uniform load below ground level")
            uniform.append((t1, g * hh))
            i += 3
        elif kind == 0:  # trapeziform
            t1, g, hh = row
            xl, xm, xr, xp, yp = numbers(rows[i + 3].split("=")[0])
            y = max(0.0, yp - ground)
            corners = [(xp, y), (xp + xl, y + hh), (xp + xl + xm, y + hh), (xp + xl + xm + xr, y)]
            fills.append((t1, np.inf, corners, g, g))
            if option(opt, "Submerging"):
                raise NotSupported("trapeziform load with submerging")
            i += 4
        else:
            raise NotSupported("circular, rectangular or tank load")

    submerging = bool(option(opt, "Submerging"))
    if any(l[0] < 0 for l in fills) and submerging:
        raise NotSupported("initial load that submerges")
    if any(l[0] < 0 for l in fills):
        raise NotSupported("fill as initial load")
    if fills and option(opt, "Stress distribution soil") == 1:
        raise NotSupported("stress distribution according to Boussinesq")
    if fills and option(opt, "Stress distribution loads") == 1:
        raise NotSupported("stress distribution inside the fill; set stress_distribution_loads to NONE")

    drains = None
    if m["drains"]:
        d = section(s, "VERTICAL DRAIN")
        kind = option(d, "Flow type")  # 0 = strip, 1 = column, 2 = sand wall
        if kind == 2:
            raise NotSupported("sand walls")
        if [int(r.split(":")[0]) for r in d.splitlines() if "Flow type" in r][-1]:
            raise NotSupported("drains with enforced underpressure")
        if value(d, "leftmost") <= x <= value(d, "rightmost"):
            if abs(value(d, "Phreatic level in drain") - phreatic) > 0.01:
                raise NotSupported("water level in the drain differs from the phreatic level")
            if int(value(d, "Grid")) not in (0, 1):
                raise NotSupported("drains without a grid (choose triangular or square)")
            width, thickness = value(d, "Width"), value(d, "Thickness")
            drains = Drains(spacing=value(d, "Center to center"), bottom=value(d, "Bottom position"),
                            pattern=("triangular", "square")[int(value(d, "Grid"))],
                            diameter=2 * (width + thickness) / np.pi if kind == 0 else value(d, "Diameter"),
                            start=value(d, "Start of drainage"))

    initial = sum(q for t1, q in uniform if t1 < 0)
    total = ground - layers[-1][1]
    return Model2D(
        profile=SoilProfile(ground_level=ground, groundwater_level=phreatic,
                            layers=[_layer(top, bottom, l, initial, gw) for top, bottom, l in layers],
                            top_drained=True,  # with Darcy, D-Settlement always drains at ground level
                            bottom_drained=bool(option(opt, "boundaries bottom"))),
        loads=[*(FillPolygon(start=a, end=b, points=[(q, ground + y) for q, y in p],
                             soil=Soil(name=f"fill {g_nat:g}/{g_sat:g}", gamma_nat=g_nat, gamma_sat=g_sat))
                 for a, b, p, g_nat, g_sat in fills if np.ptp([y for _, y in p]) > 0),
               *(UniformLoad(start=t1, q=q) for t1, q in uniform if t1 >= 0)],
        drains=drains, verticals=[x], initial_load=initial, submerging=submerging, gamma_water=gw,
        settings=Settings(cell_size=min(0.1, total / 20), max_cell_size=max(0.5, total / 20)))


def calculate(s, m, opt, times, settings: Settings | None = None) -> dict:
    """Calculates all verticals: {x: (model, Result1D)}. The submerging of the fill is shared by all verticals."""
    def model_at(x):
        model = make_model(s, m, opt, x)
        return model.model_copy(update={"settings": settings}) if settings else model

    models = {x: model_at(x) for x in verticals(s)}
    loaded = next((model for model in models.values() if model.loads), None)
    sinking = _submerging.calculate(loaded, times, model_at) if loaded else None
    return {x: (model, _core.run(model, times, x, sinking)) for x, model in models.items()}


def _layer(top, bottom, l, initial_load, gamma_water):
    if "sigma_p" in l:  # fixed preconsolidation stress: only for thin samples (σ'0 almost constant)
        thickness = top - bottom
        if thickness > 0.1:
            raise NotSupported("fixed preconsolidation stress in a thick layer")
        s0 = initial_load + (l["gamma_sat"] - gamma_water) * thickness / 2
        l = {k: v for k, v in l.items() if k != "sigma_p"} | {"OCR": max(1.0, l["sigma_p"] / s0)}
    return Layer(soil=Soil(**l), bottom=bottom)


def verticals(s):
    """x of the verticals."""
    return [numbers(r.split("=")[0])[0] for r in section(s, "VERTICALS").splitlines()[1:] if r.strip()]


def default_times(s, opt):
    """Moments of loading, residual times and a logarithmic series up to the end."""
    end = value(opt, "End of consolidation")
    block = section(s, "NON-UNIFORM LOADS") + section(s, "OTHER LOADS")
    moments = [numbers(r.split("=")[0]) for r in block.splitlines() if "= Time" in r]
    moments = [m[0] for m in moments] + [m[4] for m in moments if len(m) == 5 and m[3]]
    residual = [numbers(r)[0] for r in section(s, "RESIDUAL TIMES").splitlines()[1:] if r.strip()]
    t = np.unique(np.r_[0.0, np.geomspace(0.1, end, 50), end, moments, residual])
    return t[(t >= 0) & (t <= end)]
