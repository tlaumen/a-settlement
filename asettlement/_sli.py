# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Translates D-Settlement input (.sli text) to a Model2D per vertical.

Whatever our solver cannot do raises NotSupported, except an excavation: the top of a fill below ground level counts as zero.
"""
from __future__ import annotations

import re

import numpy as np

from . import _core, _submerging
from ._loads import pieces
from ._models import Drains, FillPolygon, Model2D, Settings, StripLoad, UniformLoad
from ._soil import HeadAtX, Layer, LayerHead, Soil, SoilProfile, _head_lines, corners, level_at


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
    """Translates the cross-section, for the vertical at x. Each vertical has its own model, because drains may be present
    in a part of the cross-section only."""
    points = {int(p[0]): p[1:3] for p in map(numbers, section(s, "POINTS").splitlines()[1:]) if p}
    curves = {i + 1: c for i, c in enumerate(lines(s, "CURVES"))}

    def function(p):
        """Tilts vertical edges very slightly, so that y is a function of x."""
        p = np.array(p, dtype=float)
        for k in np.flatnonzero(np.diff(p[:, 0]) == 0):
            p[(k + 1 if k == 0 else k), 0] += 1e-6 if k == 0 else -1e-6
        return p

    def line(numbers_of_curves):
        """A boundary or piezometric line as a Line."""
        p = sorted((points[q] for c in numbers_of_curves for q in curves[c]), key=lambda q: q[0])
        p = [q for i, q in enumerate(p) if i == 0 or q != p[i - 1]]
        return p[0][1] if len({y for _, y in p}) == 1 else tuple((float(a), float(b)) for a, b in function(p))

    boundary = [line(b) for b in lines(s, "BOUNDARIES")]
    pl = [_water(line(b)) for b in lines(s, "PIEZO LINES")]
    phreatic = pl[int(numbers(section(s, "PHREATIC LINE"))[0]) - 1]
    gw = numbers(section(s, "WATER"))[0]
    ground = boundary[-1]  # D-Settlement numbers the boundaries from bottom to top
    highest = max(y for _, y in ground) if isinstance(ground, tuple) else ground
    t0 = value(opt, "Reference time")

    materials, layers = soils(s), []
    rows = [r.strip() for r in section(s, "LAYERS").splitlines()[1:] if r.strip()]
    for i in range(0, len(rows), 6):
        pt, pb, bt, bb = (int(r.split()[0]) for r in rows[i + 2:i + 6])
        soil = materials[rows[i + 1]]
        f = lambda k: float(soil["Soil" + k])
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
        layers.append((bt, bb, dict(name=rows[i + 1], gamma_sat=f("GamWet"), gamma_nat=f("GamDry"),
                                 RR=RR, CR=max(CR, RR), Ca=max(Ca, 1e-7), t0=t0, **kw), (pt, pb)))
    layers = sorted(layers, key=lambda l: -l[0])
    if [len(boundary) - 1, *(bb for _, bb, *_ in layers[:-1])] != [bt for bt, *_ in layers]:
        raise NotSupported("layers that do not lie on each other")
    layers = [(boundary[bt], boundary[bb], l, numbers) for bt, bb, l, numbers in layers]
    heads = _heads([(top, bottom, *lines) for top, bottom, _, lines in layers], pl, phreatic)

    # Fill: D-Settlement gives the top; the underside is the ground surface or the lift below
    at = lambda p, q: np.interp(q, p[:, 0], p[:, 1])
    surface = np.array(ground if isinstance(ground, tuple) else [(-1e6, ground), (1e6, ground)])
    block = [r for r in section(s, "NON-UNIFORM LOADS").splitlines()[1:] if r.strip()]
    lifts, i = [], 0
    while i < len(block):
        time = numbers(block[i + 1].split("=")[0])
        n = int(numbers(block[i + 2])[0])
        lifts.append((time, function([numbers(r.split("=")[0]) for r in block[i + 3:i + 3 + n]])))
        i += 3 + n
    under, fills = surface, []  # fills: (start, end, points, gamma_nat, gamma_sat)
    for (t1, g_nat, g_sat, temporary, t2), upper in sorted(lifts, key=lambda l: l[0][0]):  # stack in order of time
        xs = np.unique(np.r_[upper[:, 0], under[:, 0]])
        xs = xs[(xs >= upper[0, 0]) & (xs <= upper[-1, 0])]
        thickness = np.maximum(0, at(upper, xs) - at(under, xs))
        y = at(under, xs)
        fills.append((t1, t2 if temporary else np.inf, [*zip(xs, y + thickness)] + [*zip(xs, y)][::-1], g_nat, g_sat))
        every = np.unique(np.r_[xs, under[:, 0]])
        under = np.c_[every, np.maximum(at(under, every), np.interp(every, *upper.T, left=-np.inf, right=-np.inf))]

    # Other loads: name, type, and then one or two rows of numbers
    uniform, strips, i = [], [], 0
    submerging = bool(option(opt, "Submerging"))
    rows = [r for r in section(s, "OTHER LOADS").splitlines()[1:] if r.strip()]
    while i < len(rows):
        kind = int(rows[i + 1].split(":")[0])
        row = numbers(rows[i + 2].split("=")[0])
        if kind == 3:  # uniform
            t1, g, hh, level = row
            if level < highest - 1e-6:
                raise NotSupported("uniform load below ground level")
            uniform.append((t1, g * hh))
            i += 3
        elif kind == 0:  # trapeziform
            t1, g, hh = row
            xl, xm, xr, xp, yp = numbers(rows[i + 3].split("=")[0])
            y = [float(level_at(ground, q)) for q in (xp, *corners(ground), xp + xl + xm + xr) if xp <= q <= xp + xl + xm + xr]
            if max(y) - min(y) > 1e-3 or yp > y[0] + 1e-3:
                raise NotSupported("trapeziform load that does not lie on level ground")
            y = y[0]
            if xl == xr == 0 and (not submerging or 100 * gw < abs(g)):  # too thin to lose weight under water
                strips.append((t1, g * hh, xp, xp + xm))
                i += 4
                continue
            outline = [(xp, y), (xp + xl, y + hh), (xp + xl + xm, y + hh), (xp + xl + xm + xr, y)]
            fills.append((t1, np.inf, outline, g, g))
            if submerging:
                raise NotSupported("trapeziform load with submerging")
            i += 4
        else:
            raise NotSupported("circular, rectangular or tank load")

    if any(t1 < 0 for t1, *_ in strips):
        raise NotSupported("strip load as initial load")
    if any(l[0] < 0 for l in fills) and submerging:
        raise NotSupported("initial load that submerges")
    if any(l[0] < 0 for l in fills):
        raise NotSupported("fill as initial load")
    if (fills or strips) and option(opt, "Stress distribution soil") == 1:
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
    total = float(level_at(ground, x) - level_at(layers[-1][1], x))
    return Model2D(
        profile=SoilProfile(ground_level=ground, groundwater_level=phreatic,
                            layers=[_layer(top, bottom, l, head, phreatic, initial, gw, x)
                                    for (top, bottom, l, _), head in zip(layers, heads)],
                            heads={i: head for i, head in enumerate(heads) if head is not None},
                            top_drained=True,  # with Darcy, D-Settlement always drains at ground level
                            bottom_drained=bool(option(opt, "boundaries bottom"))),
        loads=[*(FillPolygon(start=a, end=b, points=p,
                             soil=Soil(name=f"fill {g_nat:g}/{g_sat:g}", gamma_nat=g_nat, gamma_sat=g_sat))
                 for a, b, p, g_nat, g_sat in fills if any(ua > la or ub > lb for *_, la, lb, ua, ub in pieces(p))),
               *(UniformLoad(start=t1, q=q) for t1, q in uniform if t1 >= 0),
               *(StripLoad(start=t1, q=q, x1=x1, x2=x2) for t1, q, x1, x2 in strips)],
        drains=drains, verticals=[x], initial_load=initial, submerging=submerging, gamma_water=gw,
        settings=Settings(cell_size=min(0.05, total / 20)))


def calculate(s, m, opt, end, settings: Settings | None = None, times=()) -> dict:
    """Calculates all verticals: {x: (model, Result1D)}; `times` are extra days to keep. The submerging of the fill is shared by all verticals."""
    def model_at(x):
        model = make_model(s, m, opt, x)
        return model.model_copy(update={"settings": settings}) if settings else model

    models = {x: model_at(x) for x in verticals(s)}
    loaded = next((model for model in models.values() if model.loads), None)
    sinking = _submerging.calculate(loaded, end, model_at) if loaded else None
    return {x: (model, _core.run(model, end, x, sinking, times)) for x, model in models.items()}


def _water(line):
    return tuple(HeadAtX(x=x, head=y) for x, y in line) if isinstance(line, tuple) else line


def _heads(layers, lines, phreatic):
    """The head per layer from the numbers of its piezometric lines: 0 = no pore pressure, 99 = linear between the lines
    above and below. None where the head is the phreatic level."""
    if not any(99 in layer[2:] for layer in layers):  # the lines themselves, which may slope
        line = lambda level, n: _water(level) if n == 0 else lines[n - 1]  # head = level gives no pore pressure
        pairs = [(line(top, pt), line(bottom, pb)) for top, bottom, pt, pb in layers]
        return [None if a == b == phreatic else a if a == b else LayerHead(top=a, bottom=b) for a, b in pairs]
    if any(isinstance(line, tuple) for line in [*lines, *(l for layer in layers for l in layer[:2])]):
        raise NotSupported("piezometric line 99 with sloping layers or lines")
    edges = [(level, number) for top, bottom, pt, pb in layers for level, number in ((top, pt), (bottom, pb))]
    known = [level if n == 0 else None if n == 99 else lines[n - 1] for level, n in edges]  # head = level gives u = 0
    out = []
    for i, (level, n) in enumerate(edges):
        head = known[i]
        if n == 99:
            a = next((j for j in reversed(range(i)) if edges[j][1] != 99), None)
            b = next((j for j in range(i, len(edges)) if edges[j][1] != 99), None)
            if a is None or b is None or 0 in (edges[a][1], edges[b][1]):
                raise NotSupported("piezometric line 99 without a line above and below it")
            (ya, _), (yb, _) = edges[a], edges[b]
            head = known[a] + (ya - level) / (ya - yb) * (known[b] - known[a])
        out.append(head)
    pairs = [(float(a), float(b)) for a, b in zip(out[::2], out[1::2])]
    same = lambda a, b: abs(a - b) < 1e-6
    return [None if same(a, phreatic) and same(b, phreatic) else a if same(a, b) else LayerHead(top=a, bottom=b) for a, b in pairs]


def _layer(top, bottom, l, head, phreatic, initial_load, gamma_water, x):
    if "sigma_p" in l:  # fixed preconsolidation stress: only for thin samples (σ'0 almost constant)
        thickness = float(level_at(top, x) - level_at(bottom, x))
        if thickness > 0.1:
            raise NotSupported("fixed preconsolidation stress in a thick layer")
        extra = 0 if head is None else np.mean([level_at(q, x) for q in _head_lines(head)]) - level_at(phreatic, x)
        s0 = initial_load + (l["gamma_sat"] - gamma_water) * thickness / 2 - gamma_water * extra
        l = {k: v for k, v in l.items() if k != "sigma_p"} | {"OCR": max(1.0, l["sigma_p"] / s0)}
    return Layer(soil=Soil(**l), bottom=bottom)


def verticals(s):
    """x of the verticals."""
    return [numbers(r.split("=")[0])[0] for r in section(s, "VERTICALS").splitlines()[1:] if r.strip()]


def end_of_calculation(opt):
    return value(opt, "End of consolidation")
