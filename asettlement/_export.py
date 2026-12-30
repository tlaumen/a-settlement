# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Builds a GEOLib DSettlementModel from our own input: the reverse of _sli.py.

Whatever D-Settlement or GEOLib cannot express raises NotSupported; nothing is approximated silently.
"""
from __future__ import annotations

import math
import warnings
from datetime import timedelta

import numpy as np

from ._models import FillPolygon, Model1D, Model2D
from ._sli import NotSupported
from ._soil import corners, level_at

_HEAVY = 1000.0  # [kN/m³] pressures become a very thin, heavy load, like in the benchmarks of D-Settlement


def create(model: Model1D | Model2D, end) -> "DSettlementModel":
    try:
        from geolib.geometry import Point
        from geolib.models import DSettlementModel
    except ImportError as e:
        raise ImportError('to_dsettlement needs GEOLib: pip install "a-settlement[geolib]"') from e
    from geolib.models.dsettlement import internal
    from geolib.models.dsettlement.loads import TrapeziformLoad, UniformLoad

    end = _day(end, "end")
    if not 1 <= end <= 100_000:
        raise NotSupported("end must be between 1 and 100,000 days")
    profile = model.profile
    if not profile.top_drained:
        raise NotSupported("an undrained top; with Darcy, D-Settlement always drains at ground level")
    if len({layer.soil.t0 for layer in profile.layers}) > 1:
        raise NotSupported("different t0 per layer; D-Settlement has one reference time")
    if isinstance(model, Model1D):
        model = _wide(model)
    # Our own calculation also ignores what happens on or after the last day
    loads = [load for load in model.loads if load.start < end]
    drains = model.drains if model.drains and model.drains.start < end else None

    dm = DSettlementModel()
    dm.set_model(internal.SoilModel.NEN_BJERRUM, internal.ConsolidationModel.DARCY, True, internal.StrainType.LINEAR,
                 drains is not None, False, False, False, False)
    boundary = internal.DispersionConditionLayerBoundary
    dm.set_any_calculation_options(
        precon_pressure_within_layer=internal.PreconPressureWithinLayer.VARIABLE_CORRECTION_ALL_T,
        is_submerging=model.submerging,
        iteration_stop_criteria_submerging=0.1,
        dispersion_conditions_layer_boundaries_top=boundary.DRAINED,
        dispersion_conditions_layer_boundaries_bottom=boundary.DRAINED if profile.bottom_drained else boundary.UNDRAINED,
        stress_distribution_soil=internal.StressDistributionSoil.BUISMAN,
        stress_distribution_loads=internal.StressDistributionLoads.NONE,
        end_of_consolidation=end,
        reference_time=profile.layers[0].soil.t0,
    )
    dm.input.water = model.gamma_water

    # From well to the left of everything to well to the right
    ground = profile.ground_level
    places = np.array([*model.verticals, *(x for load in loads for x in _places(load)), *profile.corners])
    highest = float(np.max(level_at(ground, places)))
    margin = 1 + highest - float(np.min(level_at(profile.layers[-1].bottom, places)))
    left, right = math.floor(places.min() - margin), math.ceil(places.max() + margin)
    at = lambda x, level: Point(x=x, y=0, z=level)
    rounded = lambda level, what: tuple((_mm(x, f"x of {what}"), _mm(float(level_at(level, x)), what))
                                        for x in (left, *corners(level), right))
    line = lambda level, what: [at(x, y) for x, y in rounded(level, what)]
    names = _soil_names([layer.soil for layer in profile.layers])
    for soil, name in names.items():
        dm.add_soil(_soil(soil, name))
    # D-Settlement knows the head at the top and bottom of a layer, so a layer is divided where the head has a kink
    if profile.corners and isinstance(profile.heads, tuple) and profile.heads:
        raise NotSupported("heads at fixed levels in sloping layers; give the heads per layer")
    parts = profile._head_parts()
    levels = [(ground, "ground level"), *((p[2], f"bottom of {p[0].soil.name!r}") for p in parts)]
    # From bottom to top, like D-Settlement itself; otherwise GEOLib renumbers the boundaries while writing, but not always in the layers
    edges = [dm.add_boundary(line(*level)) for level in reversed(levels)][::-1]
    water = dm.add_head_line(line(profile.groundwater_level, "groundwater level"), is_phreatic=True)
    lines = {rounded(profile.groundwater_level, "groundwater level"): water}
    for (layer, *_, head_top, head_bottom), top, bottom in reversed(list(zip(parts, edges, edges[1:]))):
        head_top, head_bottom = (rounded(head, f"head in {layer.soil.name!r}") for head in (head_top, head_bottom))
        for head in (head_top, head_bottom):
            if head not in lines:
                lines[head] = dm.add_head_line([at(x, y) for x, y in head])
        dm.add_layer(boundary_top=top, boundary_bottom=bottom, material_name=names[layer.soil],
                     head_line_top=lines[head_top], head_line_bottom=lines[head_bottom])
    dm.set_verticals([at(x, 0) for x in model.verticals])
    if drains is not None:
        if isinstance(profile.groundwater_level, tuple):
            raise NotSupported("drains with a sloping groundwater level; D-Settlement has one water level in the drains")
        dm.set_vertical_drain(_drains(drains, left, right, profile.groundwater_level))

    fills = [load for load in loads if load.type == "polygon"]
    for i, (fill, top) in enumerate(_stack(fills, ground), 1):
        temporary = fill.end < end
        dm.add_non_uniform_load(
            f"{_text(fill.soil.name, 20)} {i}", [at(x, y) for x, y in top], _time(fill.start, "the start of a fill"),
            fill.soil.gamma_nat, fill.soil.gamma_sat, _time(fill.end, "the end of a fill") if temporary else None)

    def pressure(name, start, q, x1=None, x2=None):
        if q:
            weight, height = math.copysign(_HEAVY, q), abs(q) / _HEAVY
            load = (UniformLoad(gamma=weight, height=height) if x1 is None else
                    TrapeziformLoad(gamma=weight, height=height, xl=0, xm=x2 - x1, xr=0))
            level = highest
            if x1 is not None:
                levels = level_at(ground, np.array([x1, *(x for x in corners(ground) if x1 < x < x2), x2]))
                if np.ptp(levels) > 1e-3:
                    raise NotSupported("a strip load on sloping ground")
                level = float(levels[0])
            dm.add_other_load(name, start, at(x1 or 0.0, level), load)

    pressure("initial load", timedelta(days=-1), model.initial_load)
    for i, load in enumerate((load for load in loads if load.type != "polygon"), 1):
        where = (load.x1, load.x2) if load.type == "strip" else ()
        pressure(f"{load.type} {i}", _time(load.start, "the start of a load"), load.q, *where)
        if load.end < end:  # these loads cannot be temporary, so an equal negative load removes it
            pressure(f"{load.type} {i} removed", _time(load.end, "the end of a load"), -load.q, *where)
    return dm


def _wide(model: Model1D) -> Model2D:
    """The 1D form of D-Settlement has no fill of soil and GEOLib cannot write it. So the lifts become very wide fills:
    at 20 times the depth on both sides, Buisman differs less than 0.001 % from infinitely wide."""
    if any(load.type == "lift" and load.duration for load in model.loads):
        raise NotSupported("a lift with a duration; divide it into lifts that are placed at once")
    lifts = sorted((load for load in model.loads if load.type == "lift"), key=lambda load: load.start)
    ground = level = model.profile.ground_level
    half = math.ceil(20 * (ground - model.profile.layers[-1].bottom + sum(lift.thickness for lift in lifts)))
    fills = []
    for lift in lifts:
        top = level + lift.thickness
        fills.append(FillPolygon(soil=lift.soil, start=lift.start, end=lift.end,
                                 points=[(-half, level), (-half, top), (half, top), (half, level)]))
        level = top
    data = {name: getattr(model, name) for name in type(model).model_fields if name != "loads"}
    return Model2D(**data, loads=[*fills, *(load for load in model.loads if load.type == "uniform")], verticals=[0.0])


def _places(load):
    return [x for x, _ in load.points] if load.type == "polygon" else [load.x1, load.x2] if load.type == "strip" else []


# ------------------------------------------------------------------------ Fill

def _stack(fills, ground):
    """[(fill, top line), ...] in order of time. D-Settlement only knows the top line: every fill rests on the ground or
    on the fills before it. So the underside of our polygons must follow that surface."""
    done = []
    for fill in sorted(fills, key=lambda f: (f.start, min(y for _, y in f.points))):
        low, top = _lines(fill)
        for other, line in done:
            if other.end <= fill.start and line[0, 0] < top[-1, 0] and top[0, 0] < line[-1, 0]:
                raise NotSupported("a fill placed where an earlier one has been removed")
        lines = [top, low, *(line for _, line in done)]
        xs = np.unique(np.concatenate([*(line[:, 0] for line in lines), corners(ground)]))
        xs = xs[(xs >= top[0, 0]) & (xs <= top[-1, 0])]
        a, b = xs[:-1], xs[1:]
        x = np.concatenate([a + f * (b - a) for f in (1e-6, 0.5, 1 - 1e-6)])
        surface = np.max([level_at(ground, x), *(_height(line, x) for _, line in done)], axis=0)
        gap = np.abs(_height(low, x) - surface)
        if gap.max() > 0.01:
            raise NotSupported(f"the fill of day {fill.start:g} does not rest on the surface below it at "
                               f"x = {x[gap.argmax()]:.2f}; D-Settlement stacks fills in order of time")
        done.append((fill, top))
    return [(fill, top.tolist()) for fill, top in done]


def _height(line, x):
    return np.interp(x, line[:, 0], line[:, 1], left=-np.inf, right=-np.inf)


def _lines(fill):
    """Underside and top line of a polygon, both from the lowest point at the left to the lowest point at the right."""
    p = np.array(fill.points, dtype=float)
    p = np.roll(p, -np.lexsort((p[:, 1], p[:, 0]))[0], axis=0)  # start at the left, lowest point first
    right = np.lexsort((p[:, 1], -p[:, 0]))[0]
    lines = [p[:right + 1], np.r_[p[right:], p[:1]][::-1]]
    if any((np.diff(line[:, 0]) < 0).any() for line in lines):
        raise NotSupported("a fill with an overhang")
    middle = np.unique(p[:, 0])
    middle = (middle[1:] + middle[:-1]) / 2
    return sorted(lines, key=lambda line: _height(line, middle).sum())


# ------------------------------------------------------------- Soils and drains

def _soil(soil, name):
    from geolib.soils import Soil, StateType, StorageTypes
    s = Soil(name=name)
    s.soil_weight_parameters.unsaturated_weight.mean = soil.gamma_sat if soil.gamma_nat is None else soil.gamma_nat
    s.soil_weight_parameters.saturated_weight.mean = soil.gamma_sat
    s.bjerrum_parameters.input_type_is_comp_ratio = True
    s.bjerrum_parameters.reloading_swelling_RR.mean = soil.RR
    s.bjerrum_parameters.compression_ratio_CR.mean = soil.CR
    s.bjerrum_parameters.coef_secondary_compression_Ca.mean = soil.Ca
    s.is_drained = soil.drained
    cv = 1.0 if soil.cv is None else soil.cv  # not used in a drained layer
    s.storage_parameters.storage_type = StorageTypes.vertical_consolidation_coefficient
    s.storage_parameters.vertical_consolidation_coefficient.mean = cv
    s.storage_parameters.permeability_horizontal_factor.mean = 1.0 if soil.drained or soil.ch is None else soil.ch / cv
    s.soil_state.use_equivalent_age = False
    s.isotache_parameters.precon_isotache_type = StateType.OCR if soil.POP is None else StateType.POP
    s.soil_state.ocr_layer.mean = 1.0 if soil.OCR is None else soil.OCR
    s.soil_state.pop_layer.mean = 0.0 if soil.POP is None else soil.POP
    return s


def _soil_names(soils):
    """A unique name for every different soil, at most 25 characters."""
    names = {}
    for soil in soils:
        if soil not in names:
            name, i = _text(soil.name, 25), 2
            while name.casefold() in {n.casefold() for n in names.values()}:
                name, i = f"{_text(soil.name, 21)} ({i})", i + 1
            names[soil] = name
    return names


def _drains(drains, left, right, water):
    from geolib.models.dsettlement.drains import DrainGridType, DrainType, ScheduleValuesOff, VerticalDrain
    if math.isfinite(drains.discharge_capacity):
        raise NotSupported("drains with a limited discharge capacity")
    if drains.smear_diameter is not None and drains.smear_diameter > drains.diameter and drains.smear_ratio != 1:
        raise NotSupported("drains with a smear zone")
    return VerticalDrain(
        drain_type=DrainType.COLUMN, range_from=left, range_to=right, bottom_position=_mm(drains.bottom, "drain tip"),
        center_to_center=_mm(drains.spacing, "drain spacing"), diameter=_mm(drains.diameter, "drain diameter"),
        width=0.1, thickness=0.003,  # not used for a column
        grid=DrainGridType.TRIANGULAR if drains.pattern == "triangular" else DrainGridType.RECTANGULAR,
        schedule=ScheduleValuesOff(start_of_drainage=_time(drains.start, "the start of the drains"),
                                   phreatic_level_in_drain=_mm(water, "groundwater level")))


# --------------------------------------------------------- What GEOLib can write

def _day(value, what):
    if not math.isfinite(value) or abs(value - round(value)) > 1e-9:
        raise NotSupported(f"{what} on day {value:g}; GEOLib only stores whole days")
    return round(value)


def _time(value, what):
    return timedelta(days=_day(value, what))


def _mm(value, what):
    if abs(value - round(value, 3)) > 1e-6:
        warnings.warn(f"{what} {value:g} m becomes {value:.3f} m, because GEOLib writes whole millimetres", stacklevel=2)
    return round(value, 3)


def _text(name, length):
    """One line of characters that fit in an .sli file."""
    return " ".join(name.encode("cp1252", "replace").decode("cp1252").split())[:length].strip() or "soil"
