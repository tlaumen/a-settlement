# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""The input. Units: m, day, kPa, kN/m³; cv and ch in m²/s. All levels share one datum, for example NAP.

Every class is a Pydantic model, so it reads and writes JSON. `math.inf` becomes the string "Infinity" in JSON.
"""
from __future__ import annotations

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, Field, PlainSerializer, field_validator, model_validator

from . import _core, _submerging
from ._loads import pieces, segments
from ._result import Result1D, Result2D
from ._soil import Input, Number, NotNegative, Positive, Soil, SoilProfile, corners, level_at

# Written as the string "Infinity", which Pydantic reads back; a plain float would become null in JSON
Unlimited = Annotated[float, Field(gt=0), PlainSerializer(lambda v: "Infinity" if math.isinf(v) else v,
                                                          return_type=float | str, when_used="json")]


def _unlimited(**kwargs):
    """A field that is infinite by default. Strict JSON has no infinity, so the schema leaves out that default."""
    return Field(default=math.inf, json_schema_extra=lambda schema: schema.pop("default", None), **kwargs)


# ---------------------------------------------------------- Drains and loads

class Drains(Input):
    """Vertical drains (Hansbo)."""
    spacing: Positive = Field(description="centre to centre [m]")
    bottom: Number = Field(description="level of the drain tip [m]")
    start: NotNegative = Field(0.0, description="day of installation")
    pattern: Literal["triangular", "square"] = "triangular"
    diameter: Positive = Field(0.066, description="equivalent diameter; 0.066 m is a strip of 100 x 4 mm: 2(b+t)/π")
    smear_diameter: Positive | None = None
    smear_ratio: Positive = Field(1.0, description="kh / kh in the smear zone")
    discharge_capacity: Unlimited = _unlimited(description="qw [m³/day]; unlimited if left out")

    @property
    def influence_diameter(self) -> float:
        return {"triangular": 1.05, "square": 1.13}[self.pattern] * self.spacing

    @model_validator(mode="after")
    def _check(self):
        if not self.diameter <= (self.smear_diameter or self.diameter) < self.influence_diameter:
            raise ValueError("required: diameter <= smear_diameter < influence diameter (1.05 or 1.13 x spacing)")
        return self


class _Load(Input):
    start: NotNegative = Field(description="day the load is placed")
    end: Unlimited = _unlimited(description="day the load is removed; stays if left out")

    @model_validator(mode="after")
    def _check_period(self):
        if not self.start < self.end:
            raise ValueError("end must be after start")
        return self


def _need_gamma_nat(soil: Soil) -> Soil:
    if soil.gamma_nat is None:
        raise ValueError(f"soil {soil.name!r} needs gamma_nat to be used as fill")
    return soil


FillSoil = Annotated[Soil, AfterValidator(_need_gamma_nat)]


class Lift(_Load):
    """Infinitely wide layer of fill (1D). Later lifts lie on top. Loses weight where it sinks below the groundwater."""
    type: Literal["lift"] = "lift"
    soil: FillSoil
    thickness: Positive
    duration: NotNegative = Field(0.0, description="days to build it up, linearly; 0 is at once")

    @model_validator(mode="after")
    def _check(self):
        if self.start + self.duration > self.end:
            raise ValueError("the lift must be finished before it is removed")
        return self


class UniformLoad(_Load):
    """Infinitely wide pressure (1D and 2D). Never submerges."""
    type: Literal["uniform"] = "uniform"
    q: Number = Field(description="[kPa]")


class FillPolygon(_Load):
    """Fill with a free shape (2D). Stack lifts on top of each other; each spreads from its own underside."""
    type: Literal["polygon"] = "polygon"
    soil: FillSoil
    points: tuple[tuple[Number, Number], ...] = Field(min_length=3, description="(x, level), in order around the shape")

    @field_validator("points")
    @classmethod
    def _check_points(cls, points):
        segments(points, 0.0)
        return points


class StripLoad(_Load):
    """Uniform pressure on the ground surface between x1 and x2 (2D). Never submerges."""
    type: Literal["strip"] = "strip"
    q: Number = Field(description="[kPa]")
    x1: Number
    x2: Number

    @model_validator(mode="after")
    def _check(self):
        if self.x1 >= self.x2:
            raise ValueError("x1 must be smaller than x2")
        return self


# ----------------------------------------------------------------- Models

class Settings(Input):
    """Grid and time steps. The defaults suit most calculations."""
    cell_size: Positive = Field(0.05, description="at the edges of every layer [m]")
    max_cell_size: Positive | None = Field(1.0, description="in the middle of a layer [m]; None gives equal cells")
    cell_growth: Annotated[float, Field(gt=1, allow_inf_nan=False)] = 1.5
    tolerance: Positive = 1e-2
    first_step: Positive = Field(1e-2, description="time step right after a load change [day]")
    max_steps: Annotated[int, Field(gt=0)] = 200_000


class _Model(Input):
    profile: SoilProfile
    drains: Drains | None = None
    initial_load: NotNegative = Field(0.0, description="pressure [kPa] already present and consolidated on day 0")
    submerging: bool = Field(True, description="soil that sinks below the groundwater loses weight")
    gamma_water: Positive = 9.81
    settings: Settings = Settings()

    @model_validator(mode="after")
    def _check_model(self):
        ground = self.profile.ground_level
        if self.drains and self.drains.bottom >= (min(y for _, y in ground) if isinstance(ground, tuple) else ground):
            raise ValueError("the drain tip must be below ground level")
        if self.submerging:
            for soil in {load.soil for load in self.loads if hasattr(load, "soil")}:
                if soil.gamma_nat < soil.gamma_sat - self.gamma_water:
                    raise ValueError(f"gamma_nat of fill {soil.name!r} is less than its weight under water")
        return self

    def to_dsettlement(self, end):
        """This model as a GEOLib DSettlementModel that calculates up to day `end`; write it with its serialize().

        A Model1D becomes a very wide fill in 2D with one vertical, because GEOLib cannot write the 1D form.
        D-Settlement takes the submerging of the fill from the verticals, so give a Model2D enough of them: at least at
        the kinks. NotSupported if D-Settlement or GEOLib cannot express something, such as a lift with a duration.
        """
        from . import _export
        return _export.create(self, end)


class Model1D(_Model):
    """One soil profile under infinitely wide loads: no load spreading."""
    loads: tuple[Annotated[Lift | UniformLoad, Field(discriminator="type")], ...] = ()

    @model_validator(mode="after")
    def _check(self):
        if self.profile.corners:
            raise ValueError("levels that vary with x need a Model2D")
        return self

    def calculate(self, end) -> Result1D:
        """Calculates up to day `end`. Loads that start later do not count."""
        return _core.run(self, end)


class Model2D(_Model):
    """Cross-section: loads of finite width, spread through the soil according to Buisman.

    Every vertical has the soil below it, so the initial stress does not spread and water flows vertically. Fill that sinks below the groundwater
    also lightens the load beside it, such as at the toe of a slope.
    """
    loads: tuple[Annotated[FillPolygon | StripLoad | UniformLoad, Field(discriminator="type")], ...] = ()
    verticals: tuple[Number, ...] = Field(min_length=1, description="x of the points to calculate")

    @model_validator(mode="after")
    def _check(self):
        fills = [pieces(load.points) for load in self.loads if isinstance(load, FillPolygon)]
        surface = self.profile.ground_level
        xs = np.unique([*corners(surface), *(x for fill in fills for piece in fill for x in piece[:2])])
        for i, fill in enumerate(fills):
            for xa, xb, la, lb, *_ in fill:
                x = np.array([xa, *(c for c in xs if xa < c < xb), xb])
                x = np.concatenate([x[:-1] + f * np.diff(x) for f in (1e-6, 0.5, 1 - 1e-6)])
                low, ground = la + (x - xa) / (xb - xa) * (lb - la), level_at(surface, x)
                if (low < ground - 0.01).any():
                    raise ValueError(f"a fill polygon must not go below ground level (x = {x[np.argmin(low - ground)]:.2f})")
                rests = low <= ground + 0.01
                for other in fills[:i] + fills[i + 1:]:
                    for a, b, _, _, ua, ub in other:
                        rests |= (a <= x) & (x <= b) & (abs(ua + (x - a) / (b - a) * (ub - ua) - low) < 0.01)
                if not rests.all():
                    raise ValueError(f"a fill polygon must rest on the ground or on another fill (x = {x[np.argmin(rests)]:.2f})")
        return self

    def calculate(self, end) -> Result2D:
        """Calculates all verticals up to day `end`. Loads that start later do not count."""
        sinking = _submerging.calculate(self, end)
        return Result2D(x=self.verticals, results=[_core.run(self, end, x, sinking) for x in self.verticals])
