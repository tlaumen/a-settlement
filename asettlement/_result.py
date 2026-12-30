# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""The outcome of a calculation."""
from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, WithJsonSchema, model_validator

from ._soil import Layer


def _array(items):
    """Numpy in Python, nested lists in JSON."""
    return Annotated[Any, BeforeValidator(lambda v: np.asarray(v, dtype=float)),
                     PlainSerializer(lambda v: v.tolist(), when_used="json"), WithJsonSchema({"type": "array", "items": items})]


Array = _array({"type": "number"})
Table = _array({"type": "array", "items": {"type": "number"}})  # [time, cell]


class Result1D(BaseModel):
    """The outcome for one vertical, from a Model1D or as part of a Result2D.

    The arrays hold the state on the days in `times`: every day something changes, more and more widely spaced days
    after it, and the end. The methods interpolate linearly in between. On a day a load changes they give the state
    just before the change.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    times: Array = Field(description="[day]")
    settlement: Array = Field(description="of the ground surface, per time [m]")
    fill_height: Array = Field(description="thickness of the fill as placed, at this vertical, per time [m]")
    surface_load: Array = Field(description="stress increase at ground level, after spreading and submerging, per time [kPa]")
    bottom_load: Array = Field(description="stress increase in the lowest cell, after spreading and submerging, per time [kPa]")
    levels: Array = Field(description="centre of each cell, from top to bottom [m]")
    cell_sizes: Array = Field(description="[m]")
    layers: tuple[Layer, ...] = Field(description="of the soil profile, from top to bottom")
    cell_layers: tuple[int, ...] = Field(description="position in `layers` of each cell")
    initial_stress: Array = Field(description="effective stress before loading, per cell [kPa]")
    effective_stress: Table = Field(description="[time, cell], kPa")
    excess_pressure: Table = Field(description="excess pore pressure, [time, cell], kPa")
    strain: Table = Field(description="linear strain, [time, cell]")
    steps: int
    iterations: int
    rejected_steps: int

    def settlement_at(self, time: float) -> float:
        """Total settlement [m] on day `time`."""
        return float(self._at(self.settlement, time))

    def residual_settlement(self, start: float, end: float) -> float:
        """Settlement [m] between two days."""
        if end < start:
            raise ValueError("end must not be before start")
        return self.settlement_at(end) - self.settlement_at(start)

    def degree_of_consolidation(self, time: float, layer: Layer, method: Literal["min", "mean"] = "mean") -> float:
        """Degree of consolidation [%] of a layer for the total load on day `time`: 100·(1 - u/Δσ).

        "min" is the slowest cell, "mean" the average over the layer thickness. After unloading it can exceed 100 %:
        the pore pressure is then negative and the layer still swells.
        """
        if method not in ("min", "mean"):
            raise ValueError("method must be 'min' or 'mean'")
        if layer not in self.layers:
            raise ValueError("this layer is not in the calculated soil profile")
        cells = np.array(self.cell_layers) == self.layers.index(layer)
        if not cells.any():
            raise ValueError(f"layer {layer.soil.name!r} has no thickness at this vertical")
        u = self._at(self.excess_pressure, time)[cells]
        load = self._at(self.effective_stress, time)[cells] + u - self.initial_stress[cells]
        h = self.cell_sizes[cells]
        if (load if method == "min" else np.average(load, weights=h)).min() < 1e-3:
            raise ValueError(f"layer {layer.soil.name!r} carries no load on day {time:g}")
        return 100 * float((1 - u / load).min() if method == "min" else 1 - (u @ h) / (load @ h))

    def plot_settlement(self, first_day: float = 1.0):
        """Fill height with the load at ground level, and settlement, against time on a logarithmic scale.

        Returns a matplotlib Figure. The axis starts at `first_day`, because it cannot show day 0.
        """
        from ._plots import plot_settlement
        return plot_settlement(self, first_day)

    def plot_depth(self, times):
        """Excess pore pressure, effective stress and strain over the depth, on one or more days.

        Returns a matplotlib Figure.
        """
        from ._plots import plot_depth
        return plot_depth(self, np.atleast_1d(times))

    def _at(self, values, time):
        """Row of `values` on day `time`, linear between two stored days."""
        if not 0 <= time <= self.times[-1]:
            raise ValueError(f"day {time:g} is outside the calculation, which runs from day 0 to {self.times[-1]:g}")
        i = min(int(np.searchsorted(self.times, time, side="right")) - 1, len(self.times) - 2)
        f = (time - self.times[i]) / (self.times[i + 1] - self.times[i])
        return (1 - f) * values[i] + f * values[i + 1]


class Result2D(BaseModel):
    """The outcome of a Model2D: a Result1D for every vertical, in the same order as `x`."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    x: tuple[float, ...] = Field(description="of the verticals [m]")
    results: tuple[Result1D, ...]

    @model_validator(mode="after")
    def _check(self):
        if len(self.x) != len(self.results):
            raise ValueError("x and results must have the same length")
        return self

    def at(self, *, x: float) -> Result1D:
        """The result of the vertical at `x`, which must be one of the calculated verticals."""
        for position, result in zip(self.x, self.results):
            if abs(position - x) < 1e-6:
                return result
        raise ValueError(f"x = {x:g} was not calculated; add it to `verticals`")
