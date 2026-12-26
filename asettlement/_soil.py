# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Soils, layers and the soil profile. Units: m, day, kPa, kN/m³; cv and ch in m²/s."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Number = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NotNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Soil(Input):
    """A soil type with its NEN-Bjerrum parameters, for layers and for fill.

    Fill only needs the unit weights. A layer also needs RR, CR, Ca, OCR or POP, and cv unless it is drained.
    """
    name: str = Field(min_length=1)
    gamma_nat: Positive | None = Field(None, description="unit weight above the groundwater; needed where the soil is above it")
    gamma_sat: Positive = Field(description="unit weight below the groundwater")
    RR: Positive | None = Field(None, description="reloading/swelling ratio, per log10 of stress")
    CR: Positive | None = Field(None, description="compression ratio, per log10 of stress")
    Ca: Positive | None = Field(None, description="secondary compression, per log10 of time")
    cv: Positive | None = Field(None, description="vertical consolidation coefficient [m²/s]")
    ch: NotNegative | None = Field(None, description="horizontal, for the drains [m²/s]; equal to cv by default")
    drained: bool = Field(False, description="no excess pore pressure in the whole layer, such as continuous sand; no cv needed")
    OCR: Annotated[float, Field(ge=1, allow_inf_nan=False)] | None = Field(None, description="give either OCR or POP")
    POP: NotNegative | None = Field(None, description="[kPa]")
    t0: Positive = Field(1.0, description="reference time [day]")

    @model_validator(mode="after")
    def _check(self):
        if self.RR is not None and self.CR is not None and self.CR < self.RR:
            raise ValueError(f"{self.name}: CR must be at least RR")
        if self.OCR is not None and self.POP is not None:
            raise ValueError(f"{self.name}: give either OCR or POP, not both")
        return self


class Layer(Input):
    """Part of the profile with one soil. The top is the ground level or the bottom of the layer above."""
    soil: Soil
    bottom: Number = Field(description="level of the underside [m]")
    cell_size: Positive | None = Field(None, description="overrides Settings.cell_size in this layer [m]")

    @model_validator(mode="after")
    def _check(self):
        s = self.soil
        missing = [name for name in ("RR", "CR", "Ca") if getattr(s, name) is None]
        missing += ["cv (or drained=True)"] * (s.cv is None and not s.drained) + ["OCR or POP"] * (s.OCR is None and s.POP is None)
        if missing:
            raise ValueError(f"soil {s.name!r} needs {', '.join(missing)} to be used in a layer")
        return self


class SoilProfile(Input):
    """Ground level, groundwater and the layers from top to bottom."""
    ground_level: Number
    groundwater_level: Number = Field(description="may be above ground level")
    layers: tuple[Layer, ...] = Field(min_length=1)
    top_drained: bool = True
    bottom_drained: bool = True

    @model_validator(mode="after")
    def _check(self):
        for top, layer in zip(self.tops, self.layers):
            if layer.bottom >= top:
                raise ValueError(f"layer {layer.soil.name!r}: bottom {layer.bottom:g} is not below its top {top:g}")
            if layer.soil.gamma_nat is None and top > self.groundwater_level + 1e-9:
                raise ValueError(f"soil {layer.soil.name!r} needs gamma_nat, because part of a layer is above the groundwater")
        return self

    @property
    def tops(self) -> list[float]:
        return [self.ground_level, *(layer.bottom for layer in self.layers[:-1])]
