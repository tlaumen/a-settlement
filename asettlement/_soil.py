# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Soils, layers and the soil profile. Units: m, day, kPa, kN/m³; cv and ch in m²/s."""
from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

Number = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NotNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Input(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class HeadAtX(Input):
    """The groundwater level or a hydraulic head at one place in the cross-section."""
    x: Number
    head: Number = Field(description="[m], at the same datum as the levels")


class HeadAtLevel(Input):
    """The hydraulic head at one level, such as the filter of a standpipe."""
    level: Number
    head: Number = Field(description="[m], at the same datum as the levels")


def _pairs(line):
    return [(p.x, p.head) if isinstance(p, HeadAtX) else p for p in line]


def _ascending(line):
    pairs = _pairs(line)
    if any(a >= b for (a, _), (b, _) in zip(pairs, pairs[1:])):
        raise ValueError("the points of a line must have ascending x")
    return line


# A level that is constant, or runs over the cross-section as [(x, level), ...]; and the same for water
Line = Number | Annotated[tuple[tuple[Number, Number], ...], Field(min_length=2), AfterValidator(_ascending)]
HeadLine = Number | Annotated[tuple[HeadAtX, ...], Field(min_length=2), AfterValidator(_ascending)]


class LayerHead(Input):
    """The hydraulic head at the top and the bottom of a layer, linear in between."""
    top: HeadLine
    bottom: HeadLine


def level_at(line, x):
    """Level of a line at x: linear between its points and constant beyond them."""
    if isinstance(line, tuple):
        return np.interp(x, *zip(*_pairs(line)))
    return line if np.isscalar(x) else np.full_like(x, line, dtype=float)


def corners(*lines):
    """x of all points of these lines."""
    return sorted({x for line in lines if isinstance(line, tuple) for x, _ in _pairs(line)})


def _need(kind, items):
    """One clear message instead of one per possible type. JSON has dictionaries here."""
    if isinstance(items, (list, tuple)) and not all(isinstance(item, (kind, dict)) for item in items):
        fields = ", ".join(f"{name}=..." for name in kind.model_fields)
        raise ValueError(f"use {kind.__name__}({fields}) for every point"
                         + ", or LayerHead(top=..., bottom=...) for a layer" * (kind is HeadAtX))
    return items


def _head_lines(head):
    """The head of a layer as (line at the top, line at the bottom)."""
    return (head.top, head.bottom) if isinstance(head, LayerHead) else (head, head)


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
    bottom: Line = Field(description="level of the underside [m], or [(x, level), ...]")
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
    """Ground level, groundwater and the layers from top to bottom.

    The hydraulic head equals the groundwater level, unless `heads` says otherwise. It only sets the
    initial pore pressure, which is never negative and is zero above the groundwater. Jumps in the head are allowed.

    In a cross-section the levels may be lines, [(x, level), ...], and so may the groundwater and the heads, [HeadAtX, ...]:
    linear between the points and horizontal beyond them.
    Layers may pinch out, but not cross.
    """
    ground_level: Line
    groundwater_level: HeadLine = Field(description="phreatic level, or [HeadAtX, ...]; may be above ground level")
    layers: tuple[Layer, ...] = Field(min_length=1)
    heads: dict[int, HeadLine | LayerHead] | tuple[HeadAtLevel, ...] = Field(
        (), description="where the hydraulic head differs from the groundwater level. Per layer: {layer: head}, stored by "
                        "the position of the layer; a head is a number, [HeadAtX, ...] or a LayerHead. In a layer that is "
                        "partly above the groundwater, the top applies at the groundwater level. Or over the depth: "
                        "[HeadAtLevel, ...] from top to bottom, linear in between; above the first the groundwater level, "
                        "below the last its head. Two points at one level give a jump")
    top_drained: bool = True
    bottom_drained: bool = True

    @field_validator("groundwater_level", mode="before")
    @classmethod
    def _need_points(cls, level):
        return _need(HeadAtX, level)

    @field_validator("heads", mode="before")
    @classmethod
    def _positions(cls, heads, info):
        """Accepts layers as keys, and stores their position: a layer cannot be a key in JSON."""
        layers = info.data.get("layers")
        if not isinstance(heads, dict) or layers is None:
            return _need(HeadAtLevel, heads)
        for head in heads.values():
            _need(HeadAtX, head)
        for key in heads:
            if isinstance(key, Layer) and key not in layers:
                raise ValueError(f"heads has a layer {key.soil.name!r} that is not in this soil profile")
        return {layers.index(key) if isinstance(key, Layer) else key: head for key, head in heads.items()} or ()

    @model_validator(mode="after")
    def _check(self):
        xs = self.corners or [0.0]
        where = lambda i: f" at x = {xs[i]:g}" if self.corners else ""
        ground, water = level_at(self.ground_level, np.array(xs)), level_at(self.groundwater_level, np.array(xs))
        top = ground
        for layer in self.layers:
            bottom = level_at(layer.bottom, np.array(xs))
            wrong = bottom > top + 1e-9 if self.corners else bottom >= top
            if wrong.any():
                i = int(np.argmax(wrong))
                raise ValueError(f"layer {layer.soil.name!r}: bottom {bottom[i]:g} is not below its top {top[i]:g}{where(i)}")
            if layer.soil.gamma_nat is None and ((top > water + 1e-9) & (top > bottom)).any():
                raise ValueError(f"soil {layer.soil.name!r} needs gamma_nat, because part of a layer is above the groundwater")
            top = bottom
        if (top >= ground - 1e-6).any():
            raise ValueError(f"the soil profile has no thickness{where(int(np.argmax(top >= ground - 1e-6)))}")
        if isinstance(self.heads, dict):
            if any(not 0 <= i < len(self.layers) for i in self.heads):
                raise ValueError("heads refers to a layer that is not in this soil profile")
            return self
        levels = [point.level for point in self.heads]
        if any(b > a for a, b in zip(levels, levels[1:])) or any(a == b for a, b in zip(levels, levels[2:])):
            raise ValueError("heads must run from top to bottom, with at most two points at one level")
        if levels and isinstance(self.groundwater_level, tuple):
            raise ValueError("heads over the depth need a constant groundwater level; for a sloping one, give them per layer")
        if levels and levels[0] > self.groundwater_level:
            raise ValueError(f"heads has a point at {levels[0]:g} m, above the groundwater level")
        return self

    @property
    def corners(self) -> list[float]:
        """x of every point of the ground surface, the groundwater, the layers and their heads; empty if all is horizontal."""
        heads = [line for head in self._layer_heads.values() for line in _head_lines(head)]
        return corners(self.ground_level, self.groundwater_level, *(layer.bottom for layer in self.layers), *heads)

    @property
    def _layer_heads(self) -> dict[int, HeadLine | LayerHead]:
        return self.heads if isinstance(self.heads, dict) else {}

    def _at(self, x) -> tuple[SoilProfile, list[int]]:
        """The horizontal profile at x, without the layers that are absent there, and the position of its layers in this one."""
        if not self.corners:
            return self, list(range(len(self.layers)))
        top, layers, positions, heads = float(level_at(self.ground_level, x)), [], [], {}
        for i, layer in enumerate(self.layers):
            bottom = float(level_at(layer.bottom, x))
            if top - bottom > 1e-6:
                if i in self._layer_heads:
                    top_line, bottom_line = _head_lines(self._layer_heads[i])
                    heads[len(layers)] = LayerHead(top=float(level_at(top_line, x)), bottom=float(level_at(bottom_line, x)))
                layers.append(layer.model_copy(update={"bottom": bottom}))
                positions.append(i)
                top = bottom
        return self.model_copy(update={"ground_level": float(level_at(self.ground_level, x)), "layers": tuple(layers), "heads": heads if self._layer_heads else self.heads,
                                       "groundwater_level": float(level_at(self.groundwater_level, x))}), positions

    @property
    def tops(self) -> list[Line]:
        return [self.ground_level, *(layer.bottom for layer in self.layers[:-1])]

    def _head_parts(self) -> list[tuple[Layer, float, float, float, float]]:
        """(layer, top, bottom, head at top, head at bottom) for every part of a layer in which the head is linear."""
        parts = []
        for i, (top, layer) in enumerate(zip(self.tops, self.layers)):
            if isinstance(self.heads, dict) or not self.heads:
                parts.append((layer, top, layer.bottom, *_head_lines(self._layer_heads.get(i, self.groundwater_level))))
                continue
            points = [(point.level, point.head) for point in self.heads]
            first, last = points[0][0], points[-1]
            edges = [top, *sorted({y for y, _ in points if layer.bottom < y < top}, reverse=True), layer.bottom]
            for a, b in zip(edges, edges[1:]):
                if a <= last[0]:
                    ends = last[1], last[1]
                elif b >= first:
                    ends = self.groundwater_level, self.groundwater_level
                else:
                    (y1, h1), (y2, h2) = next((p, q) for p, q in zip(points, points[1:]) if p[0] >= a and q[0] <= b and p[0] > q[0])
                    ends = tuple(h1 + (y1 - y) / (y1 - y2) * (h2 - h1) for y in (a, b))
                parts.append((layer, a, b, *ends))
        return parts
