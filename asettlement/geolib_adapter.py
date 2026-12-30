# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Runs a GEOLib DSettlementModel with our solver. The other way is Model1D/Model2D.to_dsettlement(end).

    from geolib.models import DSettlementModel
    from asettlement.geolib_adapter import calculate_dsettlement

    dm = DSettlementModel()
    dm.parse(Path("calculation.sli"))       # or build it with add_soil, add_layer, ...
    result = calculate_dsettlement(dm)      # Result2D
    result.at(x=0).settlement

After parse() GEOLib keeps loads, drains and options as raw text, and in a model built in Python as objects. So we
always let GEOLib write the model as .sli text first; _sli.py translates that.
"""
from __future__ import annotations

import warnings
from io import BytesIO

from . import _sli
from ._models import Model2D, Settings
from ._result import Result2D
from ._sli import NotSupported

__all__ = ["NotSupported", "calculate_dsettlement", "convert_dsettlement"]


def _read(model):
    buffer = BytesIO()
    model.model_copy(deep=True).serialize(buffer)  # serialize() changes the model
    s, choices, options = _sli.read_input(buffer.getvalue().decode("cp1252"))
    if _sli.option(options, "Precon. pressure within a layer") < 3:
        warnings.warn("the preconsolidation stress is constant within a layer; our solver lets it vary with depth "
                      "(precon_pressure_within_layer 3 or higher)", stacklevel=3)
    if not _sli.verticals(s):
        raise NotSupported("model without verticals; use set_verticals")
    return s, choices, options


def convert_dsettlement(model) -> dict[float, Model2D]:
    """Translates a DSettlementModel to our own input: one Model2D per vertical, because drains may be
    present in a part of the cross-section only."""
    s, choices, options = _read(model)
    return {x: _sli.make_model(s, choices, options, x) for x in _sli.verticals(s)}


def calculate_dsettlement(model, end=None, settings: Settings | None = None) -> Result2D:
    """Calculates all verticals of a DSettlementModel; returns a Result2D.

    end       last day; by default "end of consolidation" of the model
    settings  replaces the grid and time steps, which are otherwise chosen from the depth of the profile

    The model itself does not change. NotSupported if it uses something we cannot do.
    """
    s, choices, options = _read(model)
    if end is None:
        end = _sli.end_of_calculation(options)
    results = {x: result for x, (_, result) in _sli.calculate(s, choices, options, end, settings).items()}
    return Result2D(x=results.keys(), results=results.values())
