# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Rekent precies de gevraagde dagen uit, zodat een vergelijking geen interpolatiefout bevat."""
import numpy as np

from asettlement import HeadAtLevel, HeadAtX, LayerHead, Model1D, Result2D, _core, _submerging

PER_TIME = ("times", "settlement", "fill_height", "surface_load", "bottom_load", "effective_stress", "excess_pressure", "strain")


def rows(result, times):
    """Alleen de gevraagde dagen uit een Result1D; ze moeten er precies in staan."""
    i = np.searchsorted(result.times, times)
    assert (result.times[i] == times).all()
    return result.model_copy(update={name: getattr(result, name)[i] for name in PER_TIME})


def run(model, times, x=0.0, sinking=None):
    return rows(_core.run(model, times[-1], x, sinking, times), times)


def calculate(model, times):
    if isinstance(model, Model1D):
        return run(model, times)
    sinking = _submerging.calculate(model, times[-1])
    return Result2D(x=model.verticals, results=[run(model, times, x, sinking) for x in model.verticals])


# Korte schrijfwijze voor water in de tests
def over_x(*punten):
    return [HeadAtX(x=x, head=head) for x, head in punten]


def diep(*punten):
    return [HeadAtLevel(level=level, head=head) for level, head in punten]


def rand(top, bottom):
    return LayerHead(top=top, bottom=bottom)
