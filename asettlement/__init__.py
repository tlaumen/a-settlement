# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Settlement of soft soil under fills: NEN-Bjerrum, Darcy consolidation, drains and submerging."""
from ._models import Drains, FillPolygon, Lift, Model1D, Model2D, Settings, StripLoad, UniformLoad
from ._result import Result1D, Result2D
from ._soil import HeadAtLevel, HeadAtX, Layer, LayerHead, Soil, SoilProfile

__version__ = "0.4.0"
__all__ = ["Drains", "FillPolygon", "HeadAtLevel", "HeadAtX", "Layer", "LayerHead", "Lift", "Model1D", "Model2D",
           "Result1D", "Result2D", "Settings", "Soil", "SoilProfile", "StripLoad", "UniformLoad"]
