# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Regressietest tegen D-Settlement (Darcy, NEN-Bjerrum, lineaire rek).

Grenzen in % van de eindzetting, net boven het verschil bij het vastleggen.
Verruim ze niet zonder te begrijpen waarom een som verslechtert.

Het verschil in "verloop" bestaat uit (zie ook de README):
  - bergingsterm: D-Settlement gebruikt RR/(ln10·σp), wij RR/(ln10·σ') (tot ca. 8 mm in Tutorial-1b);
  - ons grid: cellen van 0,1-0,5 m in deze vergelijking geeft tot 3 mm (0,8 %) in Tutorial-1.
    Met cell_size=0.02, max_cell_size=0.5 is dat 1 mm. Een ander grid verschuift deze getallen dus;
  - de eerste tijdstap van D-Settlement (0,1 dag): tot 16 mm op dag 1 in Tutorial-1a/b.
"""
from pathlib import Path

import numpy as np
import pytest

from dsettlement import compare

DATA = Path(__file__).with_name("dsettlement_data")


# (som, grens eindzetting, grens onderweg)
SOMMEN = [
    ("bm3-3e", 1.0, 2.2),  # rekmodel, vaste grensspanning
    ("bm3-3f", 0.2, 0.2),  # rekmodel, POP
    ("bm3-3g", 0.2, 0.2),  # rekmodel, OCR
    ("bm3-3h", 0.3, 0.3),  # rekmodel, equivalente leeftijd
    ("bm4-8c", 0.1, 4.2),  # consolidatie; wij volgen Terzaghi, D-Settlement loopt achter
    ("Tutorial-1a", 0.6, 5.0),  # vier lagen, met onderwaterzakken
    ("Tutorial-1b", 0.6, 5.0),  # idem, zonder onderwaterzakken
    ("Tutorial-1e", 0.6, 4.0),  # idem, equivalente leeftijd
]


@pytest.mark.parametrize("som, eind, verloop", SOMMEN)
def test_dsettlement(som, eind, verloop):
    (u,) = compare(DATA / f"{som}.sli")
    ds, r = u["ds"], u["r"]
    verschil = 100 * np.abs(r.settlement - ds) / ds[-1]
    assert verschil[-1] < eind
    assert verschil.max() < verloop

    # Korrelspanning per niveau aan het eind
    y = u["y"]
    binnen = (y < r.levels[0]) & (y > r.levels[-1])
    assert np.interp(-y[binnen], -r.levels, r.effective_stress[-1]) == pytest.approx(u["d"][-1, binnen, 1], abs=1.0)
