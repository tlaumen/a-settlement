# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Onderwaterzakken in 2D: het gewichtsverlies van de ophoging ernaast telt mee."""
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from exact import calculate, run
from asettlement import Drains, FillPolygon, Layer, Model2D, Settings, Soil, SoilProfile, _submerging

ZAND = Soil(name="zand", gamma_nat=18, gamma_sat=20)
KLEI = Soil(name="klei", gamma_nat=14, gamma_sat=14, RR=0.04, CR=0.3, Ca=0.015, cv=6e-8, POP=8)
VEEN = Soil(name="veen", gamma_nat=10.5, gamma_sat=10.8, RR=0.07, CR=0.42, Ca=0.03, cv=2e-7, OCR=1.3)
PROFIEL = SoilProfile(ground_level=0, groundwater_level=-0.4, layers=[Layer(soil=VEEN, bottom=-4), Layer(soil=KLEI, bottom=-9)])
T = [60, 300, 10000]


def fill(start, *points):
    return FillPolygon(soil=ZAND, start=start, points=points)


def som(loads, verticals, **kw):
    return Model2D(profile=PROFIEL, loads=loads, verticals=verticals, drains=Drains(spacing=1.2, bottom=-9), **kw)


VORMEN = {
    "symmetrisch": [fill(0, (-24, 0), (-18, 2), (18, 2), (24, 0)), fill(60, (-18, 2), (-12, 4), (12, 4), (18, 2))],
    "asymmetrisch": [fill(0, (0, 0), (3, 2), (40, 2), (60, 0)), fill(60, (3, 2), (6, 4), (20, 4), (40, 2))],
    "berm": [fill(0, (-30, 0), (-27, 1), (27, 1), (30, 0)), fill(60, (-15, 1), (-9, 4), (9, 4), (15, 1))],
    "twee dijken": [fill(0, (-40, 0), (-34, 3), (-28, 3), (-22, 0)), fill(60, (5, 0), (11, 3), (30, 3), (36, 0))],
    "verticale rand": [fill(0, (0, 0), (0, 3), (25, 3), (31, 0))],
    "breed": [fill(0, (-60, 0), (-60, 3), (54, 3), (60, 0))],
}


@pytest.mark.parametrize("vorm", VORMEN)
def test_tegen_fijne_herhaalde_berekening(vorm):
    """Referentie: hulpverticalen om de 2 m, fijn gerekend en herhaald tot er niets meer verandert."""
    loads = VORMEN[vorm]
    x = sorted({p[0] for f in loads for p in f.points})
    x = [x[0] - 3, *x, x[-1] + 3]
    m = som(loads, x)
    hulp = np.array(_submerging.auxiliary_verticals(m))
    fijn = np.unique(np.concatenate([hulp] + [np.linspace(a, b, max(3, int((b - a) / 2) + 1)) for a, b in zip(hulp, hulp[1:])]))
    sinking = None
    for _ in range(5):
        sinking = _submerging.calculate(m, T[-1], points=fijn, settings=Settings(max_cell_size=0.5), previous=sinking)
    referentie = np.array([run(m, T, q, sinking).settlement for q in x])
    los = np.array([run(m, T, q).settlement for q in x])
    uit = np.array([r.settlement for r in calculate(m, T).results])
    assert np.abs(los - referentie).max() > 0.08  # zonder koppeling is de fout groot
    assert np.abs(uit - referentie).max() < 0.015


def test_gespreid_verlies_is_som_van_lijnlasten():
    """Bij een opgelegde zetting: directe numerieke integratie van Buisman-lijnlasten."""
    m = som([fill(0, (-24, 0), (-12, 4), (12, 4), (24, 0))], [0])
    xs = np.linspace(-24, 24, 25)
    diepte = 2.5 * np.exp(-((xs / 15) ** 2)) - 0.4
    sinking = _submerging.Sinking(xs, [0, 1, 1000], np.tile(diepte, (3, 1)))
    z, nul = np.array([0.5, 3, 9.0]), np.zeros((2, 3))
    fijn = np.linspace(-24, 24, 400_001)
    verlies = (18 - 20 + 9.81) * np.clip(PchipInterpolator(xs, diepte)(fijn), 0, np.interp(fijn, [-24, -12, 12, 24], [0, 4, 4, 0]))
    for x in (0, -10, -24, 30):
        _, _, q, _ = sinking.apply(m, x, 0, z, np.zeros(2), np.zeros((2, 1)), np.array([7.81]), nul, nul)
        direct = [np.trapezoid(0.75 * verlies * d**4 / (d**2 + (fijn - x) ** 2) ** 2.5, fijn) for d in z]
        assert -q[-1] == pytest.approx(direct, abs=0.03)


def test_verticalen_beinvloeden_elkaar_niet():
    loads = VORMEN["berm"]
    samen, alleen = som(loads, [0, 15, 30]).calculate(T[-1]), som(loads, [30]).calculate(T[-1])
    assert (samen.at(x=30).settlement == alleen.at(x=30).settlement).all()


def test_teen_zakt_minder_en_zonder_zakken_verandert_er_niets():
    m = som(VORMEN["symmetrisch"], [0, 24])
    met, los = calculate(m, T), [run(m, T, x) for x in (0, 24)]
    assert met.at(x=0).settlement == pytest.approx(los[0].settlement, abs=0.005)
    assert met.at(x=24).settlement[-1] < 0.85 * los[1].settlement[-1]
    droog = som(VORMEN["symmetrisch"], [24], submerging=False)
    assert (calculate(droog, T).at(x=24).settlement == run(droog, T, 24).settlement).all()


def test_plaats_van_hulpverticalen():
    plaatsen = lambda loads: _submerging.auxiliary_verticals(som(loads, [0]))
    # Knikken in de omtrek en een midden; de grens tussen twee slagen op een recht talud telt niet mee
    assert plaatsen([fill(0, (-9, 0), (-6, 1), (6, 1), (9, 0)), fill(9, (-6, 1), (-3, 2), (3, 2), (6, 1))]) == [-9, -6, -3, 0, 3, 6, 9]
    # Een breed stuk krijgt punten op 0,75 keer de profieldiepte van de knikken
    assert plaatsen([fill(0, (-60, 0), (-60, 3), (60, 3), (60, 0))]) == pytest.approx([-60, -53.25, 53.25, 60])


def test_interpolatie():
    x, y = np.array([0, 1, 4, 6, 9.0]), np.array([[0, 2, 2.5, 1, 1], [3, 1, 0, 2, 5.0]])
    q = np.linspace(0, 9, 50)
    assert _submerging._monotone(x, y, q) == pytest.approx(PchipInterpolator(x, y, axis=1)(q))
