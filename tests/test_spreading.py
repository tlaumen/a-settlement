# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Spanningsspreiding volgens Buisman, analytisch en tegen D-Settlement."""
from pathlib import Path

import numpy as np
import pytest

from exact import calculate
from asettlement import Drains, FillPolygon, Layer, Lift, Model1D, Model2D, Soil, SoilProfile, StripLoad, UniformLoad
from asettlement._loads import buisman, segments, thickness_at
from dsettlement import read_results

DATA = Path(__file__).with_name("dsettlement_data")
TALUD = [(-22, 0), (-10, 4), (10, 4), (22, 0)]
GEWICHT = dict(soil=Soil(name="zand", gamma_nat=18, gamma_sat=20))
GROND = Soil(name="klei", RR=0.03, CR=0.2, Ca=0.008, gamma_nat=15.5, gamma_sat=15.5, cv=7e-8, POP=10)


def klei(water=0.0):
    return SoilProfile(ground_level=0, groundwater_level=water, layers=[Layer(soil=GROND, bottom=-10)])


def zetting(t, loads, water=0.0):
    """Op x = 0, in 1D of 2D naar gelang de belasting."""
    if all(l.type in ("lift", "uniform") for l in loads):
        return calculate(Model1D(profile=klei(water), loads=loads), t).settlement
    return calculate(Model2D(profile=klei(water), loads=loads, verticals=[0]), t).at(x=0).settlement


def spanning(polygoon, x, z, gamma=1.0):
    return sum(gamma * buisman(xa, xb, da, db, x, z + onder) for xa, xb, da, db, onder in segments(polygoon, 0))


def ds_spanning(naam):
    """(x, diepte onder maaiveld, Δσ) uit een Terzaghi-som; kolom 2 is daar de korrelspanning."""
    for x, y, t, d in read_results(DATA / f"{naam}.sld"):
        z = y.max() - y
        yield x, z[z > 0.05], (d[1, :, 1] - d[0, :, 1])[z > 0.05]


def test_exact_gelijk_aan_som_van_lijnlasten():
    z, xs = np.array([0.5, 3, 12.0]), np.linspace(-22, 22, 440_001)
    p = np.interp(xs, [-22, -10, 10, 22], [0, 4, 4, 0])
    for x in (0, -10, -17, -30):
        som = [np.trapezoid(0.75 * p * q**4 / (q**2 + (xs - x) ** 2) ** 2.5, xs) for q in z]  # Buisman-lijnlast
        assert spanning(TALUD, x, z) == pytest.approx(som, rel=1e-6)


def test_verticaal_evenwicht_en_brede_limiet():
    x = np.linspace(-4000, 4000, 80_001)
    assert np.trapezoid([spanning(TALUD, q, 10.0) for q in x[::4]], x[::4]) == pytest.approx(4 * 32, rel=1e-3)
    t = [10, 100, 1000]
    breed = [FillPolygon(start=0, points=[(-1e5, 0), (-1e5, 2), (1e5, 2), (1e5, 0)], **GEWICHT),
             FillPolygon(start=50, end=200, points=[(-1e5, 2), (-1e5, 3), (1e5, 3), (1e5, 2)], **GEWICHT)]
    een_d = [Lift(start=0, thickness=2, **GEWICHT), Lift(start=50, end=200, thickness=1, **GEWICHT)]
    assert zetting(t, breed, -0.5) == pytest.approx(zetting(t, een_d, -0.5), rel=1e-6)


def test_vrije_vorm():
    # Een kade met een gat erin: twee stukken grond boven elkaar op x = 0
    seg = segments([(-5, 0), (-5, 3), (5, 3), (5, 2), (-2, 2), (-2, 1), (5, 1), (5, 0)], 0)
    assert thickness_at(seg, 0) == pytest.approx(2)
    assert thickness_at(seg, -3) == pytest.approx(3)
    assert thickness_at(seg, 5) == pytest.approx(1)  # verticale rand: gemiddelde van 2 en 0
    for fout in ([(0, 0), (1, 1)], [(0, 0), (4, 2), (4, 0), (0, 2)], [(0, 0), (0, 1), (0, 2)]):
        with pytest.raises(ValueError):
            FillPolygon(start=0, points=fout, **GEWICHT)


def test_strook_tegen_dsettlement():
    """bm2-2b: strook van 20 m, Buisman."""
    for x, z, ds in ds_spanning("bm2-2b"):
        assert 35 * buisman(50, 70, 1, 1, x, z) == pytest.approx(ds, abs=1e-3)


def test_kolommen_van_dsettlement():
    """bm3-13b: D-Settlement knipt een talud in kolommen (hier 0,5 m). Met dezelfde
    trap volgen we het exact; het verschil met de echte vorm is dus hun benadering.
    Deze som gebruikt Boussinesq, vandaar de aparte formule."""
    def strook(xa, xb, x, z):
        fa, fb = np.arctan2(xa - x, z), np.arctan2(xb - x, z)
        return (fb - fa + np.sin(fb) * np.cos(fb) - np.sin(fa) * np.cos(fa)) / np.pi

    def trap(x, z, breedte):
        r = np.linspace(20, 100, round(80 / breedte) + 1)
        p = 18 * np.interp((r[1:] + r[:-1]) / 2, [20, 40, 80, 100], [0, 4, 4, 0])
        return strook(r[:-1, None], r[1:, None], x, z).T @ p

    grof = fijn = 0
    for x, z, ds in ds_spanning("bm3-13b"):
        grof = max(grof, np.abs(trap(x, z, 0.5) - ds).max())
        fijn = max(fijn, np.abs(trap(x, z, 0.02) - ds).max())
    assert grof < 1e-3
    assert 0.3 < fijn < 0.4  # kPa, van maximaal 72


def test_niveaus_zijn_ten_opzichte_van_nap():
    """Alles 3,7 m hoger geeft dezelfde som."""
    def som(d):
        profile = SoilProfile(ground_level=d, groundwater_level=d - 0.5, layers=[Layer(soil=GROND, bottom=d - 10)])
        fill = FillPolygon(start=0, points=[(x, y + d) for x, y in TALUD], **GEWICHT)
        return calculate(Model2D(profile=profile, loads=[fill], verticals=[0, 16]), [10, 1000])
    a, b = som(0), som(3.7)
    assert a.x == (0, 16)
    for p, q in zip(a.results, b.results):
        assert p.settlement == pytest.approx(q.settlement, rel=1e-9)
        assert p.levels + 3.7 == pytest.approx(q.levels)


def test_strook_en_foute_invoer():
    t = [1, 100, 3000]
    breed = zetting(t, [StripLoad(start=0, q=30, x1=-1e6, x2=1e6)])
    assert breed == pytest.approx(zetting(t, [UniformLoad(start=0, q=30)]), rel=1e-6)
    assert zetting(t, [StripLoad(start=0, q=30, x1=-2, x2=2)])[-1] < breed[-1]
    fill = FillPolygon(start=0, points=TALUD, **GEWICHT)
    for fout in (lambda: Model1D(profile=klei(), loads=[fill]),
                 lambda: Model2D(profile=klei(), loads=[Lift(start=0, thickness=1, **GEWICHT)], verticals=[0]),
                 lambda: FillPolygon(start=10, end=5, points=TALUD, **GEWICHT),
                 lambda: Model2D(profile=klei(), loads=[FillPolygon(start=0, points=[(0, -1), (2, 1), (4, -1)], **GEWICHT)], verticals=[0])):
        with pytest.raises(ValueError):
            fout()


def test_verschillend_gewicht_breed_in_2d_is_1d():
    licht = dict(soil=Soil(name="licht", gamma_nat=9, gamma_sat=13))
    vlak = lambda laag, hoog: [(-1e5, laag), (-1e5, hoog), (1e5, hoog), (1e5, laag)]
    # Het lichte materiaal ligt boven, al staat het vooraan en is het eerder geplaatst
    breed = [FillPolygon(start=0, points=vlak(0.5, 4), **licht), FillPolygon(start=0, points=vlak(0, 0.5), **GEWICHT)]
    een_d = [Lift(start=0, thickness=0.5, **GEWICHT), Lift(start=0, thickness=3.5, **licht)]
    t = [100, 10000]
    a, b = zetting(t, breed), zetting(t, een_d)
    assert a[-1] > 0.7  # de waterlijn ligt in het lichte materiaal
    assert a == pytest.approx(b, rel=1e-6)


def test_opbarsten_geeft_duidelijke_fout():
    """Dichte klei op doorlatende klei bij de teen: de wateroverspanning onder de dichte laag kan niet weg."""
    dicht = Soil(name="dichte klei", gamma_nat=16.4, gamma_sat=17.3, RR=0.01, CR=0.017, Ca=0.002, cv=3e-9, POP=14)
    slap = Soil(name="slappe klei", gamma_nat=12.1, gamma_sat=12.2, RR=0.02, CR=0.124, Ca=0.03, cv=6.3e-7, POP=0.2)
    profile = SoilProfile(ground_level=3.5, groundwater_level=3.3, bottom_drained=False,
                          layers=[Layer(soil=dicht, bottom=2.5), Layer(soil=slap, bottom=-2.5)])
    fill = lambda start, h: FillPolygon(start=start, points=[(-15, 3.5), (-9, 3.5 + h), (9, 3.5 + h), (15, 3.5)], **GEWICHT)
    model = Model2D(profile=profile, loads=[fill(0, 4)], verticals=[14])
    model.calculate(1)
    with pytest.raises(RuntimeError, match=r"loses its effective stress on day .* at level 2\.\d+ m in 'slappe klei', x = 14"):
        model.calculate(10000)
    # Zoals de melding zegt: met drains is er wel evenwicht
    model.model_copy(update={"drains": Drains(spacing=1.2, bottom=-2.5)}).calculate(10000)
