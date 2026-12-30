# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Verlopend maaiveld, verlopende lagen, grondwater en stijghoogte in een dwarsprofiel."""
from io import BytesIO

import numpy as np
import pytest

from exact import diep, over_x, rand
from asettlement import (Drains, FillPolygon, Layer, Lift, Model1D, Model2D, Settings, Soil, SoilProfile, StripLoad,
                         UniformLoad, _core, _submerging)

KLEI = Soil(name="klei", gamma_nat=15, gamma_sat=15.5, RR=0.03, CR=0.2, Ca=0.01, cv=1e-7, OCR=1.2)
VEEN = Soil(name="veen", gamma_nat=11, gamma_sat=11, RR=0.05, CR=0.35, Ca=0.02, cv=2e-7, POP=8)
ZAND = Soil(name="zand", gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True)
FILL = Soil(name="ophoogzand", gamma_nat=18, gamma_sat=20)

# Maaiveld van +1 naar -1; het veen wigt uit bij x = 10
MAAIVELD = [(-20, 1.0), (0, 1.0), (20, -1.0)]
KLEILAAG = Layer(soil=KLEI, bottom=[(-20, -2.0), (10, -4.0), (20, -4.5)])
VEENLAAG = Layer(soil=VEEN, bottom=[(-20, -5.0), (10, -4.0), (20, -4.5)])
ZANDLAAG = Layer(soil=ZAND, bottom=-9.0)
SCHUIN = SoilProfile(
    ground_level=MAAIVELD, groundwater_level=over_x((-20, 0.2), (20, -1.4)), layers=[KLEILAAG, VEENLAAG, ZANDLAAG],
    heads={KLEILAAG: rand(over_x((-20, 0.2), (20, -1.4)), over_x((-20, -0.5), (20, -2.0))),
           VEENLAAG: over_x((-20, -0.5), (20, -2.0)), ZANDLAAG: -2.0})


def plat(x):
    """Hetzelfde profiel op één plek, met de hand uitgerekend."""
    f = lambda *punten: float(np.interp(x, *zip(*punten)))
    klei, veen = f((-20, -2), (10, -4), (20, -4.5)), f((-20, -5), (10, -4), (20, -4.5))
    boven, onder = f((-20, 0.2), (20, -1.4)), f((-20, -0.5), (20, -2))
    heads = {Layer(soil=KLEI, bottom=klei): rand(boven, onder)}
    heads |= {Layer(soil=VEEN, bottom=veen): onder} if klei - veen > 1e-6 else {}
    heads |= {Layer(soil=ZAND, bottom=-9): -2}
    return SoilProfile(ground_level=f(*MAAIVELD), groundwater_level=boven, layers=list(heads), heads=heads)


@pytest.mark.parametrize("x", [-30, -20, -7.3, 4, 10, 16, 25])
def test_elke_verticaal_is_een_eigen_laagopbouw(x):
    """Zonder spreiding is een verticaal gewoon een 1D-som met de grond ter plaatse."""
    kw = dict(loads=[UniformLoad(start=0, q=30)], drains=Drains(spacing=1.5, bottom=-3, start=20), initial_load=2)
    a, b = Model2D(profile=SCHUIN, verticals=[x], **kw).calculate(3000).at(x=x), Model1D(profile=plat(x), **kw).calculate(3000)
    assert a.settlement == pytest.approx(b.settlement, rel=1e-9) and a.settlement[-1] > 0.1
    assert a.levels == pytest.approx(b.levels) and a.initial_stress == pytest.approx(b.initial_stress)
    assert a.excess_pressure == pytest.approx(b.excess_pressure, abs=1e-6)


def test_punten_op_gelijke_hoogte_geven_hetzelfde_als_een_getal():
    fill = FillPolygon(soil=FILL, start=0, points=[(-12, 0), (-8, 2), (8, 2), (12, 0)])
    lijn = lambda y: [(-50, y), (50, y)]
    water = lambda y: over_x((-50, y), (50, y))
    som = lambda f, w: Model2D(loads=[fill, StripLoad(start=100, q=10, x1=-2, x2=2)], verticals=[0, 10, 15], profile=SoilProfile(
        ground_level=f(0), groundwater_level=w(-0.5), heads={0: rand(w(-0.5), w(-1))},
        layers=[Layer(soil=KLEI, bottom=f(-5)), Layer(soil=ZAND, bottom=f(-8))]))
    a, b = som(float, float).calculate(3000), som(lijn, water).calculate(3000)
    for p, q in zip(a.results, b.results):
        assert q.settlement == pytest.approx(p.settlement, abs=1e-9)


def test_uitwiggende_laag():
    uit = Model2D(profile=SCHUIN, loads=[UniformLoad(start=0, q=30)], verticals=[-10, 15]).calculate(1000)
    veen = SCHUIN.layers[1]
    assert set(uit.at(x=-10).cell_layers) == {0, 1, 2} and set(uit.at(x=15).cell_layers) == {0, 2}
    assert 0 < uit.at(x=-10).degree_of_consolidation(100, veen) <= 100
    assert uit.at(x=15).degree_of_consolidation(100, SCHUIN.layers[2]) == 100
    with pytest.raises(ValueError, match="no thickness at this vertical"):
        uit.at(x=15).degree_of_consolidation(100, veen)
    pytest.importorskip("matplotlib").use("Agg")
    namen = {t.get_text() for t in uit.at(x=15).plot_depth([10, 1000]).axes[2].texts}
    assert namen == {"klei", "zand"}


# --------------------------------------------------------------- Spreiding

def buisman_numeriek(x, level, xs, p, y):
    """Som van strookjes met belasting p op hoogte y; concentratiefactor 4."""
    m, dx = (xs[1:] + xs[:-1]) / 2, np.diff(xs)
    z, r2 = y(m) - level, (m - x) ** 2 + (y(m) - level) ** 2
    return np.sum(np.where(z > 0, 0.75 * p(m) * dx * np.maximum(z, 0) ** 4 / r2**2.5, 0))


def spanning(model, x):
    """Spanningstoename per niveau op x, direct na het plaatsen van de belasting (σ' + u - σ'0)."""
    r = _core.run(model, 10, x)
    toename = r.effective_stress[-1] + r.excess_pressure[-1] - r.initial_stress
    return r.levels, toename, r


SLOOT = SoilProfile(ground_level=[(-20, 0), (-6, 0), (-3, -3), (3, -3), (6, 0), (20, 0)], groundwater_level=-4, layers=[Layer(soil=KLEI, bottom=-9)])


def test_spreiding_vanaf_het_echte_niveau():
    """Ophoging naast een sloot: in de bodem van de sloot, 3 m lager, komt meteen spanning aan. Zo ook in D-Settlement (bm3-12)."""
    fill = FillPolygon(soil=FILL, start=0, points=[(6, 0), (8, 2), (16, 2), (18, 0)])
    model = Model2D(profile=SLOOT, loads=[fill], verticals=[2], submerging=False)
    xs = np.linspace(6, 18, 20001)
    dikte = lambda m: 18 * np.interp(m, [6, 8, 16, 18], [0, 2, 2, 0])
    for x in (2.0, 4.5, 6.5):
        levels, q, _ = spanning(model, x)
        verwacht = [buisman_numeriek(x, y, xs, dikte, np.zeros_like) for y in levels[::4]]
        assert q[::4] == pytest.approx(verwacht, abs=0.02)
    assert spanning(model, 2.0)[1][0] > 0.4


def test_geen_spanning_boven_de_belasting():
    fill = FillPolygon(soil=FILL, start=0, points=[(-3, -3), (-3, -2), (3, -2), (3, -3)])
    model = Model2D(profile=SLOOT.model_copy(update={"ground_level": ((-20, 0), (-3.01, 0), (-3, -3), (3, -3), (3.01, 0), (20, 0))}),
                    loads=[fill], verticals=[5], submerging=False)
    levels, q, r = spanning(model, 5.0)
    assert q[levels > -3] == pytest.approx(0, abs=0.05) and q[levels < -5].min() > 1
    assert r.surface_load[-1] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("x", [-2.0, 1.0, 4.0, 9.0, 13.0])
def test_ophoging_op_een_talud(x):
    """1 m grond evenwijdig aan een talud van 1:2, en dezelfde druk als strookbelasting."""
    profile = SoilProfile(ground_level=[(0, 4), (8, 0)], groundwater_level=-0.5, layers=[Layer(soil=KLEI, bottom=-6)])
    maaiveld = lambda m: np.interp(m, [0, 8], [4, 0])
    fill = FillPolygon(soil=FILL, start=0, points=[(0, 4), (8, 0), (8, 1), (0, 5)])
    verwacht = lambda levels: [buisman_numeriek(x, y, np.linspace(0, 8, 80001), lambda m: np.full_like(m, 18), maaiveld) for y in levels[1::4]]
    for load in (fill, StripLoad(start=0, q=18, x1=0, x2=8)):
        levels, q, r = spanning(Model2D(profile=profile, loads=[load], verticals=[x], submerging=False), x)
        assert q[1::4] == pytest.approx(verwacht(levels), abs=0.15)
        # Aan het oppervlak komt er iets bij van de hoger gelegen belasting op het talud ernaast
        assert 18 <= r.surface_load[-1] < 21.5 if 0 < x < 8 else r.surface_load[-1] < 0.4


# -------------------------------------------------------- Onderwaterzakken

def test_onderwaterzakken_midden_onder_een_brede_ophoging():
    """Ver van de randen geldt de 1D-som met de grond ter plaatse, ook als het maaiveld verloopt."""
    profile = SoilProfile(ground_level=[(-100, 0.2), (100, 1.2)], groundwater_level=0, layers=[Layer(soil=VEEN, bottom=-5)])
    model = Model2D(profile=profile, verticals=[-40, 0, 40],
                    loads=[FillPolygon(soil=FILL, start=0, points=[(-100, 0.2), (100, 1.2), (100, 4.2), (-100, 3.2)])])
    uit = model.calculate(3000)
    for x in model.verticals:
        een = Model1D(profile=profile._at(x)[0], loads=[Lift(soil=FILL, start=0, thickness=3)]).calculate(3000)
        assert een.surface_load[-1] < 54 - 1  # er zakt echt grond onder water
        assert uit.at(x=x).settlement[-1] == pytest.approx(een.settlement[-1], rel=2e-3)
        assert uit.at(x=x).surface_load[-1] == pytest.approx(een.surface_load[-1], abs=0.2)


def test_hulpverticalen_volgen_ook_de_grond():
    """Weinig hulpverticalen geven bijna hetzelfde als een fijne verdeling, met een knik in de lagen onder de ophoging."""
    profile = SoilProfile(ground_level=[(-20, 1), (20, 0)], groundwater_level=-0.2, layers=[
        Layer(soil=VEEN, bottom=[(-20, -2), (-3, -2), (4, -6)]), Layer(soil=ZAND, bottom=-9)])
    boven = [(-14, 2.85), (12, 3.2)]
    fill = FillPolygon(soil=FILL, start=0, points=[(-18, 0.95), (17, 0.075), *boven[::-1]])
    model = Model2D(profile=profile, loads=[fill], verticals=[-16, -3, 4, 14, 18])
    assert {-3, 4} <= set(_submerging.auxiliary_verticals(model))
    grof = model.calculate(2000)
    fijn = _submerging.calculate(model, 2000, points=np.linspace(-18, 17, 36), settings=Settings())
    for x, r in zip(grof.x, grof.results):
        assert r.settlement[-1] == pytest.approx(_core.run(model, 2000, x, fijn).settlement[-1], abs=0.015)


# --------------------------------------------------------- D-Settlement

def test_tutorial_2_als_eigen_dwarsprofiel():
    """Tutorial-2c van D-Settlement (verlopend maaiveld, acht slagen, drains) met alleen onze eigen invoer."""
    klei = Soil(name="klei", gamma_nat=13.94, gamma_sat=13.94, RR=0.132, CR=0.237, Ca=0.0262, cv=2.47e-8, POP=5.12)
    veen = Soil(name="veen", gamma_nat=10.15, gamma_sat=10.15, RR=0.186, CR=0.409, Ca=0.0312, cv=3.05e-7, POP=7.88)
    pleistoceen = Soil(name="pleistoceen", gamma_nat=17, gamma_sat=20, RR=0.0001, CR=0.0023, Ca=1e-7, POP=0, drained=True)
    profile = SoilProfile(ground_level=[(35, -1.9), (50, -1.86), (67, -1.83)], groundwater_level=-2.2, layers=[
        Layer(soil=klei, bottom=-2.15), Layer(soil=veen, bottom=-7.6), Layer(soil=pleistoceen, bottom=-15)])
    drains = Drains(spacing=1, bottom=-7.5, diameter=0.0656)
    vorm = [(0, -1.9), (3.004, -0.9), (7.511, 0.6), (12.017, 2.1), (16.524, 3.6), (21.931, 5.4), (27.039, 7.1), (31.245, 8.5), (35, 9.75)]
    rechts = [(103, -1.83), (100.109, -0.9), (95.446, 0.6), (90.782, 2.1), (86.119, 3.6), (80.523, 5.4), (75.238, 7.1), (70.886, 8.5), (67, 9.75)]
    loads = []
    for i, dag in enumerate((0, 14, 35, 56, 77, 98, 119, 140)):
        onder = [vorm[0], (35, -1.9), (50, -1.86), (67, -1.83), rechts[0]] if i == 0 else [vorm[i], rechts[i]]
        loads.append(FillPolygon(soil=FILL, start=dag, points=[*onder, rechts[i + 1], vorm[i + 1]]))
    uit = Model2D(profile=profile, loads=loads, drains=drains, verticals=[35, 50, 67]).calculate(10000)
    for x, zetting in ((35, 3.7511), (50, 3.7717), (67, 3.6666)):
        assert uit.at(x=x).settlement[-1] == pytest.approx(zetting, rel=1.5e-3)


def heen_en_terug(model, end=3000):
    from geolib.models import DSettlementModel
    from asettlement.geolib_adapter import calculate_dsettlement, convert_dsettlement
    dm = model.to_dsettlement(end)
    assert isinstance(dm, DSettlementModel)
    terug = next(iter(convert_dsettlement(dm).values()))
    eigen, gelezen = model.calculate(end), calculate_dsettlement(dm)
    for a, b in zip(eigen.results, gelezen.results, strict=True):
        assert b.initial_stress == pytest.approx(a.initial_stress, abs=1e-3)
        assert b.settlement[-1] == pytest.approx(a.settlement[-1], abs=2e-4)
        assert b.settlement_at(100) == pytest.approx(a.settlement_at(100), abs=5e-4)
    return terug


def test_export_van_een_verlopend_profiel():
    pytest.importorskip("geolib")
    loads = [FillPolygon(soil=FILL, start=0, points=[(-15, 1), (0, 1), (12, -0.2), (6, 2.5), (-12, 2.5)]),
             FillPolygon(soil=FILL, start=60, points=[(-12, 2.5), (6, 2.5), (3, 3.5), (-10, 3.5)])]
    model = Model2D(profile=SCHUIN, loads=loads, verticals=[-15, -5, 0, 6, 12, 18])
    terug = heen_en_terug(model)
    assert terug.profile.layers[1].bottom == ((-32.0, -5.0), (-20.0, -5.0), (10.0, -4.0), (20.0, -4.5), (32.0, -4.5)) or \
        [p for p in terug.profile.layers[1].bottom if -20 <= p[0] <= 20] == [(-20, -5), (10, -4), (20, -4.5)]


@pytest.mark.parametrize("seed", range(5))
def test_export_van_willekeurige_profielen(seed):
    pytest.importorskip("geolib")
    r = np.random.default_rng(seed)
    xs = [-20, *sorted(r.choice(np.arange(-15, 16), 3, replace=False).tolist()), 20]
    lijn = lambda laag, hoog: [(float(x), round(float(r.uniform(laag, hoog)), 3)) for x in xs]
    maaiveld = lijn(0.4, 1.4)
    profile = SoilProfile(ground_level=maaiveld, groundwater_level=over_x(*lijn(-0.6, 0.3)), layers=[
        Layer(soil=KLEI, bottom=lijn(-3, -1)), Layer(soil=VEEN, bottom=lijn(-6, -3.5)), Layer(soil=ZAND, bottom=lijn(-9, -7))],
        heads={0: rand(over_x(*lijn(-0.6, 0)), over_x(*lijn(-1.5, 0))), 2: over_x(*lijn(-2, 1))})
    fill = FillPolygon(soil=FILL, start=0, points=[*maaiveld, (15, 3), (-15, 3.4)])
    heen_en_terug(Model2D(profile=profile, loads=[fill], verticals=[-18, 0, 11.5]))


def test_json():
    model = Model2D(profile=SCHUIN, verticals=[0])
    assert Model2D.model_validate_json(model.model_dump_json()) == model


# ------------------------------------------------------------ Foutmeldingen

def profiel(maaiveld=0, water=-0.5, onder=(-5, -8), **kw):
    return SoilProfile(ground_level=maaiveld, groundwater_level=water, layers=[Layer(soil=s, bottom=b) for s, b in zip((KLEI, ZAND), onder)], **kw)


def som(points, **kw):
    return Model2D(profile=profiel([(-10, 0), (10, 1)], **kw), loads=[FillPolygon(soil=FILL, start=0, points=points)], verticals=[0])


@pytest.mark.parametrize("maak, melding", [
    (lambda: profiel(onder=([(0, -5), (10, -9)], -8)), "bottom -8 is not below its top -9 at x = 10"),
    (lambda: profiel(maaiveld=[(0, 0), (10, -6)]), "'klei': bottom -5 is not below its top -6 at x = 10"),
    (lambda: profiel(maaiveld=[(0, 0), (10, -8)], onder=([(0, -5), (10, -8)], -8)), "no thickness at x = 10"),
    (lambda: profiel(maaiveld=[(5, 0), (5, -1)]), "ascending x"),
    (lambda: profiel(maaiveld=[(5, 0)]), "at least 2"),
    (lambda: profiel(water=over_x((0, -1), (9, -2)), heads=diep((-3, -1))), "constant groundwater level"),
    (lambda: Model1D(profile=profiel([(0, 0), (10, 1)])), "need a Model2D"),
    (lambda: som([(-10, 0), (10, 0), (8, 3), (-8, 3)]), "below ground level"),
    (lambda: som([(-10, 0), (10, 1.5), (8, 3), (-8, 3)]), "must rest on the ground or on another fill"),
    (lambda: Model2D(profile=profiel([(-10, 0), (10, -4)]), drains=Drains(spacing=1, bottom=-3), verticals=[0]), "drain tip"),
])
def test_foutmeldingen(maak, melding):
    with pytest.raises(ValueError, match=melding):
        maak()


def test_export_weigert():
    pytest.importorskip("geolib")
    from asettlement.geolib_adapter import NotSupported
    schuin = [(-10, 0), (10, 1)]
    for model, melding in (
        (Model2D(profile=profiel(schuin), loads=[StripLoad(start=0, q=5, x1=0, x2=4)], verticals=[0]), "strip load on sloping"),
        (Model2D(profile=profiel(schuin, heads=diep((-3, -1))), verticals=[0]), "fixed levels in sloping layers"),
        (Model2D(profile=profiel(water=over_x((-10, -1), (10, -2))), drains=Drains(spacing=1, bottom=-4), verticals=[0]), "sloping groundwater"),
    ):
        with pytest.raises(NotSupported, match=melding):
            model.to_dsettlement(100)
