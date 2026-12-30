# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Stijghoogte per laag of met losse punten: beginspanning, zetting en foutmeldingen."""
import math

import numpy as np
import pytest

from exact import diep, over_x, rand
from asettlement import FillPolygon, Layer, LayerHead, Lift, Model1D, Model2D, Settings, Soil, SoilProfile, UniformLoad, _sli

FIJN = Settings(cell_size=0.02, max_cell_size=0.02)
KLEI = Soil(name="klei", gamma_nat=15, gamma_sat=15, RR=0.03, CR=0.2, Ca=0.01, cv=1e-7, OCR=1.2)
ZAND = Soil(name="zand", gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True)


def profiel(klei=None, zand=None, water=-0.5, heads=(), **kw):
    lagen = [Layer(soil=KLEI, bottom=-6), Layer(soil=ZAND, bottom=-10)]
    per_laag = {laag: head for laag, head in zip(lagen, (klei, zand)) if head is not None}
    return SoilProfile(ground_level=0, groundwater_level=water, heads=per_laag or heads, layers=lagen, **kw)


def begin(profile, **kw):
    """σ'0 als functie van het niveau, binnen de laag waar het niveau in ligt."""
    r = Model1D(profile=profile, settings=FIJN, **kw).calculate(1)
    return lambda *levels: np.array([np.interp(-y, -r.levels, r.initial_stress) for y in levels])


@pytest.mark.parametrize("water, verwacht", [
    # Effectieve beginspanning uit D-Settlement: bm3-5a (water boven maaiveld) en bm3-5c (water onderin het profiel)
    (1.0, {0.2: 85.5, -0.5: 107.5, -1.5: 140, -2.8: 153.75, -3.5: 140.625, -4.2: 127.5, -5.5: 202.5, -6.75: 178.75, -7.75: 239.5, -9: 186.5}),
    (-6.5, {0.2: 103.75, -0.5: 114.75, -1.5: 129.5, -2.8: 145.75, -3.5: 154.5, -4.2: 163.25, -5.5: 181.75, -6.75: 176.5, -7.75: 216, -9: 163}),
])
def test_beginspanning_gelijk_aan_d_settlement(water, verwacht):
    """Verloop, sprongen, lagen zonder waterspanning (stijghoogte = niveau) en stijghoogten onder de laag zelf."""
    gewicht = [(12.5, 15), (17, 20), (12.5, 15), (12.5, 15), (17, 20), (12.5, 15), (12, 18), (12.5, 15)]
    onder = [0, -1, -2, -5, -6, -7.5, -8, -10]
    head = [rand(2, 3), 1, rand(-6.5, -4.125), rand(-4.125, 3), rand(-5, -6), rand(-6.5, 2), rand(-7.5, -8), rand(3, -6.5)]
    layers = [Layer(soil=KLEI.model_copy(update={"gamma_nat": n, "gamma_sat": s}), bottom=b)
              for (n, s), b in zip(gewicht, onder)]
    sigma = begin(SoilProfile(ground_level=0.5, groundwater_level=water, layers=layers, heads=dict(zip(layers, head))), initial_load=100, gamma_water=10)
    assert sigma(*verwacht) == pytest.approx(list(verwacht.values()), abs=0.02)


def test_laag_zonder_stijghoogte_is_freatisch():
    basis, zand = begin(profiel()), begin(profiel(zand=-2.5))
    assert zand(-3, -5.9) == pytest.approx(basis(-3, -5.9), abs=1e-9)
    assert zand(-6.1, -9) - basis(-6.1, -9) == pytest.approx(2 * 9.81)


def test_verloop_begint_op_de_grondwaterstand():
    verschil = begin(profiel(klei=rand(-0.5, -2.5), zand=-2.5))(-0.3, -3.25, -5.5) - begin(profiel())(-0.3, -3.25, -5.5)
    assert verschil == pytest.approx([0, 9.81, 2 * 9.81 * 5 / 5.5], abs=0.01)


def test_losse_punten():
    """Boven het eerste punt freatisch, onder het laatste constant, ertussen lineair; een sprong mag."""
    basis = begin(profiel())
    s = begin(profiel(heads=diep((-2, -0.5), (-4, -1.5), (-7, -1.5), (-7, -3))))
    y = (-1, -3, -5, -6.9, -7.1, -9.5)
    assert (basis(*y) - s(*y)) / -9.81 == pytest.approx([0, 0.5, 1, 1, 2.5, 2.5], abs=1e-3)
    # Punten op de laagranden geven hetzelfde als een verloop per laag
    a = begin(profiel(heads=diep((-0.5, -0.5), (-6, -2.5))))(*y)
    assert a == pytest.approx(begin(profiel(klei=rand(-0.5, -2.5), zand=-2.5))(*y), abs=1e-9)


def test_waterspanning_wordt_niet_negatief():
    """Stijghoogte halverwege het zand: daarboven is er geen waterspanning."""
    s = begin(profiel(zand=-8))
    totaal = 6 * 15 + np.array([1, 3]) * 20
    assert s(-7, -9) == pytest.approx(totaal - [0, 9.81], abs=0.05)


def test_zonder_afwijking_verandert_er_niets():
    ophoging = [Lift(soil=ZAND, start=0, thickness=2)]
    # Een los punt geeft daar een fijner grid; daarom een gelijkmatig grid, waarin het punt op een celrand ligt
    a, b, c = (Model1D(profile=p, loads=ophoging, settings=FIJN).calculate(3000).settlement
               for p in (profiel(), profiel(klei=-0.5, zand=rand(-0.5, -0.5)), profiel(heads=diep((-3, -0.5)))))
    assert (a == b).all() and a == pytest.approx(c, abs=1e-9)


def test_zetting_bij_lagere_stijghoogte():
    """Een constante extra σ'0 in de klei is hetzelfde als een voorbelasting die al is geconsolideerd."""
    laag = Layer(soil=KLEI, bottom=-6)
    onder_water = lambda **kw: SoilProfile(ground_level=0, groundwater_level=0, layers=[laag], **kw)
    q = [UniformLoad(start=0, q=40)]
    a = Model1D(profile=onder_water(heads={laag: 2.0}), loads=q, initial_load=30, submerging=False).calculate(5000)
    b = Model1D(profile=onder_water(), loads=q, initial_load=30 - 2 * 9.81, submerging=False).calculate(5000)
    assert a.settlement == pytest.approx(b.settlement, rel=1e-6) and a.settlement[-1] > 0.1


def test_in_2d_en_json():
    model = Model2D(profile=profiel(klei=rand(-0.5, -2.5), zand=-2.5), verticals=[0, 12],
                    loads=[FillPolygon(soil=ZAND, start=0, points=[(-12, 0), (-8, 2), (8, 2), (12, 0)])])
    assert Model2D.model_validate_json(model.model_dump_json()) == model
    assert model.model_dump(mode="json")["profile"]["heads"] == {"0": {"top": -0.5, "bottom": -2.5}, "1": -2.5}  # plaats van de laag
    assert Model2D.model_json_schema()
    midden = model.calculate(5000).at(x=0)
    freatisch = model.model_copy(update={"profile": profiel()}).calculate(5000).at(x=0)
    assert midden.initial_stress[-1] - freatisch.initial_stress[-1] == pytest.approx(2 * 9.81)
    assert midden.settlement[-1] < freatisch.settlement[-1]


@pytest.mark.parametrize("maak, melding", [
    (lambda: Layer(soil=KLEI, bottom=-6, head=-1), "head"),
    (lambda: profiel(heads={Layer(soil=KLEI, bottom=-7): -1}), "'klei' that is not in this soil profile"),
    (lambda: LayerHead(-0.5, -2.5), "positional"),
    (lambda: profiel(klei=(-0.5, -2.5)), r"1 validation(.|\n)*use HeadAtX\(x=..., head=...\) for every point, or LayerHead"),
    (lambda: profiel(heads=[(-3, -1)]), r"1 validation(.|\n)*use HeadAtLevel\(level=..., head=...\) for every point"),
    (lambda: profiel(heads=over_x((0, -1), (9, -2))), "HeadAtLevel"),
    (lambda: profiel(water=[(0, -1), (9, -2)]), "HeadAtX"),
    (lambda: profiel(heads={2: -1}), "not in this soil profile"),
    (lambda: profiel(heads=diep((-3, -1), (-2, -1))), "top to bottom"),
    (lambda: profiel(heads=diep((-3, -1), (-3, -2), (-3, -3))), "top to bottom"),
    (lambda: profiel(heads=diep((-0.2, -1))), "above the groundwater"),
    (lambda: profiel(klei=math.nan), "finite"),
    (lambda: Model1D(profile=profiel(zand=6)).calculate(1), "not positive at level -6.0. m; check the unit weights and the hydraulic heads"),
])
def test_foutmeldingen(maak, melding):
    with pytest.raises((ValueError, TypeError), match=melding):
        maak()


def test_stijghoogtelijnen_uit_d_settlement():
    """Lijn 0 = geen waterspanning, 99 = lineair tussen de lijnen erboven en eronder (indeling van bm3-5a)."""
    lijnen = [1.0, 2.0, 3.0, -6.5]
    lagen = [(0.5, 0, 2, 3), (0, -1, 1, 1), (-1, -2, 4, 99), (-2, -5, 99, 3), (-5, -6, 0, 0), (-6, -7.5, 4, 2)]
    assert _sli._heads(lagen, lijnen, 1.0) == [
        rand(2, 3), None, rand(-6.5, -4.125), rand(-4.125, 3), rand(-5, -6), rand(-6.5, 2)]
    for fout in ([(0, -1, 99, 1)], [(0, -1, 1, 99)], [(0, -1, 0, 0), (-1, -2, 99, 1)]):
        with pytest.raises(_sli.NotSupported, match="99"):
            _sli._heads(fout, lijnen, 1.0)
