# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Export naar GEOLib: wegschrijven als .sli, weer inlezen en dezelfde uitkomst krijgen."""
import math
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("geolib")

from geolib.models import DSettlementModel

from asettlement import Drains, FillPolygon, Layer, Lift, Model1D, Model2D, Soil, SoilProfile, StripLoad, UniformLoad, _sli
from asettlement._loads import buisman
from asettlement.geolib_adapter import NotSupported, calculate_dsettlement, convert_dsettlement
from exact import diep, rand
from test_dsettlement import SOMMEN

DATA = Path(__file__).with_name("dsettlement_data")
END = 5000
FILL = Soil(name="zand", gamma_nat=18, gamma_sat=20)
KLEI = Soil(name="klei", gamma_nat=14, gamma_sat=14.2, RR=0.03, CR=0.23, Ca=0.012, cv=6e-8, ch=1.5e-7, POP=9)
VEEN = Soil(name="veen", gamma_sat=10.5, RR=0.05, CR=0.4, Ca=0.025, cv=1.2e-7, OCR=1.3)
PAKKET = Soil(name="pleistoceen", gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True)
PROFIEL = SoilProfile(ground_level=0.6, groundwater_level=0.1, layers=[
    Layer(soil=KLEI, bottom=-2.5), Layer(soil=VEEN, bottom=-5), Layer(soil=PAKKET, bottom=-8)])
SLAG_1 = FillPolygon(soil=FILL, start=0, points=[(-16, 0.6), (-10, 2.6), (10, 2.6), (16, 0.6)])
SLAG_2 = FillPolygon(soil=FILL, start=60, end=400, points=[(-10, 2.6), (-7, 3.6), (7, 3.6), (10, 2.6)])


def som_1d(*loads, **kw):
    return Model1D(**dict(profile=PROFIEL, loads=loads) | kw)


def som_2d(*loads, **kw):
    return Model2D(**dict(profile=PROFIEL, loads=loads, verticals=[0, 10, 16]) | kw)


def create(model):
    return model.to_dsettlement(END)


def sli(model, end=END):
    buffer = BytesIO()
    model.to_dsettlement(end).serialize(buffer)
    return buffer.getvalue().decode("cp1252")


def heen_en_terug(model, tmp_path):
    """Via een echt .sli-bestand, zoals een gebruiker het naar D-Settlement brengt."""
    model.to_dsettlement(END).serialize(tmp_path / "som.sli")
    dm = DSettlementModel()
    dm.parse(tmp_path / "som.sli")
    terug = calculate_dsettlement(dm)
    eigen = model.calculate(END)
    paren = [(eigen, terug.results[0])] if isinstance(model, Model1D) else zip(eigen.results, terug.results, strict=True)
    for a, b in paren:
        dagen = np.r_[0.5, 10, 59, 61, 100, 399, 402, 1000, END]
        assert [b.settlement_at(d) for d in dagen] == pytest.approx([a.settlement_at(d) for d in dagen], abs=1e-4)
        assert b.excess_pressure[-1] == pytest.approx(a.excess_pressure[-1], abs=0.01)
        assert b.surface_load[-1] == pytest.approx(a.surface_load[-1], abs=0.01)


SOMMEN_1D = {
    "slagen en overhoogte": som_1d(Lift(soil=FILL, start=0, thickness=1.5), Lift(soil=FILL, start=60, end=400, thickness=1)),
    "verschillende grond": som_1d(Lift(soil=FILL, start=0, thickness=1),
                                  Lift(soil=Soil(name="licht", gamma_nat=9, gamma_sat=12), start=60, thickness=1.2)),
    "alleen druk, tijdelijk": som_1d(UniformLoad(start=10, end=400, q=30), initial_load=5, submerging=False),
    "drains, dichte onderkant": som_1d(Lift(soil=FILL, start=0, thickness=2), UniformLoad(start=60, q=-5), initial_load=3,
                                       profile=PROFIEL.model_copy(update={"bottom_drained": False}),
                                       drains=Drains(spacing=1.1, bottom=-5, start=14, pattern="square")),
    "zonder belasting": som_1d(),
}
def stijghoogten(*heads, points=()):
    per_laag = {laag: h for laag, h in zip(PROFIEL.layers, heads) if h is not None}
    return SoilProfile(ground_level=0.6, groundwater_level=0.1, heads=per_laag or points, layers=PROFIEL.layers)


SOMMEN_1D |= {
    "stijghoogte met verloop": som_1d(Lift(soil=FILL, start=0, thickness=2), profile=stijghoogten(None, rand(0.1, -1.2), -1.2)),
    "stijghoogte met sprong": som_1d(Lift(soil=FILL, start=0, thickness=2), profile=stijghoogten(None, None, 1.4)),
    "stijghoogte gelijk aan een laagrand": som_1d(Lift(soil=FILL, start=0, thickness=2), profile=stijghoogten(0.6, -2.5, 0.6)),
}
SOMMEN_2D = {
    "slagen": som_2d(SLAG_1, SLAG_2, drains=Drains(spacing=1.3, bottom=-4.5, start=7)),
    "strook op ophoging": som_2d(SLAG_1, StripLoad(start=100, end=400, q=12, x1=-3, x2=5), UniformLoad(start=20, q=2)),
    "zonder onderwaterzakken": som_2d(SLAG_2.model_copy(update={"start": 70}), SLAG_1, submerging=False, gamma_water=10),
}


@pytest.mark.parametrize("model", (SOMMEN_1D | SOMMEN_2D).values(), ids=(SOMMEN_1D | SOMMEN_2D).keys())
def test_heen_en_terug(model, tmp_path):
    heen_en_terug(model, tmp_path)


@pytest.mark.parametrize("seed", range(8))
def test_willekeurig_2d_model(seed, tmp_path):
    r = np.random.default_rng(seed)
    layers, z = [], 0.5
    for i in range(r.integers(1, 5)):
        z = round(z - r.uniform(1, 4), 3)
        CR = r.uniform(0.15, 0.4)
        layers.append(Layer(bottom=z, soil=Soil(name="laag", gamma_nat=14, gamma_sat=14 + r.uniform(0, 1), CR=CR, RR=CR / 7, Ca=CR / 20,
                                                cv=10 ** r.uniform(-7.5, -6.7), **({"POP": 12.5} if i % 2 else {"OCR": 1.4}))))
    # Slagen met verlopende dikte en schuine, ongelijke taluds, elk op de vorige
    loads, onder = [], [(-20.0, 0.5), (22.0, 0.5)]
    for i in range(3):
        a, b = onder[0][0], onder[-1][0]
        boven = [(a + r.uniform(1, 4), onder[0][1] + r.uniform(0.3, 1.2)), (b - r.uniform(1, 4), onder[-1][1] + r.uniform(0.3, 1.2))]
        loads.append(FillPolygon(soil=FILL, start=45 * i, points=[*onder, *boven[::-1]]))
        onder = boven
    drains = Drains(spacing=1.4, bottom=round(z + 0.5, 3), start=20) if seed % 2 else None
    heen_en_terug(Model2D(profile=SoilProfile(ground_level=0.5, groundwater_level=0, layers=layers), loads=loads,
                          drains=drains, verticals=[-20, -5, 3, 22]), tmp_path)


@pytest.mark.parametrize("som", [s for s, *_ in SOMMEN])
def test_echte_sommen_blijven_dezelfde_invoer(som):
    """D-Settlement-bestand -> eigen invoer -> GEOLib -> eigen invoer."""
    dm = DSettlementModel()
    dm.parse(DATA / f"{som}.sli")
    for x, model in convert_dsettlement(dm).items():
        if any(abs(l.bottom - round(l.bottom, 3)) > 1e-6 for l in model.profile.layers):
            continue  # verlopende laag: het niveau valt tussen twee millimeters
        terug = convert_dsettlement(model.to_dsettlement(1000))[x]
        assert terug.profile.tops == pytest.approx(model.profile.tops)
        assert terug.profile.heads == model.profile.heads
        for a, b in zip(model.profile.layers, terug.profile.layers, strict=True):
            assert b.soil.model_dump(exclude={"name"}) == pytest.approx(a.soil.model_dump(exclude={"name"}))
        assert len(terug.loads) == len(model.loads) and terug.initial_load == pytest.approx(model.initial_load)
        assert (terug.drains, terug.submerging, terug.profile.bottom_drained) == (model.drains, model.submerging, model.profile.bottom_drained)


def test_brede_ophoging_is_oneindig_breed():
    breed = convert_dsettlement(SOMMEN_1D["slagen en overhoogte"].to_dsettlement(END))[0]
    x = [p[0] for p in breed.loads[0].points]
    assert buisman(min(x), max(x), 1, 1, 0, np.array([11.1]))[0] == pytest.approx(1, abs=1e-5)


def test_knik_in_stijghoogte_splitst_de_laag():
    """Punten midden in een laag: D-Settlement kent alleen waarden op laagranden."""
    model = som_1d(Lift(soil=FILL, start=0, thickness=2), profile=stijghoogten(points=diep((-1, 0.1), (-3.5, -0.8), (-3.5, -1.5))))
    terug = convert_dsettlement(create(model))[0]
    assert terug.profile.tops == [0.6, -1, -2.5, -3.5, -5]
    assert terug.profile.heads == {1: rand(0.1, -0.44), 2: rand(-0.44, -0.8), 3: -1.5, 4: -1.5}
    assert terug.calculate(END).at(x=0).settlement[-1] == pytest.approx(model.calculate(END).settlement[-1], abs=1e-4)


def test_na_het_einde_telt_niet_mee():
    """Wat na `end` gebeurt, hoeft ook niet op een hele dag te vallen."""
    s = _sli.section(sli(som_1d(Lift(soil=FILL, start=0, end=200.5, thickness=1), Lift(soil=FILL, start=150.5, thickness=1),
                                drains=Drains(spacing=1, bottom=-4, start=300)), end=100), "NON-UNIFORM LOADS")
    assert "1 = number of items" in s and "0  18.0  20.0  0   0 = Time" in s


def test_namen():
    """Uniek, hooguit 25 tekens en leesbaar in het .sli-bestand."""
    lang = "slappe klei met heel veel organisch materiaal"
    soils = [KLEI.model_copy(update={"name": n, "POP": 5.0 + i}) for i, n in enumerate((lang, lang, "Klei", "klei", "≤ β\nx"))]
    profile = SoilProfile(ground_level=0, groundwater_level=0, layers=[Layer(soil=s, bottom=-1 - i) for i, s in enumerate(soils)])
    namen = list(_sli.soils(sli(som_1d(profile=profile))))
    assert len({n.casefold() for n in namen}) == 5 and all(len(n) <= 25 for n in namen)
    # Dezelfde grond in twee lagen is één materiaal
    twee = SoilProfile(ground_level=0, groundwater_level=0, layers=[Layer(soil=KLEI, bottom=-1), Layer(soil=VEEN, bottom=-2), Layer(soil=KLEI, bottom=-3)])
    assert list(_sli.soils(sli(som_1d(profile=twee)))) == ["klei", "veen"]


def test_afronden_op_millimeters_geeft_waarschuwing():
    with pytest.warns(UserWarning, match="drain diameter 0.0662085 m becomes 0.066 m"):
        som_1d(drains=Drains(spacing=1, bottom=-4, diameter=2 * 0.104 / math.pi)).to_dsettlement(END)


@pytest.mark.parametrize("model, melding", [
    (som_1d(Lift(soil=FILL, start=0, duration=5, thickness=1)), "duration"),
    (som_1d(Lift(soil=FILL, start=0.5, thickness=1)), "day 0.5"),
    (som_1d(Lift(soil=FILL, start=0, end=10, thickness=1), Lift(soil=FILL, start=20, thickness=1)), "has been removed"),
    (som_1d(drains=Drains(spacing=1, bottom=-4, discharge_capacity=0.5)), "discharge capacity"),
    (som_1d(drains=Drains(spacing=1, bottom=-4, smear_diameter=0.2, smear_ratio=3)), "smear"),
    (som_1d(profile=PROFIEL.model_copy(update={"top_drained": False})), "undrained top"),
    (som_1d(profile=SoilProfile(ground_level=0, groundwater_level=0, layers=[
        Layer(soil=KLEI, bottom=-1), Layer(soil=VEEN.model_copy(update={"t0": 2.0}), bottom=-2)])), "t0"),
    (som_2d(SLAG_1.model_copy(update={"start": 90}), SLAG_2), "does not rest on the surface"),
    (som_2d(SLAG_1, SLAG_1.model_copy(update={"start": 5})), "does not rest on the surface"),
])
def test_weigert_wat_d_settlement_niet_kent(model, melding):
    with pytest.raises(NotSupported, match=melding):
        model.to_dsettlement(END)


@pytest.mark.parametrize("end", [0, 10.5, math.inf, 200_000])
def test_weigert_einddatum(end):
    with pytest.raises(NotSupported, match="end"):
        som_1d().to_dsettlement(end)
