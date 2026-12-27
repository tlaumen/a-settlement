# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""De publieke API: invoercontrole, JSON en de methoden op het resultaat."""
import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

import asettlement
from asettlement import Drains, FillPolygon, Layer, Lift, Model1D, Model2D, Result1D, Result2D, Soil, SoilProfile
from asettlement import UniformLoad

KLEI = dict(name="klei", gamma_nat=14, gamma_sat=14, RR=0.03, CR=0.23, Ca=0.012, cv=2e-8, OCR=1.3)
ZAND = dict(name="zand", gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True)
FILL = dict(soil=Soil(name="ophoogzand", gamma_nat=18, gamma_sat=20))
BOVEN, ONDER = Layer(soil=Soil(**KLEI), bottom=-4), Layer(soil=Soil(**ZAND), bottom=-6)
PROFIEL = SoilProfile(ground_level=1.2, groundwater_level=0.7, layers=[BOVEN, ONDER])
MODEL = Model1D(profile=PROFIEL, drains=Drains(spacing=1.2, bottom=-4, start=7),
                loads=[Lift(start=0, thickness=2, **FILL), Lift(start=30, end=270, thickness=1.5, **FILL)])
R = MODEL.calculate(10950)


def test_json_heen_en_terug():
    tekst = MODEL.model_dump_json()
    assert Model1D.model_validate_json(tekst) == MODEL
    assert json.loads(tekst)["loads"][0]["end"] == "Infinity"
    assert (Model1D.model_validate_json(tekst).calculate(10950).settlement == R.settlement).all()
    terug = Result1D.model_validate_json(R.model_dump_json())
    assert (terug.strain == R.strain).all() and terug.degree_of_consolidation(270, BOVEN) == R.degree_of_consolidation(270, BOVEN)
    # Weglaten mag ook, en het schema is strikte JSON (nodig voor OpenAPI)
    for model in (Model1D, Model2D, Result1D, Result2D):
        for mode in ("validation", "serialization"):
            json.dumps(model.model_json_schema(mode=mode), allow_nan=False)
    assert Lift.model_validate_json('{"start": 0, "thickness": 1, "soil": {"name": "zand", "gamma_nat": 18, "gamma_sat": 20}}').end == math.inf


def test_zetting_en_restzetting():
    op = lambda dag: R.settlement[R.times == dag].item()
    assert R.settlement_at(270) == op(270) and R.settlement_at(10950) == op(10950) and R.settlement_at(0) == 0
    assert R.residual_settlement(270, 10950) == op(10950) - op(270)
    # Tussen twee opgeslagen dagen lineair
    a, b = R.times[60:62]
    assert R.settlement_at(0.25 * a + 0.75 * b) == pytest.approx(0.25 * op(a) + 0.75 * op(b))
    for dag in (-1, 10951, math.nan):
        with pytest.raises(ValueError, match="from day 0 to 10950"):
            R.settlement_at(dag)
    with pytest.raises(ValueError):
        R.residual_settlement(270, 100)


def test_opgeslagen_dagen():
    """Elke dag dat er iets verandert, daarna een oplopende reeks vanaf 0,1 dag, en het einde."""
    t = R.times
    assert (np.diff(t) > 0).all() and t[0] == 0 and t[-1] == 10950
    for dag in (0, 7, 30, 270):  # slagen, start van de drains en verwijderen van de overhoogte
        assert dag in t and np.isclose(t, dag + 0.1).any()
    langzaam = Model1D(profile=PROFIEL, loads=[Lift(start=10, duration=20, thickness=2, **FILL)]).calculate(100).times
    assert {10, 30} <= set(langzaam)
    assert 270 not in MODEL.calculate(200).times


@pytest.mark.parametrize("dag", [3.3, 7.4, 31.7, 160, 271.5, 4000])
def test_interpolatiefout(dag):
    """Tegen een som die precies op die dag eindigt."""
    precies = MODEL.calculate(dag)
    assert R.settlement_at(dag) == pytest.approx(precies.settlement[-1], abs=0.004)
    assert R._at(R.excess_pressure, dag) == pytest.approx(precies.excess_pressure[-1], abs=0.6)


def test_standaardgrid():
    """0,05 m aan elke laagrand, in het midden hooguit 1 m."""
    dik = SoilProfile(ground_level=0, groundwater_level=0, layers=[Layer(soil=Soil(**KLEI), bottom=-12)])
    h = Model1D(profile=dik).calculate(1).cell_sizes
    assert h[0] == pytest.approx(0.05, rel=0.2) and h[-1] == pytest.approx(h[0]) and 0.7 < h.max() <= 1.0 and h.sum() == pytest.approx(12)


def test_aanpassing():
    """1 - u/Δσ, met Δσ uit de belasting zelf in plaats van uit het resultaat."""
    zonder = MODEL.model_copy(update={"submerging": False}).calculate(300)
    klei = np.array(zonder.cell_layers) == 0
    u, h = zonder._at(zonder.excess_pressure, 100)[klei], zonder.cell_sizes[klei]
    assert zonder.degree_of_consolidation(100, BOVEN, "min") == pytest.approx(100 * (1 - u.max() / 63), abs=1e-6)
    assert zonder.degree_of_consolidation(100, BOVEN) == pytest.approx(100 * (1 - u @ h / h.sum() / 63), abs=1e-6)
    assert R.degree_of_consolidation(100, BOVEN, "min") < R.degree_of_consolidation(100, BOVEN) < R.degree_of_consolidation(270, BOVEN) < 100
    assert R.degree_of_consolidation(100, ONDER) == R.degree_of_consolidation(100, ONDER, "min") == 100  # gedraineerd
    assert R.degree_of_consolidation(300, BOVEN) > 100  # overhoogte weg: de klei zwelt nog
    for fout in (dict(time=0, layer=BOVEN), dict(time=100, layer=0),
                 dict(time=100, layer=Layer(soil=Soil(**KLEI), bottom=-3)), dict(time=100, layer=BOVEN, method="max")):
        with pytest.raises(ValueError):
            R.degree_of_consolidation(**fout)


def test_toestand_net_voor_een_belastingstap():
    """Op dag 270 ligt de overhoogte er nog."""
    i = int(np.flatnonzero(R.times == 270)[0])
    assert R.bottom_load[i] - R.bottom_load[i + 1] == pytest.approx(27, abs=0.1)


@pytest.mark.parametrize("kw, melding", [
    (dict(CR=0.01), "CR must be"), (dict(cv=None), "needs cv"), (dict(POP=5), "not both"), (dict(OCR=None), "needs OCR or POP"),
    (dict(RR=None, Ca=None), "needs RR, Ca"), (dict(name=""), "name"),
    (dict(gamma_sat=-1), "gamma_sat"), (dict(OCR=0.5), "OCR"), (dict(gamma_droog=14), "gamma_droog"), (dict(cv=math.inf), "cv")])
def test_foute_laag(kw, melding):
    with pytest.raises(ValidationError, match=melding):
        Layer(soil=Soil(**(KLEI | kw)), bottom=-4)


def test_fout_profiel_en_model():
    klei, zonder_nat = BOVEN, ONDER
    profiel = lambda *lagen, water=0: SoilProfile(ground_level=1, groundwater_level=water, layers=lagen)
    fouten = [
        (lambda: profiel(klei, klei), "not below its top"),
        (lambda: profiel(), "layers"),
        (lambda: profiel(zonder_nat), "'zand' needs gamma_nat"),
        (lambda: profiel(klei, zonder_nat, water=-5), "'zand' needs gamma_nat"),
        (lambda: Model1D(profile=PROFIEL, drains=Drains(spacing=1, bottom=2)), "drain tip"),
        (lambda: Drains(spacing=1, bottom=-4, pattern="ster"), "pattern"),
        (lambda: Drains(spacing=0.05, bottom=-4), "influence diameter"),
        (lambda: Lift(start=5, end=5, thickness=1, **FILL), "end must be after"),
        (lambda: Lift(start=0, end=5, duration=6, thickness=1, **FILL), "finished before"),
        (lambda: Lift(start=0, thickness=1), "soil"),
        (lambda: Lift(start=0, thickness=1, soil=Soil(name="los", gamma_sat=20)), "'los' needs gamma_nat"),
        (lambda: Model1D(profile=PROFIEL, loads=[Lift(start=0, thickness=1, soil=Soil(name="raar", gamma_nat=5, gamma_sat=20))]), "less than its weight"),
        (lambda: Model2D(profile=PROFIEL, verticals=[]), "verticals"),
        (lambda: MODEL.calculate(0), "end must be"), (lambda: MODEL.calculate(math.inf), "end must be"),
    ]
    for maak, melding in fouten:
        with pytest.raises(ValueError, match=melding):
            maak()
    profiel(klei, zonder_nat, water=-4)  # precies onder water: geen gamma_nat nodig


def test_licht_ophoogmateriaal():
    zand, licht = Lift(start=0, thickness=1, **FILL), Lift(start=10, thickness=2, soil=Soil(name="licht", gamma_nat=4, gamma_sat=11))
    som = lambda loads, zakt: Model1D(profile=PROFIEL, loads=loads, submerging=zakt).calculate(1000).settlement_at(1000)
    assert som([zand, licht], False) == pytest.approx(som([zand, UniformLoad(start=10, q=8)], False))
    assert som([zand, licht], True) < som([zand, licht], False)


def test_zelfde_grondsoort_in_laag_en_ophoging():
    zand = Soil(name="zand", gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True)
    profile = SoilProfile(ground_level=0, groundwater_level=-1, layers=[Layer(soil=zand, bottom=-2), Layer(soil=Soil(**KLEI), bottom=-5)])
    r = Model1D(profile=profile, loads=[Lift(start=0, thickness=1, soil=zand)]).calculate(100)
    assert r.layers == profile.layers and r.degree_of_consolidation(100, profile.layers[0]) == 100


def test_2d_geeft_een_1d_resultaat_per_verticaal():
    fill = FillPolygon(start=0, points=[(-20, 1.2), (-14, 3.2), (14, 3.2), (20, 1.2)], **FILL)
    uit = Model2D(profile=PROFIEL, loads=[fill], verticals=[14, 0, 20]).calculate(1000)
    assert uit.x == (14, 0, 20) and uit.at(x=0) is uit.results[1] and isinstance(uit.at(x=0), Result1D)
    assert uit.at(x=0).settlement_at(1000) > uit.at(x=14).settlement_at(1000) > uit.at(x=20).settlement_at(1000)
    assert 0 < uit.at(x=0).degree_of_consolidation(1000, BOVEN) < 100
    with pytest.raises(ValueError, match="add it to `verticals`"):
        uit.at(x=1)

    tekst = json.loads(uit.model_dump_json())
    assert tekst["x"] == [14, 0, 20] and len(tekst["results"]) == 3
    terug = Result2D.model_validate(tekst)
    assert (terug.at(x=20).strain == uit.at(x=20).strain).all()
    with pytest.raises(ValidationError, match="same length"):
        Result2D(x=[1], results=[])


def test_verloop_van_hoogte_en_belasting():
    """Met de hand nagerekend; op een dag met een sprong geldt de toestand net ervoor."""
    hoogte = lambda dag: R._at(R.fill_height, dag)
    assert [hoogte(d) for d in (0, 0.1, 30, 30.1, 270, 270.1, 10950)] == pytest.approx([0, 2, 2, 3.5, 3.5, 2, 2])
    druk = lambda dag: R._at(R.surface_load, dag)
    assert [druk(d) for d in (0, 0.1, 30, 30.1)] == pytest.approx([0, 36, 36, 63])
    # Maaiveld 0,5 m boven water: daarna verliest de ophoging 18 - (20 - 9,81) kPa per meter
    assert R.settlement_at(10950) > 0.5
    assert druk(10950) == pytest.approx(36 - 7.81 * (R.settlement_at(10950) - 0.5), abs=1e-6)


def test_verloop_bij_geleidelijke_ophoging_en_zonder_ophoging():
    r = Model1D(profile=PROFIEL, loads=[Lift(start=10, duration=20, thickness=2, **FILL), UniformLoad(start=50, q=5)]).calculate(100)
    assert r._at(r.fill_height, 15) == pytest.approx(0.5) and r._at(r.fill_height, 5) == 0
    assert [r._at(r.surface_load, d) for d in (50, 50.1)] == pytest.approx([36, 41])
    r = Model1D(profile=PROFIEL, loads=[UniformLoad(start=5, end=50, q=30)]).calculate(100)
    assert (r.fill_height == 0).all() and [r._at(r.surface_load, d) for d in (5, 5.1, 50, 50.1)] == pytest.approx([0, 30, 30, 0])


def test_zonder_belasting():
    r = Model1D(profile=PROFIEL).calculate(1000)
    assert (r.surface_load == 0).all() and (r.fill_height == 0).all()


def test_verloop_in_2d():
    fill = FillPolygon(start=0, points=[(-20, 1.2), (-14, 3.2), (14, 3.2), (20, 1.2)], **FILL)
    uit = Model2D(profile=PROFIEL, loads=[fill], verticals=[0, 17, 25]).calculate(10)
    for x, hoogte in ((0, 2), (17, 1), (25, 0)):
        r = uit.at(x=x)
        assert r.fill_height[-1] == pytest.approx(hoogte) and r.surface_load[-1] == pytest.approx(18 * hoogte, abs=0.01)


def test_grafieken():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = R.plot_settlement()
    hoogte, zetting, belasting = fig.axes  # de rechteras komt het laatst
    assert zetting.get_xscale() == "log" and zetting.yaxis_inverted() and zetting.get_xlim() == (1, 10950)
    for ax, y in ((hoogte, R.fill_height), (belasting, R.surface_load), (zetting, R.settlement)):
        assert (ax.lines[0].get_ydata() == y).all()
    nul = [ax.transData.transform((1, 0))[1] for ax in (hoogte, belasting)]
    assert nul[0] == pytest.approx(nul[1])  # beide assen beginnen op dezelfde hoogte
    assert zetting.xaxis.get_label_position() == "top" and zetting.get_ylim()[1] == 0 and zetting.get_ylim()[0] > R.settlement.max()
    fig = R.plot_depth([100, 10950])
    u, spanning, rek = fig.axes
    assert (spanning.lines[1].get_xdata() == R._at(R.effective_stress, 100)).all() and (u.lines[1].get_xdata() == R.excess_pressure[-1]).all()
    niveau = rek.lines[0].get_ydata()
    assert (np.diff(niveau) <= 1e-9).all() and niveau[0] == pytest.approx(1.2) and niveau[-1] == pytest.approx(-6)
    assert [ax.get_xlim()[0] for ax in fig.axes] == [0, 0, 0]
    zwel = R.plot_depth(300)  # overhoogte net verwijderd: negatieve wateroverspanning moet zichtbaar blijven
    laagste = R._at(R.excess_pressure, 300).min()
    assert laagste < -0.1 and zwel.axes[0].get_xlim()[0] < laagste
    fig.canvas.draw()
    with pytest.raises(ValueError, match="outside the calculation"):
        R.plot_depth([20000])
    with pytest.raises(ValueError, match="first_day"):
        R.plot_settlement(first_day=0)
    plt.close("all")


def test_alleen_de_api_is_zichtbaar():
    modules = {n for n in dir(asettlement) if not n.startswith("_")}
    assert modules - {"geolib_adapter"} == set(asettlement.__all__)
