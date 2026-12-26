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
R = MODEL.calculate([0, 100, 270, 300, 10950])


def test_json_heen_en_terug():
    tekst = MODEL.model_dump_json()
    assert Model1D.model_validate_json(tekst) == MODEL
    assert json.loads(tekst)["loads"][0]["end"] == "Infinity"
    assert (Model1D.model_validate_json(tekst).calculate(R.times).settlement == R.settlement).all()
    terug = Result1D.model_validate_json(R.model_dump_json())
    assert (terug.strain == R.strain).all() and terug.degree_of_consolidation(270, BOVEN) == R.degree_of_consolidation(270, BOVEN)
    # Weglaten mag ook, en het schema is strikte JSON (nodig voor OpenAPI)
    for model in (Model1D, Model2D, Result1D, Result2D):
        for mode in ("validation", "serialization"):
            json.dumps(model.model_json_schema(mode=mode), allow_nan=False)
    assert Lift.model_validate_json('{"start": 0, "thickness": 1, "soil": {"name": "zand", "gamma_nat": 18, "gamma_sat": 20}}').end == math.inf


def test_zetting_en_restzetting():
    assert R.settlement_at(270) == R.settlement[2]
    assert R.residual_settlement(270, 10950) == R.settlement[4] - R.settlement[2]
    with pytest.raises(ValueError, match="add it to `times`"):
        R.settlement_at(200)
    with pytest.raises(ValueError):
        R.residual_settlement(270, 100)


def test_aanpassing():
    """1 - u/Δσ, met Δσ uit de belasting zelf in plaats van uit het resultaat."""
    zonder = MODEL.model_copy(update={"submerging": False}).calculate([100, 270, 300])
    u = zonder.excess_pressure[0, np.array(zonder.cell_layers) == 0]
    assert zonder.degree_of_consolidation(100, BOVEN, "min") == pytest.approx(100 * (1 - u.max() / 63), abs=1e-6)
    assert zonder.degree_of_consolidation(100, BOVEN) == pytest.approx(100 * (1 - u.mean() / 63), abs=1e-6)
    assert R.degree_of_consolidation(100, BOVEN, "min") < R.degree_of_consolidation(100, BOVEN) < R.degree_of_consolidation(270, BOVEN) < 100
    assert R.degree_of_consolidation(100, ONDER) == R.degree_of_consolidation(100, ONDER, "min") == 100  # gedraineerd
    assert R.degree_of_consolidation(300, BOVEN) > 100  # overhoogte weg: de klei zwelt nog
    for fout in (dict(time=0, layer=BOVEN), dict(time=100, layer=0),
                 dict(time=100, layer=Layer(soil=Soil(**KLEI), bottom=-3)), dict(time=100, layer=BOVEN, method="max")):
        with pytest.raises(ValueError):
            R.degree_of_consolidation(**fout)


def test_toestand_net_voor_een_belastingstap():
    """Op dag 270 ligt de overhoogte er nog."""
    r = MODEL.calculate([270, 270.001])
    assert r.load[0] - r.load[1] == pytest.approx(27, abs=0.1)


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
        (lambda: MODEL.calculate([5, 1]), "ascending"), (lambda: MODEL.calculate([]), "times"),
    ]
    for maak, melding in fouten:
        with pytest.raises(ValueError, match=melding):
            maak()
    profiel(klei, zonder_nat, water=-4)  # precies onder water: geen gamma_nat nodig


def test_licht_ophoogmateriaal():
    zand, licht = Lift(start=0, thickness=1, **FILL), Lift(start=10, thickness=2, soil=Soil(name="licht", gamma_nat=4, gamma_sat=11))
    som = lambda loads, zakt: Model1D(profile=PROFIEL, loads=loads, submerging=zakt).calculate([1000]).settlement
    assert som([zand, licht], False) == pytest.approx(som([zand, UniformLoad(start=10, q=8)], False))
    assert som([zand, licht], True) < som([zand, licht], False)


def test_zelfde_grondsoort_in_laag_en_ophoging():
    zand = Soil(name="zand", gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True)
    profile = SoilProfile(ground_level=0, groundwater_level=-1, layers=[Layer(soil=zand, bottom=-2), Layer(soil=Soil(**KLEI), bottom=-5)])
    r = Model1D(profile=profile, loads=[Lift(start=0, thickness=1, soil=zand)]).calculate([100])
    assert r.layers == profile.layers and r.degree_of_consolidation(100, profile.layers[0]) == 100


def test_2d_geeft_een_1d_resultaat_per_verticaal():
    fill = FillPolygon(start=0, points=[(-20, 1.2), (-14, 3.2), (14, 3.2), (20, 1.2)], **FILL)
    uit = Model2D(profile=PROFIEL, loads=[fill], verticals=[14, 0, 20]).calculate([1000])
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


def test_tijdlijn():
    """Hoogte en belasting op maaiveld met de hand nagerekend; twee punten op een dag met een sprong."""
    h = R.history
    op = lambda dag: h.times == dag
    assert h.fill_height[op(0)].tolist() == [0, 2] and h.fill_height[op(30)].tolist() == [2, 3.5]
    assert h.fill_height[op(270)].tolist() == [3.5, 2] and h.fill_height[-1] == 2
    assert h.surface_load[op(30)] == pytest.approx([36, 63])
    # Maaiveld 0,5 m boven water: daarna verliest de ophoging 18 - (20 - 9,81) kPa per meter
    assert R.settlement_at(10950) > 0.5
    assert h.surface_load[-1] == pytest.approx(36 - 7.81 * (R.settlement_at(10950) - 0.5), abs=1e-6)
    assert h.settlement[-1] == R.settlement_at(10950) and len(h.times) > 80
    # De opgevraagde tijdstippen veranderen niet van betekenis
    assert R.times.tolist() == [0, 100, 270, 300, 10950]


def test_tijdlijn_bij_geleidelijke_ophoging_en_zonder_ophoging():
    langzaam = Model1D(profile=PROFIEL, loads=[Lift(start=10, duration=20, thickness=2, **FILL), UniformLoad(start=50, q=5)])
    h = langzaam.calculate([15, 100]).history
    assert h.fill_height[h.times == 15] == pytest.approx([0.5])
    assert h.surface_load[h.times == 50] == pytest.approx([36, 41])
    druk = Model1D(profile=PROFIEL, loads=[UniformLoad(start=5, end=50, q=30)]).calculate([100]).history
    assert (druk.fill_height == 0).all() and druk.surface_load[druk.times == 50].tolist() == [30, 0]


def test_tijdlijn_in_2d():
    fill = FillPolygon(start=0, points=[(-20, 1.2), (-14, 3.2), (14, 3.2), (20, 1.2)], **FILL)
    uit = Model2D(profile=PROFIEL, loads=[fill], verticals=[0, 17, 25]).calculate([10])
    for x, hoogte in ((0, 2), (17, 1), (25, 0)):
        h = uit.at(x=x).history
        assert h.fill_height[-1] == pytest.approx(hoogte) and h.surface_load[-1] == pytest.approx(18 * hoogte, abs=0.01)


def test_grafieken():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = R.plot_settlement()
    hoogte, zetting, belasting = fig.axes  # de rechteras komt het laatst
    assert zetting.get_xscale() == "log" and zetting.yaxis_inverted() and zetting.get_xlim() == (1, 10950)
    for ax, y in ((hoogte, R.history.fill_height), (belasting, R.history.surface_load), (zetting, R.history.settlement)):
        assert (ax.lines[0].get_ydata() == y).all()
    nul = [ax.transData.transform((1, 0))[1] for ax in (hoogte, belasting)]
    assert nul[0] == pytest.approx(nul[1])  # beide assen beginnen op dezelfde hoogte
    assert zetting.xaxis.get_label_position() == "top" and zetting.get_ylim()[1] == 0 and zetting.get_ylim()[0] > R.history.settlement.max()
    fig = R.plot_depth([100, 10950])
    u, spanning, rek = fig.axes
    assert (spanning.lines[1].get_xdata() == R.effective_stress[1]).all() and (u.lines[1].get_xdata() == R.excess_pressure[4]).all()
    niveau = rek.lines[0].get_ydata()
    assert (np.diff(niveau) <= 1e-9).all() and niveau[0] == pytest.approx(1.2) and niveau[-1] == pytest.approx(-6)
    assert [ax.get_xlim()[0] for ax in fig.axes] == [0, 0, 0]
    zwel = R.plot_depth(300)  # overhoogte net verwijderd: negatieve wateroverspanning moet zichtbaar blijven
    assert R.excess_pressure[3].min() < -0.1 and zwel.axes[0].get_xlim()[0] < R.excess_pressure[3].min()
    fig.canvas.draw()
    with pytest.raises(ValueError, match="add it to `times`"):
        R.plot_depth([200])
    with pytest.raises(ValueError, match="first_day"):
        R.plot_settlement(first_day=0)
    plt.close("all")


def test_alleen_de_api_is_zichtbaar():
    modules = {n for n in dir(asettlement) if not n.startswith("_")}
    assert modules - {"geolib_adapter"} == set(asettlement.__all__)
