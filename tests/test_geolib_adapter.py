# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""GEOLib-adapter: ingelezen modellen, zelf opgebouwde modellen, en nette weigeringen."""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("geolib")

from geolib.geometry import Point
from geolib.models import DSettlementModel
from geolib.models.dsettlement.drains import DrainGridType, DrainType, ScheduleValuesOff, VerticalDrain
from geolib.models.dsettlement.internal import (ConsolidationModel, SoilModel, StrainType, StressDistributionLoads,
                                                StressDistributionSoil)
from geolib.models.dsettlement.loads import CircularLoad, TrapeziformLoad, UniformLoad
from geolib.soils import Soil, StateType, StorageTypes

from asettlement import Drains, FillPolygon, Layer, Model2D, Settings, SoilProfile
from asettlement import Soil as Grond
from asettlement import UniformLoad as OnzeUniformLoad
from asettlement.geolib_adapter import NotSupported, calculate_dsettlement, convert_dsettlement
from dsettlement import compare
from test_dsettlement import SOMMEN

DATA = Path(__file__).with_name("dsettlement_data")
GRID = Settings(cell_size=0.1, max_cell_size=0.5)
END = 3000


def grond(naam, RR, CR, Ca, droog, nat, cv=None, **toestand):
    s = Soil(name=naam)
    s.soil_weight_parameters.unsaturated_weight.mean = droog
    s.soil_weight_parameters.saturated_weight.mean = nat
    s.bjerrum_parameters.input_type_is_comp_ratio = True
    s.bjerrum_parameters.reloading_swelling_RR.mean = RR
    s.bjerrum_parameters.compression_ratio_CR.mean = CR
    s.bjerrum_parameters.coef_secondary_compression_Ca.mean = Ca
    s.is_drained = cv is None
    s.storage_parameters.storage_type = StorageTypes.vertical_consolidation_coefficient
    s.storage_parameters.vertical_consolidation_coefficient.mean = cv or 1.0
    s.storage_parameters.permeability_horizontal_factor.mean = 2.0
    s.soil_state.use_equivalent_age = False
    s.isotache_parameters.precon_isotache_type = StateType.POP if "pop" in toestand else StateType.OCR
    s.soil_state.ocr_layer.mean = toestand.get("ocr", 1.0)
    s.soil_state.pop_layer.mean = toestand.get("pop", 0.0)
    return s


def model(consolidatie=ConsolidationModel.DARCY, soort=SoilModel.NEN_BJERRUM, rek=StrainType.LINEAR, drains=False,
          zakken=True, **opties):
    """8 m klei op zand; maaiveld op +1, water op 0."""
    dm = DSettlementModel()
    dm.set_model(soort, consolidatie, True, rek, drains, False, False, False, False)
    # GEOLib zet stress_distribution_loads standaard op SIMULATE; dat kunnen we niet
    opties = dict(is_submerging=zakken, end_of_consolidation=10000,
                  stress_distribution_loads=StressDistributionLoads.NONE) | opties
    dm.set_any_calculation_options(**opties)
    dm.add_soil(grond("Klei", 0.03, 0.2, 0.008, 15, 15.5, cv=7e-8, pop=10))
    dm.add_soil(grond("Zand", 0.002, 0.006, 1e-5, 18, 20, ocr=1.0))
    lijn = lambda z: [Point(x=-60, z=z), Point(x=60, z=z)]
    pl = dm.add_head_line(lijn(0), is_phreatic=True)
    b0, b1, b2 = (dm.add_boundary(lijn(z)) for z in (-12, -7, 1))
    for naam, boven, onder in (("Zand", b1, b0), ("Klei", b2, b1)):
        dm.add_layer(material_name=naam, head_line_top=pl, head_line_bottom=pl, boundary_top=boven, boundary_bottom=onder)
    dm.set_verticals([Point(x=0, z=0), Point(x=12, z=0)])
    return dm


def ophogen(dm):
    # Bewust in omgekeerde volgorde: de tijd bepaalt welke slag onderop ligt
    dm.add_non_uniform_load("Tijdelijk", [Point(x=-8, z=3), Point(x=-5, z=4), Point(x=5, z=4), Point(x=8, z=3)],
                            timedelta(days=30), 18, 20, timedelta(days=200))
    dm.add_non_uniform_load("Slag 1", [Point(x=-14, z=1), Point(x=-8, z=3), Point(x=8, z=3), Point(x=14, z=1)],
                            timedelta(days=0), 18, 20)


PROFIEL = SoilProfile(ground_level=1, groundwater_level=0, layers=[
    Layer(bottom=-7, soil=Grond(name="Klei", RR=0.03, CR=0.2, Ca=0.008, gamma_nat=15, gamma_sat=15.5, cv=7e-8, ch=1.4e-7, POP=10)),
    Layer(bottom=-12, soil=Grond(name="Zand", RR=0.002, CR=0.006, Ca=1e-5, gamma_nat=18, gamma_sat=20, OCR=1, drained=True))])
OPHOOGZAND = Grond(name="fill 18/20", gamma_nat=18, gamma_sat=20)
SLAG = dict(points=[(-14, 1), (-8, 3), (8, 3), (14, 1)], soil=OPHOOGZAND)
GROND = [FillPolygon(start=0, **SLAG),
         FillPolygon(start=30, end=200, points=[(-8, 3), (-5, 4), (5, 4), (8, 3)], soil=OPHOOGZAND)]


def zelf_rekenen(x=0, loads=GROND, **kw):
    return Model2D(profile=PROFIEL, loads=loads, verticals=[x], settings=GRID, **kw).calculate(END).at(x=x)


def test_zelf_opgebouwd_model_is_gelijk_aan_eigen_api():
    dm = model()
    ophogen(dm)
    voor = dm.model_dump_json()
    uit = calculate_dsettlement(dm, END, GRID)
    assert dm.model_dump_json() == voor  # het model van de gebruiker verandert niet
    assert uit.x == (0, 12)
    for x, r in zip(uit.x, uit.results):
        zelf = zelf_rekenen(x)
        assert r.settlement == pytest.approx(zelf.settlement, rel=1e-5)
        assert r.excess_pressure == pytest.approx(zelf.excess_pressure, abs=1e-3)


@pytest.mark.parametrize("soort, dw", [(DrainType.STRIP, 2 * (0.1 + 0.004) / np.pi), (DrainType.COLUMN, 0.3)])
def test_drains(soort, dw):
    dm = model(drains=True)
    ophogen(dm)
    dm.set_vertical_drain(VerticalDrain(
        drain_type=soort, range_from=-10, range_to=10, bottom_position=-7, center_to_center=1.2, width=0.1,
        thickness=0.004, diameter=0.3, grid=DrainGridType.TRIANGULAR,
        schedule=ScheduleValuesOff(start_of_drainage=timedelta(days=14), phreatic_level_in_drain=0)))
    uit = calculate_dsettlement(dm, END, GRID)
    d = Drains(spacing=1.2, bottom=-7, diameter=dw, start=14)
    for x, drains in ((0, d), (12, None)):  # x = 12 ligt buiten het drainveld
        zelf = zelf_rekenen(x, drains=drains)
        for dag in (1, 30, 200, END):  # zonder drains is hun startdag geen opgeslagen dag
            assert uit.at(x=x).settlement_at(dag) == pytest.approx(zelf.settlement_at(dag), abs=1e-3)
        assert uit.at(x=x).settlement[-1] == pytest.approx(zelf.settlement[-1], rel=1e-4)


def test_trapezium_en_uniforme_belasting():
    dm = model(zakken=False)
    dm.add_other_load("Trapezium", timedelta(days=5), Point(x=-14, z=1), TrapeziformLoad(gamma=18, height=2, xl=6, xm=16, xr=6))
    dm.add_other_load("Uniform", timedelta(days=40), Point(x=0, z=1), UniformLoad(gamma=10, height=1, y_application=1))
    zelf = zelf_rekenen(loads=[FillPolygon(start=5, **SLAG), OnzeUniformLoad(start=40, q=10)], submerging=False)
    assert calculate_dsettlement(dm, END, GRID).at(x=0).settlement == pytest.approx(zelf.settlement, rel=1e-5)


def ds_resultaat(dm):
    """Tijden en zetting van het maaiveld volgens D-Settlement, zoals GEOLib ze inleest."""
    (verticaal,) = dm.output.vertical
    per_tijd = verticaal.time__dependent_data[0].timedependentdata
    return np.array(list(per_tijd)), np.array([rijen[0]["settlement"] for rijen in per_tijd.values()])


@pytest.mark.parametrize("som, eind, verloop", SOMMEN)
def test_benchmark_via_geolib(som, eind, verloop):
    """De regressiesommen, maar nu volledig via GEOLib: invoer én D-Settlement-resultaten."""
    invoer, uitvoer = DSettlementModel(), DSettlementModel()
    invoer.parse(DATA / f"{som}.sli")
    uitvoer.parse(DATA / f"{som}.sld")
    t, ds = ds_resultaat(uitvoer)
    (r,), (r_sld,) = (calculate_dsettlement(m, t[-1]).results for m in (invoer, uitvoer))

    # Zelfde eisen als test_dsettlement.py ...
    verschil = 100 * np.abs([r.settlement_at(d) for d in t] - ds) / ds[-1]
    assert verschil[-1] < eind and verschil.max() < verloop
    # ... en dezelfde uitkomst als zonder GEOLib, op de interpolatie na
    (u,) = compare(DATA / f"{som}.sli")
    assert ds == pytest.approx(u["ds"], abs=1e-9)
    for q in (r, r_sld):
        assert q.settlement[-1] == pytest.approx(u["ours"][-1], rel=1e-3)
        assert [q.settlement_at(d) for d in t] == pytest.approx(u["ours"], abs=0.01 * ds[-1])


def test_waarschuwt_bij_constante_grensspanning():
    with pytest.warns(UserWarning, match="constant within a layer"):
        calculate_dsettlement(model(), END)


def test_standaard_einddatum():
    dm = model()
    ophogen(dm)
    t = calculate_dsettlement(dm).at(x=0).times
    assert {0, 30, 200} <= set(t) and t[-1] == 10000


@pytest.mark.parametrize("keuze, tekst", [
    (dict(consolidatie=ConsolidationModel.TERZAGHI), "Terzaghi"),
    (dict(soort=SoilModel.NEN_KOPPEJAN), "Koppejan"),
    (dict(soort=SoilModel.ISOTACHE, rek=StrainType.NATURAL), "isotachs"),
    (dict(rek=StrainType.NATURAL), "natural strain"),
    (dict(is_maintain_profile=True), "maintain profile"),
    (dict(stress_distribution_loads=StressDistributionLoads.SIMULATE), "stress_distribution_loads to NONE"),
    (dict(stress_distribution_soil=StressDistributionSoil.BOUSSINESQ), "Boussinesq"),
])
def test_weigert_wat_we_niet_kunnen(keuze, tekst):
    dm = model(**keuze)
    ophogen(dm)
    with pytest.raises(NotSupported, match=tekst):
        calculate_dsettlement(dm, END)


def test_weigert_cirkellast_en_ontbrekende_verticalen():
    dm = model()
    dm.add_other_load("Cirkel", timedelta(days=0), Point(x=0, z=1), CircularLoad(weight=25, alpha=1, R=2))
    with pytest.raises(NotSupported, match="circular"):
        calculate_dsettlement(dm, END)
    dm = model()
    dm.set_verticals([])
    with pytest.raises(NotSupported, match="verticals"):
        calculate_dsettlement(dm, END)


def test_omgezet_model_is_gewone_invoer():
    dm = model()
    ophogen(dm)
    m = convert_dsettlement(dm)[12]
    assert m.profile == PROFIEL and m.verticals == (12,)
    assert Model2D.model_validate_json(m.model_dump_json()) == m


def test_ophogingen_van_verschillend_gewicht():
    dm = model()
    top = [Point(x=-8, z=3), Point(x=-5, z=4), Point(x=5, z=4), Point(x=8, z=3)]
    dm.add_non_uniform_load("Zand", [Point(x=-14, z=1), Point(x=-8, z=3), Point(x=8, z=3), Point(x=14, z=1)], timedelta(days=0), 18, 20)
    dm.add_non_uniform_load("Licht", top, timedelta(days=30), 9, 13)
    licht = FillPolygon(start=30, points=[(p.x, p.z) for p in top], soil=Grond(name="licht", gamma_nat=9, gamma_sat=13))
    assert calculate_dsettlement(dm, END, GRID).at(x=0).settlement == pytest.approx(zelf_rekenen(loads=[GROND[0], licht]).settlement, rel=1e-5)
