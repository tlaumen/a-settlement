# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Validatie tegen analytische oplossingen en een onafhankelijke integrator."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from exact import calculate
from asettlement import Drains, Layer, Lift, Model1D, Settings, Soil, SoilProfile, UniformLoad

GW, DAG, LN10 = 9.81, 86400, math.log(10)
CV, CH = 0.1, 0.05  # m²/dag


def profiel(*lagen, water=0.0, **kw):
    """Lagen als (dikte, parameters), met maaiveld op 0."""
    onder, uit = 0.0, []
    for dikte, p in lagen:
        onder -= dikte
        uit.append(Layer(bottom=onder, soil=Soil(name="grond", **p)))
    return SoilProfile(ground_level=0, groundwater_level=-water, layers=uit, **kw)


def bereken(profile, t, loads, tol=1e-2, dz=0.1, **kw):
    settings = Settings(tolerance=tol, cell_size=dz, max_cell_size=None)
    return calculate(Model1D(profile=profile, loads=loads, settings=settings, **kw), t)


def lineair(dikte=4, **kw):
    """Vrijwel lineair-elastisch: RR = CR, Cα → 0, en σ' ≈ 1e5 kPa dus constante mv."""
    return dikte, dict(gamma_sat=GW + 1e-6, RR=0.2, CR=0.2, Ca=1e-10, cv=CV / DAG, OCR=1) | kw


DRUK = [UniformLoad(start=0, q=10)]
FILL = dict(soil=Soil(name="zand", gamma_nat=18, gamma_sat=20))


def u_terzaghi(Tv, m=np.arange(2000)):
    M = np.pi * (2 * m + 1) / 2
    return 1 - np.sum(2 / M**2 * np.exp(-M**2 * Tv))


def consolidatiegraad(r):
    return 1 - r.excess_pressure.mean(axis=1) / 10


def test_terzaghi():
    Tv = np.array([0.02, 0.05, 0.2, 0.5, 1.0])
    r = bereken(profiel(lineair()), Tv * 2**2 / CV, DRUK, dz=0.04, tol=2e-4, initial_load=1e5)
    assert consolidatiegraad(r) == pytest.approx([u_terzaghi(x) for x in Tv], abs=3e-3)


def test_gedraineerde_tussenlaag():
    """Klei-zand-klei, onderkant dicht: de bovenste klei draineert tweezijdig
    (H = 2 m), de onderste alleen omhoog naar het zand (H = 4 m)."""
    zand = lineair(1, cv=None, drained=True)
    t = np.array([0.2, 0.5, 1.0]) * 4**2 / CV
    r = bereken(profiel(lineair(), zand, lineair(), bottom_drained=False), t, DRUK, dz=0.04, tol=2e-4, initial_load=1e5)
    laag = np.array(r.cell_layers)
    U = lambda i: 1 - r.excess_pressure[:, laag == i].mean(axis=1) / 10
    assert U(0) == pytest.approx([u_terzaghi(CV * x / 2**2) for x in t], abs=3e-3)
    assert U(2) == pytest.approx([u_terzaghi(CV * x / 4**2) for x in t], abs=3e-3)
    assert (r.excess_pressure[:, laag == 1] == 0).all()


@pytest.mark.parametrize("verticaal", [False, True])
def test_hansbo_en_carrillo(verticaal):
    d = Drains(spacing=1.0, bottom=-4, smear_diameter=0.15, smear_ratio=3)
    n, s = 1.05 / 0.066, 0.15 / 0.066
    mu = math.log(n / s) + 3 * math.log(s) - 0.75
    t = np.array([0.1, 0.3, 1, 2]) * 1.05**2 * mu / (8 * CH)
    r = bereken(profiel(lineair(ch=CH / DAG), top_drained=verticaal, bottom_drained=verticaal), t, DRUK, drains=d,
                dz=0.04, tol=2e-4, initial_load=1e5)
    Uh = 1 - np.exp(-8 * CH * t / (1.05**2 * mu))
    Uv = np.array([u_terzaghi(CV * x / 4) for x in t]) if verticaal else 0
    assert consolidatiegraad(r) == pytest.approx(1 - (1 - Uh) * (1 - Uv), abs=3e-3)


@pytest.mark.parametrize("ratio", [2, 10])
def test_davis_raymond(ratio):
    """Constante cv met niet-lineaire samendrukking (Davis & Raymond, 1965): de
    zetting volgt de lineaire Terzaghi-reeks, hoe groot de belasting ook is."""
    laag = lineair(CR=0.2, RR=0.05)
    Tv = np.array([0.05, 0.2, 0.5, 1.0])
    r = bereken(profiel(laag), Tv * 2**2 / CV, [UniformLoad(start=0, q=100 * (ratio - 1))], dz=0.04, tol=5e-4,
                initial_load=100)
    U = r.settlement / (4 * 0.2 * math.log10(ratio))
    print("\nU", U, [u_terzaghi(x) for x in Tv])
    assert U == pytest.approx([u_terzaghi(x) for x in Tv], abs=5e-3)


def test_kruip_nen_bjerrum():
    """Zonder wateroverspanning: ε = elastisch + Cα·log(1 + t/t0·10^(...))."""
    RR, CR, Ca, s0, ocr, dq = 0.05, 0.28, 0.014, 50.0, 1.4, 40.0
    laag = 0.02, dict(gamma_sat=GW + 1e-9, RR=RR, CR=CR, Ca=Ca, cv=0.1, OCR=ocr)
    t = np.array([1e-2, 1, 100, 1e4])
    r = bereken(profiel(laag), t, [UniformLoad(start=0, q=dq)], dz=0.01, tol=2e-4, initial_load=s0)
    el = RR * math.log10((s0 + dq) / s0)
    ref = RR * math.log10(ocr) + CR * math.log10((s0 + dq) / (s0 * ocr))
    assert r.settlement / 0.02 == pytest.approx(el + Ca * np.log10(1 + t * 10 ** ((ref - el) / Ca)), rel=2e-3)


PROFIEL = profiel(
    (2, dict(gamma_nat=11, gamma_sat=11, RR=0.07, CR=0.41, Ca=0.023, cv=1e-7, ch=2e-7, POP=8)),
    (4, dict(gamma_sat=14.5, RR=0.046, CR=0.23, Ca=0.0115, cv=3.5e-8, ch=7e-8, OCR=1.3)), water=0.3)
OPHOGING = [Lift(start=0, duration=30, thickness=2, **FILL), Lift(start=60, duration=30, thickness=1.5, **FILL)]
KLEI = dict(loads=OPHOGING, drains=Drains(spacing=1.2, bottom=-5), initial_load=5)


def referentie(t, r, zak):
    """Zelfde ruimtelijke discretisatie, maar de originele snelheidsvorm van
    NEN-Bjerrum als expliciet ODE-stelsel in (ε, ln σ'), opgelost met Radau."""
    h, n = 0.2, 30
    z = -r.levels
    per = lambda f: np.repeat([f(l.soil) for l in PROFIEL.layers], [10, 20])
    rr, cr, ca = (per(f) / LN10 for f in (lambda l: l.RR, lambda l: l.CR, lambda l: l.Ca))  # per ln
    s0 = 5 + np.where(z < 0.3, 11 * z, 0.3 * 11 + (11 - GW) * (z - 0.3))
    s0 = np.where(z > 2, 5 + 3.3 + 1.7 * (11 - GW) + (14.5 - GW) * (z - 2), s0)
    sp = np.where(z < 2, s0 + 8, 1.3 * s0)
    kv = per(lambda l: l.cv) * DAG * GW * cr / sp * (sp / s0) ** (rr / cr)
    kh = 2 * kv
    De, mu = 1.26, math.log(1.26 / 0.066) - 0.75
    D = np.where(z < 5, 8 * kh / (GW * De**2 * mu), 0)

    def q(t, e):
        H = np.interp(t, [0, 30, 60, 90], [0, 2, 2, 3.5])
        s = h * e.sum()
        # Bovenste 0,3 m ligt droog: γ = 11 wordt 11 - γw, dus γw verlies per meter
        c = np.clip(s - 0.2 * e[0] - 0.1 * e[1], 0, 0.3)
        korst = GW * np.clip(np.minimum(z, 0.3) - (0.3 - c), 0, None)
        return 18 * H - zak * ((18 - 20 + GW) * np.clip(s - 0.3, 0, H) + korst)

    def f(t, y):
        e, sig = y[:n], np.exp(y[n:])
        u = np.r_[0, s0 + q(t, e) - sig, 0]
        kf = np.exp(-e / cr)
        k = kv * kf
        g = np.r_[2 * k[0] / h, 2 / (h / k[:-1] + h / k[1:]), 2 * k[-1] / h] / GW
        flux = g * (u[:-1] - u[1:])
        de = (flux[1:] - flux[:-1]) / h + D * kf * u[1:-1]
        ref = rr * np.log(sp / s0) + cr * np.log(sig / sp)
        return np.r_[de, (de - ca * np.exp((ref - e) / ca)) / rr]

    y, uit = np.r_[np.zeros(n), np.log(s0)], []
    for a, b in zip([0, 30, 60, 90], [30, 60, 90, t[-1]]):
        te = t[(t > a) & (t <= b)]
        o = solve_ivp(f, (a, b), y, method="Radau", t_eval=np.union1d(te, [b]), rtol=1e-6, atol=1e-8)
        assert o.success
        y = o.y[:, -1]
        uit += [h * o.y[:n, i].sum() for i, x in enumerate(o.t) if x in te]
    return np.array(uit)


@pytest.mark.parametrize("zak", [False, True])
def test_volledig_gekoppeld_tegen_radau(zak):
    t = np.array([10, 30, 90, 200, 1000, 10000.0])
    r = bereken(PROFIEL, t, dz=0.2, submerging=zak, **KLEI)
    ref = referentie(t, r, zak)
    print("\nZig  ", r.settlement, "\nRadau", ref)
    assert r.settlement == pytest.approx(ref, rel=5e-3)


def test_onderwaterzakken_balans():
    t = np.array([100, 1000, 10000.0])
    r = bereken(PROFIEL, t, **KLEI)
    zonder = bereken(PROFIEL, t, submerging=False, **KLEI)
    assert (r.settlement > 0.3).all() and (r.settlement < zonder.settlement).all()
    assert r.bottom_load == pytest.approx(18 * 3.5 - (18 - 20 + GW) * (r.settlement - 0.3) - GW * 0.3, abs=1e-6)
    # σ' + u = σ'0 + q in elke cel
    s0 = r.effective_stress[0] + r.excess_pressure[0] - r.bottom_load[0]
    assert r.effective_stress + r.excess_pressure == pytest.approx(s0 + r.bottom_load[:, None], abs=1e-6)
    nat = r.levels < -0.3  # daarboven verliest de grond zelf ook gewicht
    assert s0[nat] == pytest.approx(r.initial_stress[nat], abs=1e-6)


def test_droge_toplaag_zakt_onder_water():
    """Alles gedraineerd en zonder kruip: 2 m droog op 4 m nat. Het gewichtsverlies
    onder water is dan (γ droog - γ nat + γw) maal de zetting op grondwaterniveau."""
    droog = 2, dict(gamma_sat=16, gamma_nat=14, RR=1e-6, CR=1e-6, Ca=1e-9, OCR=1, drained=True)
    nat = 4, dict(gamma_sat=GW + 1e-6, RR=0.05, CR=0.23, Ca=1e-9, OCR=1, drained=True)
    r = bereken(profiel(droog, nat, water=2), [1], [UniformLoad(start=0, q=40)])
    f = lambda s: s - 4 * 0.23 * math.log10((28 + 40 - (14 - 16 + GW) * s) / 28)
    s, z = brentq(f, 0, 2), -r.levels
    assert r.settlement[0] == pytest.approx(s, abs=2e-5)
    assert r.effective_stress[0, z < 2 - s] == pytest.approx(14 * z[z < 2 - s] + 40, abs=1e-3)  # nog droog


def test_slappe_gedraineerde_laag_met_onderwaterzakken():
    """De laag reageert direct, dus s volgt uit één vergelijking: s = h·ε(q(s))."""
    laag = 4, dict(gamma_sat=GW + 1e-6, RR=0.05, CR=0.46, Ca=1e-9, drained=True, POP=20)
    r = bereken(profiel(laag), [1], [Lift(start=0, thickness=4, **FILL)], initial_load=20)
    f = lambda s: s - 4 * (0.05 * math.log10(2) + 0.46 * math.log10((20 + 72 - (18 - 20 + GW) * s) / 40))
    assert r.settlement[0] == pytest.approx(brentq(f, 0, 4), abs=1e-6)


def test_ophoging_raakt_water_boven_slappe_gedraineerde_laag():
    """Liep eerder vast: de belasting daalde sneller dan u in de klei volgde."""
    lagen = profiel((1, dict(gamma_nat=15, gamma_sat=15, RR=0.09, CR=0.41, Ca=0.0115, cv=1e-8, OCR=1.5)),
                    (4, dict(gamma_sat=12, RR=0.07, CR=0.39, Ca=0.0115, drained=True, OCR=1.2)), water=0.17)
    r = bereken(lagen, [1, 1000], [Lift(start=0, thickness=4, **FILL)])
    assert (r.effective_stress > 0).all() and r.settlement[0] > 0.17


def test_tijdstap_en_grid_convergeren():
    t = np.array([50, 500, 10000.0])
    a = bereken(PROFIEL, t, **KLEI).settlement
    b = bereken(PROFIEL, t, tol=5e-5, dz=0.025, **KLEI).settlement
    print("\nstandaard", a, "\nfijn", b)
    assert a == pytest.approx(b, rel=1e-2)


def test_ontlasten():
    v = [Lift(start=0, thickness=2.5, **FILL), Lift(start=0, end=200, thickness=1.5, **FILL)]
    r = bereken(PROFIEL, [200, 230, 2000], v, drains=KLEI["drains"], initial_load=5)
    assert r.settlement[1] < r.settlement[0]  # zwel na verwijderen overhoogte


def test_ophoging_van_verschillend_gewicht():
    """Gedraineerd en zonder kruip, met 1 m zand onder en 3 m licht materiaal erboven. Eerst verliest het zand gewicht
    onder water, daarna het lichte materiaal; de zetting volgt weer uit één vergelijking."""
    laag = 12, dict(gamma_sat=GW + 1e-6, RR=0.05, CR=0.46, Ca=1e-9, drained=True, POP=20)
    licht = Soil(name="licht", gamma_nat=9, gamma_sat=13)
    zand_verlies, licht_verlies = 18 - (20 - GW), 9 - (13 - GW)

    def verlies(s):
        return zand_verlies * min(s, 1) + licht_verlies * max(s - 1, 0)

    zetting = lambda s, q: 12 * (0.05 * math.log10(2) + 0.46 * math.log10((20 + q - verlies(s)) / 40))
    for dikte, boven_zand in ((0.5, False), (4, True)):  # waterlijn in het zand, en in het lichte materiaal
        loads = [Lift(start=5, thickness=dikte, soil=licht), Lift(start=0, thickness=1, **FILL)]  # volgorde volgt uit start
        r = bereken(profiel(laag), [10], loads, initial_load=20)
        s = brentq(lambda s: s - zetting(s, 18 + 9 * dikte), 0, 5)
        assert (s > 1) == boven_zand
        assert r.settlement[0] == pytest.approx(s, abs=1e-6)
        assert r.bottom_load[0] == pytest.approx(18 + 9 * dikte - verlies(s), abs=1e-5)


def test_opgesplitste_slag_geeft_hetzelfde():
    """Eén slag van 3 m, of drie van 1 m met elk een eigen grondsoort van hetzelfde gewicht."""
    t = [10, 300, 10000]
    drie = [Lift(start=0, thickness=1, soil=Soil(name=f"zand {i}", gamma_nat=18, gamma_sat=20)) for i in range(3)]
    kw = dict(drains=KLEI["drains"], initial_load=5)
    assert bereken(PROFIEL, t, drie, **kw).settlement == pytest.approx(
        bereken(PROFIEL, t, [Lift(start=0, thickness=3, **FILL)], **kw).settlement, rel=1e-9)
