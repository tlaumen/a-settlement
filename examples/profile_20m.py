# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""20 m of soil, 4 x 1 m of fill every 14 days, 2 m surcharge until 9 months and drains on day 30."""
from asettlement import Drains, Layer, Lift, Model1D, Soil, SoilProfile

CLAY = Soil(name="clay", RR=0.03, CR=0.20, Ca=0.008, gamma_nat=15.5, gamma_sat=15.5, cv=7e-8, POP=10)
SAND = Soil(name="sand", RR=0.002, CR=0.006, Ca=1e-5, gamma_nat=18, gamma_sat=20, drained=True, OCR=1)
PEAT = Soil(name="peat", RR=0.05, CR=0.40, Ca=0.025, gamma_nat=11, gamma_sat=11, cv=3.5e-8, POP=10)
END = 274.0  # surcharge removed
YEAR = 365.25
TIMES = [14, 28, 42, 56, 90, 180, END, END + YEAR, END + 5 * YEAR, END + 10 * YEAR, END + 30 * YEAR]

model = Model1D(
    profile=SoilProfile(ground_level=0, groundwater_level=-1, layers=[
        Layer(soil=CLAY, bottom=-3), Layer(soil=SAND, bottom=-5), Layer(soil=CLAY, bottom=-14),
        Layer(soil=PEAT, bottom=-15), Layer(soil=SAND, bottom=-20)]),
    loads=[*(Lift(soil=SAND, start=14 * i, thickness=1) for i in range(4)), Lift(soil=SAND, start=56, end=END, thickness=2)],
    drains=Drains(spacing=1.2, bottom=-15, start=30),
)

if __name__ == "__main__":
    r = model.calculate(TIMES[-1])
    for day in TIMES:
        print(f"day {day:7.0f}  settlement {r.settlement_at(day):.3f} m")
    for layer in model.profile.layers[2:4]:
        print(f"consolidation {layer.soil.name} on day {END:.0f}: {r.degree_of_consolidation(END, layer):.0f} %")
    print(f"residual settlement in 30 years: {r.residual_settlement(END, TIMES[-1]):.3f} m")
