# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Fill on soft clay with drains and a temporary surcharge."""
from asettlement import Drains, Layer, Lift, Model1D, Soil, SoilProfile

sand = Soil(name="sand", gamma_nat=18, gamma_sat=20)
soft_clay = Soil(name="soft clay", gamma_nat=14.5, gamma_sat=14.5, RR=0.03, CR=0.23, Ca=0.012, cv=7e-8, ch=1.4e-7, POP=10)
clay = Soil(name="clay", gamma_nat=16.0, gamma_sat=16.0, RR=0.02, CR=0.16, Ca=0.006, cv=1.7e-7, ch=3.4e-7, OCR=1.3)

top_layer = Layer(soil=soft_clay, bottom=-5.0)  # m NAP
deep_layer = Layer(soil=clay, bottom=-9.0)

model = Model1D(
    profile=SoilProfile(ground_level=0.0, groundwater_level=-0.5, layers=[top_layer, deep_layer]),
    loads=[
        Lift(soil=sand, start=0, thickness=1.5),
        Lift(soil=sand, start=60, thickness=1.5),
        Lift(soil=sand, start=90, end=270, thickness=1.0),  # temporary surcharge
    ],
    drains=Drains(spacing=1.2, bottom=-8.0, start=14),
)
result = model.calculate(times=[60, 90, 270, 3650, 10950])

print(f"settlement on day 270     {result.settlement_at(270):.2f} m")
print(f"residual up to 30 years   {result.residual_settlement(270, 10950):.2f} m")
for layer in model.profile.layers:
    print(f"consolidation {layer.soil.name:12s}{result.degree_of_consolidation(270, layer):.0f} % mean, "
          f"{result.degree_of_consolidation(270, layer, method='min'):.0f} % minimum")
