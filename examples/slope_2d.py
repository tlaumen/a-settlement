# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""The calculation of profile_20m.py, but with a 20 m wide embankment with 1:3 slopes and load spreading."""
from asettlement import FillPolygon, Model2D
from profile_20m import END, SAND, TIMES, model

CREST, SLOPE = 20.0, 3.0  # width at 4 m height, and 1:SLOPE


def lift(start, low, high, **end):
    half = lambda y: CREST / 2 + SLOPE * (4 - y)
    points = [(-half(low), low), (-half(high), high), (half(high), high), (half(low), low)]
    return FillPolygon(soil=SAND, start=start, points=points, **end)


places = {"centre": 0, "crest": CREST / 2, "halfway the slope": CREST / 2 + 6, "toe": CREST / 2 + 12}
wide = model.calculate(TIMES)
result = Model2D(
    profile=model.profile, drains=model.drains, settings=model.settings, verticals=places.values(),
    loads=[*(lift(14 * i, i, i + 1) for i in range(4)), lift(56, 4, 6, end=END)],
).calculate(TIMES)

print(f"{'':20s}  9 months   30 years   residual [m]")
for name, r in {"infinitely wide": wide, **{name: result.at(x=x) for name, x in places.items()}}.items():
    print(f"{name:20s}{r.settlement_at(END):10.3f}{r.settlement_at(TIMES[-1]):11.3f}{r.residual_settlement(END, TIMES[-1]):15.3f}")
