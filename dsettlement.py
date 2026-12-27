# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Compares our solver with results from D-Settlement (.sli input and .sld output).

    git clone https://github.com/Deltares/GEOLib
    python dsettlement.py GEOLib/tests/test_data/dsettlement
"""
import re
import sys
import time
from pathlib import Path

import numpy as np

from asettlement._sli import NotSupported, calculate, numbers, read_input


def read_results(path):
    """Per vertical: x, levels, times and [time, level, column] with settlement, σ', head."""
    s = Path(path).read_text(encoding="latin1")
    s = s[s.index("[Results]"):]
    out = []
    for v in re.findall(r"^\[Vertical\]\s*\n(.*?)^\[End of Vertical\]", s, re.S | re.M):
        y = np.array(numbers(re.search(r"\[Depths\](.*?)\[End of Depths\]", v, re.S).group(1))[1:])
        blocks = re.findall(r"^\[Vertical Data at Time\]\s*\n(.*?)^\[End of Vertical Data at Time\]", v, re.S | re.M)
        t = np.array([float(b.split("=")[0]) for b in blocks])
        d = np.array([[[float(x) for x in r.split()[:5]] for r in b.splitlines()[1:]] for b in blocks])
        out.append((numbers(v.splitlines()[1])[0], y, t, d))
    return out


def compare(sli, settings=None):
    s, m, opt = read_input(Path(sli).read_text(encoding="latin1"))
    results = read_results(Path(sli).with_suffix(".sld"))
    start = time.perf_counter()
    ours = calculate(s, m, opt, results[0][2][-1], settings, times=results[0][2])
    ms = 1e3 * (time.perf_counter() - start) / len(ours)
    out = []
    for x, y, t, d in results:
        model, r = ours[x]
        if model.loads:
            out.append(dict(x=x, t=t, ds=d[:, 0, 0], ours=np.interp(t, r.times, r.settlement), r=r, d=d, y=y, ms=ms, model=model))
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "GEOLib/tests/test_data/dsettlement")
    order = lambda p: [int(q) if q.isdigit() else q for q in re.split(r"(\d+)", p.stem)]
    reasons = {}
    print(f"{'file':14s}{'x':>7s}{'D-Settl. end':>15s}{'our end':>10s}{'max |Δ|':>10s}{'rel.':>7s}{'ms':>7s}")
    for p in sorted(folder.glob("*/*.sli"), key=order):
        try:
            for c in compare(p):
                ds, ours = c["ds"], c["ours"]
                largest = np.abs(ours - ds).max()
                print(f"{p.stem:14s}{c['x']:7.1f}{ds[-1]:15.4f}{ours[-1]:10.4f}{largest:10.4f}"
                      f"{largest / np.abs(ds).max():7.1%}{c['ms']:7.1f}")
        except NotSupported as e:
            reasons.setdefault(str(e), []).append(p.stem)
    print("\nNot compared:")
    for reason, names in sorted(reasons.items(), key=lambda r: -len(r[1])):
        print(f"  {len(names):3d}  {reason}" + (f": {', '.join(names)}" if len(names) < 13 else ""))
