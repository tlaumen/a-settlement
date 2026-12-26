# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Het conceptmodel: invoer verzamelen, controleren en doorrekenen. Geen AI, geen netwerk.

Niveaus zijn in m NAP, tijden in dagen vanaf de start. `data` is gewone JSON.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np

from asettlement import Drains, Layer, Lift, Model1D, Settings, Soil, SoilProfile

YEAR = 365.25
UNITS = {"dag": 1, "week": 7, "weken": 7, "maand": YEAR / 12, "jaar": YEAR, "jaren": YEAR}
LABELS = {"gamma_nat": "gamma nat", "gamma_sat": "gamma sat", "Ca": "C-alfa"}
# Buiten dit bereik vraagt het scherm om bevestiging. Alleen om verspreken te vangen, geen norm.
PLAUSIBLE = {"gamma_nat": (5, 22), "gamma_sat": (9, 23), "RR": (0.0005, 0.12), "CR": (0.002, 0.6),
             "Ca": (0.000005, 0.06), "cv": (1e-9, 1e-5), "ch": (1e-9, 1e-5), "OCR": (1, 6), "POP": (0, 100)}

EMPTY = {
    "ground_level": None, "water_level": None, "bottom_drained": True,
    "soils": {}, "layers": [],
    "fill": {"gamma_nat": None, "gamma_sat": None, "lifts": []},
    "drains": None, "surcharge": None, "compensation": None,
    "residuals": [], "end": 30 * YEAR,
    "cv_jumps": {}, "confirmed": False, "accepted": [],
}

EXAMPLE = {
    **EMPTY, "ground_level": 0.0, "water_level": -1.0,
    "soils": {
        "klei": dict(gamma_nat=15.5, gamma_sat=15.5, RR=0.03, CR=0.20, Ca=0.008, cv=7e-8, POP=10),
        "zand": dict(gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True),
        "veen": dict(gamma_nat=11, gamma_sat=11, RR=0.05, CR=0.40, Ca=0.025, cv=3.5e-8, POP=10),
    },
    "layers": [dict(soil=s, bottom=b) for s, b in
               [("klei", -3.0), ("zand", -5.0), ("klei", -14.0), ("veen", -15.0), ("zand", -20.0)]],
    "fill": {"gamma_nat": 18, "gamma_sat": 20, "lifts": [dict(day=14.0 * i, thickness=1.0) for i in range(4)]},
    "drains": dict(spacing=1.2, bottom=-15.0, day=30.0),
    "surcharge": dict(thickness=2.0, day=56.0, removal=274.0),
    "residuals": [{"start": 274.0, "end": None}],
}


class InputError(ValueError):
    """Fout in de invoer; de tekst gaat naar het taalmodel en het scherm."""


def number(value, name, low=-math.inf, high=math.inf):
    if isinstance(value, str):
        value = value.replace(",", ".")
    try:
        x = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        x = math.nan
    if not math.isfinite(x) or not low <= x <= high:
        raise InputError(f"{name}: {value!r} is geen geldige waarde")
    return x


def days(value, name="tijd"):
    """274, "274", "9 maanden" of "2 jaar en 3 maanden" naar dagen."""
    text = str(value).strip().lower().replace(",", ".")
    if re.fullmatch(r"(dag\s*)?\d+(\.\d+)?", text):
        return number(text.removeprefix("dag"), name, 0, 1e6)
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*(dag|week|weken|maand|jaren|jaar)(?:en)?\b", text)
    rest = re.sub(r"(\d+(?:\.\d+)?)\s*(dag|week|weken|maand|jaren|jaar)(?:en)?\b|\ben\b|\s", "", text)
    if not parts or rest:
        raise InputError(f"{name}: {value!r} is geen tijd; geef bijvoorbeeld '274 dagen' of '9 maanden'")
    return number(sum(float(n) * UNITS[u] for n, u in parts), name, 0, 1e6)


def spoken_day(t):
    return f"dag {t:.0f}" if t < 730 else f"{t / YEAR:.1f} jaar".replace(".", ",").replace(",0 ", " ")


class Project:
    def __init__(self):
        self.data = copy.deepcopy(EMPTY)
        self.history: list[dict] = []
        self.result = self.previous = None  # laatste en voorlaatste berekening
        self.variants: dict[str, dict] = {}
        self.error = None
        self._undone = False

    # -------------------------------------------------- Wijzigen (de gereedschappen)

    def set_site(self, ground_level=None, water_level=None, bottom_drained=None):
        for name, value in (("ground_level", ground_level), ("water_level", water_level)):
            if value is not None:
                self.data[name] = number(value, name, -100, 500)
        if bottom_drained is not None:
            self.data["bottom_drained"] = bool(bottom_drained)

    def set_soil(self, name, **fields):
        name = self._clean(name)
        soil = dict(self.data["soils"].get(name, {}))
        old_cv = soil.get("cv")
        if fields.get("OCR") is not None and fields.get("POP") is not None:
            raise InputError("geef OCR of POP, niet allebei")
        for key, value in fields.items():
            if value is None:
                continue
            soil[key] = bool(value) if key == "drained" else number(value, f"{key} van {name}", 0)
            if key in ("OCR", "POP"):
                soil.pop("POP" if key == "OCR" else "OCR", None)
        for key in ("gamma_nat", "gamma_sat", "RR", "CR", "Ca", "cv", "ch"):
            if soil.get(key) == 0:
                raise InputError(f"{key} van {name} moet groter dan 0 zijn")
        if soil.get("OCR", 1) < 1:
            raise InputError(f"OCR van {name} moet minstens 1 zijn")
        if "RR" in soil and "CR" in soil and soil["CR"] < soil["RR"]:
            raise InputError(f"CR van {name} ({soil['CR']:g}) is kleiner dan RR ({soil['RR']:g})")
        self.data["soils"][name] = soil

        jumps = self.data["cv_jumps"]
        reference = jumps.get(name, old_cv)
        if reference and soil.get("cv"):
            jumps.pop(name, None)
            if not 1 / 3 <= soil["cv"] / reference <= 3:
                jumps[name] = reference

    def set_profile(self, layers):
        self.data["layers"] = [{"soil": self._clean(l["soil"]), "bottom": number(l["bottom"], "onderkant", -200, 500)}
                               for l in layers]

    def change_layer(self, number_from_top, soil=None, bottom=None):
        layers = self.data["layers"]
        i = int(number(number_from_top, "laagnummer")) - 1
        if not 0 <= i < len(layers):
            raise InputError(f"laag {i + 1} bestaat niet; er zijn {len(layers)} lagen")
        if soil is not None:
            layers[i]["soil"] = self._clean(soil)
        if bottom is not None:
            layers[i]["bottom"] = number(bottom, "onderkant", -200, 500)

    def set_fill(self, gamma_nat=None, gamma_sat=None, lifts=None, series=None):
        fill = self.data["fill"]
        for name, value in (("gamma_nat", gamma_nat), ("gamma_sat", gamma_sat)):
            if value is not None:
                fill[name] = number(value, f"{name} van de ophoging", 1, 30)
        if lifts and series:
            raise InputError("geef losse slagen of een reeks, niet allebei")
        if series:
            count = int(number(series["count"], "aantal slagen", 1, 100))
            start, step = days(series.get("start", 0)), days(series["interval"])
            lifts = [{"day": start + i * step, "thickness": series["thickness"]} for i in range(count)]
        if lifts:
            fill["lifts"] = sorted(({"day": days(l["day"]), "thickness": number(l["thickness"], "slagdikte", 0.01, 30)}
                                    for l in lifts), key=lambda l: l["day"])

    def set_drains(self, spacing=None, bottom=None, length=None, day=None, pattern=None):
        drains = self.data["drains"] = dict(self.data["drains"] or {})
        if spacing is not None:
            drains["spacing"] = number(spacing, "drainafstand", 0.3, 10)
        if bottom is not None and length is not None:
            raise InputError("geef onderkant of lengte van de drains, niet allebei")
        if bottom is not None:
            drains.pop("length", None)
            drains["bottom"] = number(bottom, "onderkant drains", -200, 500)
        if length is not None:
            drains.pop("bottom", None)
            drains["length"] = number(length, "drainlengte", 0.1, 100)
        if day is not None:
            drains["day"] = days(day)
        if pattern is not None:
            if pattern not in ("driehoek", "vierkant"):
                raise InputError("patroon is driehoek of vierkant")
            drains["pattern"] = pattern

    def set_surcharge(self, thickness=None, day=None, removal=None):
        surcharge = self.data["surcharge"] = dict(self.data["surcharge"] or {})
        if thickness is not None:
            surcharge["thickness"] = number(thickness, "overhoogte", 0.01, 30)
        if day is not None:
            surcharge["day"] = days(day)
        if removal is not None:
            text = str(removal).strip()
            if text.startswith("+"):  # "drie maanden langer"
                if surcharge.get("removal") is None:
                    raise InputError("er is nog geen dag van verwijderen om bij op te tellen")
                surcharge["removal"] += days(text[1:])
            else:
                surcharge["removal"] = days(text)

    def set_compensation(self, at=None, target_level=None, thickness=None, placed=None):
        """Automatisch (niveau halen op moment `at`) of met een vaste dikte."""
        if thickness is not None and (at is not None or target_level is not None):
            raise InputError("geef een vaste dikte, of een moment waarop het niveau gehaald moet zijn")
        comp = dict(self.data["compensation"] or {})
        if thickness is not None:
            comp = {"placed": comp.get("placed"), "thickness": number(thickness, "zettingscompensatie", 0.01, 30)}
        else:
            if at is not None or target_level is not None:
                comp.pop("thickness", None)
            if at is not None:
                comp["at"] = days(at)
            if target_level is not None:
                comp["target_level"] = number(target_level, "streefniveau", -100, 500)
        if placed is not None:
            comp["placed"] = days(placed)
        self.data["compensation"] = comp

    def add_residual(self, start, duration=None):
        start = days(start)
        item = {"start": start, "end": None if duration is None else start + days(duration)}
        if item not in self.data["residuals"]:
            self.data["residuals"].append(item)
        if len(self.data["residuals"]) > 6:
            raise InputError("hoogstens zes restzettingen tegelijk; verwijder er eerst een")

    def set_end(self, end):
        self.data["end"] = max(1.0, days(end))

    def remove(self, part, number_from_top=None):
        if part in ("drains", "surcharge", "compensation"):
            self.data[part] = None
        elif part == "residuals":
            if number_from_top is None:
                self.data["residuals"] = []
            else:
                i = int(number(number_from_top, "nummer", 1, 6)) - 1
                if i >= len(self.data["residuals"]):
                    raise InputError("die restzetting bestaat niet")
                del self.data["residuals"][i]
        else:
            raise InputError(f"{part} kan niet worden verwijderd")

    def keep_variant(self, name):
        self.calculate()  # ook wijzigingen eerder in dezelfde beurt tellen mee
        if self.result is None:
            raise InputError("er is nog geen berekening om te bewaren")
        if name not in self.variants and len(self.variants) == 2:
            self.variants.pop(next(iter(self.variants)))  # oudste vervalt: drie lijnen blijft leesbaar
        self.variants[str(name)[:30]] = self.result

    def undo(self):
        if not self.history:
            raise InputError("er is niets om ongedaan te maken")
        keep = {k: self.data[k] for k in ("confirmed", "accepted")}
        self.data = {**self.history.pop(), **keep}
        self._undone = True

    @staticmethod
    def _clean(name):
        name = str(name).strip().lower()
        if not name or len(name) > 40:
            raise InputError("een grondsoort heeft een naam nodig")
        return name

    # ------------------------------------------------------------------ Controleren

    def apply(self, method, arguments):
        """Voert één wijziging uit; bij een fout blijft het model zoals het was."""
        before = copy.deepcopy(self.data)
        try:
            getattr(self, method)(**arguments)
            self._check()
        except InputError:
            self.data = before
            raise
        except (TypeError, KeyError, AttributeError) as e:
            self.data = before
            raise InputError(f"ongeldige aanroep van {method}: {e}") from e

    def commit(self, before, result_before):
        """Sluit een beurt af: één stap ongedaan maken per beurt, en rekenen als het kan."""
        if self.data != before and not self._undone:
            self.history = [*self.history, before][-50:]
        self._undone = False
        self.calculate()
        if result_before is not None and self.result != result_before:
            self.previous = result_before

    def _check(self):
        d = self.data
        levels = [d["ground_level"]] * (d["ground_level"] is not None) + [l["bottom"] for l in d["layers"]]
        for i, (top, bottom) in enumerate(zip(levels, levels[1:])):
            if bottom >= top:
                raise InputError(f"laaggrenzen moeten naar beneden lopen: {bottom:g} ligt niet onder {top:g}")
        s = d["surcharge"] or {}
        if s.get("removal") is not None and s.get("day") is not None and s["removal"] <= s["day"]:
            raise InputError("de overhoogte moet na het aanbrengen worden verwijderd")
        if None not in (d["ground_level"], (d["drains"] or {}).get("bottom")) and d["drains"]["bottom"] >= d["ground_level"]:
            raise InputError("de onderkant van de drains ligt niet onder maaiveld")

    def missing(self):
        d, out = self.data, []
        if d["ground_level"] is None:
            out.append("maaiveld (m NAP)")
        if d["water_level"] is None:
            out.append("grondwaterstand (m NAP)")
        if not d["layers"]:
            out.append("laagopbouw")
        top = d["ground_level"]
        dry = set()  # grondsoorten die (deels) boven water liggen
        for layer in d["layers"]:
            if top is not None and d["water_level"] is not None and top > d["water_level"]:
                dry.add(layer["soil"])
            top = layer["bottom"]
        for name in dict.fromkeys([l["soil"] for l in d["layers"]] + list(d["soils"])):
            soil = d["soils"].get(name, {})
            need = ["gamma_sat", "RR", "CR", "Ca"] + ["cv"] * (not soil.get("drained")) + ["gamma_nat"] * (name in dry)
            gaps = ["cv (of gedraineerd)" if k == "cv" else LABELS.get(k, k) for k in need if k not in soil]
            if "OCR" not in soil and "POP" not in soil:
                gaps.append("OCR of POP")
            if gaps:
                out.append(f"{name}: {', '.join(gaps)}")
        fill = d["fill"]
        if not fill["lifts"]:
            out.append("ophoogslagen (dag en dikte)")
        if fill["gamma_nat"] is None or fill["gamma_sat"] is None:
            out.append("gamma nat en gamma sat van de ophoging")
        for part, label, need in (("drains", "drains", {"spacing": "afstand", "day": "dag van aanbrengen"}),
                                  ("surcharge", "overhoogte", {"thickness": "dikte", "day": "dag van aanbrengen",
                                                               "removal": "dag van verwijderen"})):
            if d[part] is not None:
                out += [f"{label}: {text}" for key, text in need.items() if key not in d[part]]
        if d["drains"] is not None and not {"bottom", "length"} & d["drains"].keys():
            out.append("drains: onderkant of lengte")
        if d["compensation"] is not None and not {"at", "thickness"} & d["compensation"].keys():
            out.append("zettingscompensatie: moment waarop het niveau gehaald moet zijn, of een vaste dikte")
        return out

    def warnings(self):
        out = []
        for name, soil in self.data["soils"].items():
            for key, (low, high) in PLAUSIBLE.items():
                if key in soil and not low <= soil[key] <= high:
                    out.append(f"{name}: {LABELS.get(key, key)} = {soil[key]:g} is ongebruikelijk")
            if {"gamma_nat", "gamma_sat"} <= soil.keys() and soil["gamma_nat"] > soil["gamma_sat"]:
                out.append(f"{name}: gamma nat is groter dan gamma sat")
            if name in self.data["cv_jumps"]:
                out.append(f"{name}: cv gaat van {self.data['cv_jumps'][name]:g} naar {soil['cv']:g} m²/s")
        return out

    def assumptions(self):
        d, out = self.data, []
        if d["drains"] is None:
            out.append("geen drains")
        elif "pattern" not in d["drains"]:
            out.append("drains in driehoekspatroon")
        if d["drains"] is not None:
            out.append("drains 66 mm, zonder versmering of doorstroomweerstand")
        used = {l["soil"] for l in d["layers"]}
        if any("ch" not in s and not s.get("drained") for n, s in d["soils"].items() if n in used):
            out.append("ch gelijk aan cv")
        out.append(f"onderkant profiel {'doorlatend' if d['bottom_drained'] else 'ondoorlatend'}")
        out += ["ophoging oneindig breed", "onderwaterzakken telt mee"]
        return out

    @property
    def needs_confirmation(self):
        """Vóór de eerste som, en bij elke nieuwe waarschuwing. Alleen het scherm kan bevestigen."""
        return not self.data["confirmed"] or bool(set(self.warnings()) - set(self.data["accepted"]))

    def confirm(self):
        if self.missing():
            raise InputError("het model is nog niet compleet")
        self.data["cv_jumps"], accepted = {}, self.warnings()
        self.data.update(confirmed=True, accepted=[w for w in accepted if ": cv gaat van" not in w])
        self.calculate()

    # --------------------------------------------------------------------- Rekenen

    def calculate(self):
        self.error = None
        if self.missing() or self.needs_confirmation:
            self.result = None
            return
        try:
            self.result = self._calculate()
        except (InputError, ValueError, RuntimeError) as e:
            self.result, self.error = None, str(e)

    def _calculate(self):
        d = self.data
        ground, fill, surcharge, comp = d["ground_level"], d["fill"], d["surcharge"], d["compensation"]
        lifts = [(l["day"], l["thickness"]) for l in fill["lifts"]]
        temporary = [(surcharge["day"], surcharge["thickness"]), (surcharge["removal"], -surcharge["thickness"])] if surcharge else []
        placed = lifts[-1][0]
        if comp and comp.get("placed") is not None:
            placed = comp["placed"]

        profile = SoilProfile(ground_level=ground, groundwater_level=d["water_level"], bottom_drained=d["bottom_drained"], layers=[
            Layer(soil=Soil(name=l["soil"], **d["soils"][l["soil"]]), bottom=l["bottom"]) for l in d["layers"]])
        drains = None
        if d["drains"]:
            dr = d["drains"]
            drains = Drains(spacing=dr["spacing"], bottom=ground - dr["length"] if "length" in dr else dr["bottom"], start=dr["day"],
                            pattern={"driehoek": "triangular", "vierkant": "square"}[dr.get("pattern", "driehoek")])

        def height_steps(extra):
            changes = {}
            for day, dh in [*lifts, *temporary, *([(placed, extra)] if extra else [])]:
                changes[day] = changes.get(day, 0) + dh
            return sorted(changes.items())

        def run(extra, t):
            soil = Soil(name="ophoging", gamma_nat=fill["gamma_nat"], gamma_sat=fill["gamma_sat"])
            loads = [Lift(soil=soil, start=day, thickness=h) for day, h in [*lifts, *([(placed, extra)] if extra else [])]]
            if surcharge:
                loads.append(Lift(soil=soil, start=surcharge["day"], end=surcharge["removal"], thickness=surcharge["thickness"]))
            return Model1D(profile=profile, loads=loads, drains=drains, settings=Settings(max_cell_size=0.5)).calculate(t)

        # Zettingscompensatie: extra dikte c zodat de bovenkant op dag `at` op het streefniveau ligt
        extra = 0.0
        design = sum(h for _, h in lifts)
        target = ground + design
        if comp and "thickness" in comp:
            extra = comp["thickness"]
        elif comp:
            at, target = comp["at"], comp.get("target_level", target)
            if at <= placed or at < lifts[-1][0]:
                raise InputError(f"het niveau moet gehaald zijn ná het aanbrengen van de compensatie ({spoken_day(placed)})")
            if surcharge and surcharge["day"] <= at < surcharge["removal"]:
                raise InputError(f"op {spoken_day(at)} ligt de tijdelijke overhoogte er nog; kies een moment vanaf "
                                 f"{spoken_day(surcharge['removal'])}")
            extra = solve(lambda c: ground + design + c - float(run(c, [at]).settlement[0]) - target)

        steps = height_steps(extra)
        spans = [(r["start"], r["end"] or max(d["end"], r["start"])) for r in d["residuals"]]
        moments = {t for span in spans for t in span} | ({comp["at"]} if comp and "at" in comp else set())
        end = max([d["end"], *moments, steps[-1][0] + 1])
        t = np.unique(np.concatenate([np.geomspace(0.5, end, 140), np.linspace(0, min(end, 1.5 * steps[-1][0] + 30), 90),
                                      [0.0, end], sorted(moments)]))
        t = np.sort(np.concatenate([t[~np.isin(t, [s[0] for s in steps])], np.repeat([s[0] for s in steps], 2)]))
        r = run(extra, t)

        height = np.array([sum(dh for day, dh in steps if day < x) for x in t])
        after = np.r_[False, np.diff(t) == 0]  # tweede punt op dezelfde dag: na de stap
        height[after] += [dict(steps)[x] for x in t[after]]
        at_day = lambda x: int(np.searchsorted(t, x, side="right") - 1)
        return {
            "days": t.tolist(), "settlement": r.settlement.tolist(), "surface": (ground + height - r.settlement).tolist(),
            "end": float(end), "final": float(r.settlement[-1]),
            "residuals": [{"start": a, "end": b, "settlement_start": float(r.settlement[at_day(a)]),
                           "residual": float(r.settlement[at_day(b)] - r.settlement[at_day(a)]),
                           "excess_pressure": float(r.excess_pressure[at_day(a)].max())} for a, b in spans],
            "compensation": {"thickness": float(extra), "placed": placed, "at": comp.get("at"),
                             "target": None if "thickness" in comp else target,
                             "gross": design + float(extra)} if comp else None,
            "surcharge": copy.deepcopy(surcharge), "drains": copy.deepcopy(d["drains"]),
        }

    # -------------------------------------------------------------------- Uitlezen

    def status(self):
        """Compact, voor het taalmodel. Zettingen in hele centimeters, zodat het niets hoeft om te rekenen."""
        out = {"ontbreekt": self.missing(), "waarschuwingen": self.warnings(),
               "wacht_op_bevestiging_op_scherm": not self.missing() and self.needs_confirmation}
        if self.error:
            out["rekenfout"] = self.error
        if self.result:
            out["resultaat"] = summary(self.result)
            if self.variants:
                out["bewaarde_varianten"] = {k: summary(v) for k, v in self.variants.items()}
        return out

    def inputs(self):
        return {k: v for k, v in self.data.items() if k not in ("confirmed", "accepted", "cv_jumps")}

    def view(self):
        """Alles voor het scherm."""
        return {"data": self.inputs(), "missing": self.missing(), "warnings": self.warnings(),
                "assumptions": self.assumptions(), "needs_confirmation": self.needs_confirmation, "error": self.error,
                "result": self.result, "previous": self.previous if self.result else None, "variants": self.variants,
                "can_undo": bool(self.history)}


def solve(f, tol=5e-4):
    """Nulpunt van een stijgende functie op [0, 20] m, door halveren met regula falsi (Illinois)."""
    a, fa = 0.0, f(0.0)
    if fa >= -tol:
        return 0.0
    b = min(20.0, -fa)
    while (fb := f(b)) < 0:
        if b >= 20:
            raise InputError("het streefniveau is niet haalbaar: extra grond geeft net zoveel extra zetting")
        a, fa, b = b, fb, min(20.0, 1.5 * b)
    for _ in range(60):
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if abs(fc) < tol:
            break
        if fc < 0:
            a, fa, fb = c, fc, fb / 2
        else:
            b, fb, fa = c, fc, fa / 2
    return c


def summary(result):
    cm = lambda x: round(100 * x)
    out = {"eindzetting_cm": cm(result["final"]), "eind": spoken_day(result["end"]),
           "restzettingen": [{"vanaf": spoken_day(r["start"]), "tot": spoken_day(r["end"]), "restzetting_cm": cm(r["residual"]),
                              "zetting_tot_dan_cm": cm(r["settlement_start"]),
                              "wateroverspanning_max_kPa": round(r["excess_pressure"], 1)} for r in result["residuals"]]}
    if c := result["compensation"]:
        out["zettingscompensatie"] = {"extra_dikte_cm": cm(c["thickness"]), "bruto_ophoging_cm": cm(c["gross"]),
                                      "aangebracht": spoken_day(c["placed"])}
    return out
