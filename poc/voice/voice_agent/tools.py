# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""De gereedschappen die het taalmodel mag gebruiken. Elke naam is een methode van Project."""
from __future__ import annotations

import json

from .project import InputError, Project

NUM, TEXT, BOOL = {"type": "number"}, {"type": "string"}, {"type": "boolean"}
TIME = {"type": "string", "description": "dagen vanaf de start, zoals gezegd: '30 dagen', '9 maanden', '2 jaar en 3 maanden'"}


def _d(schema, description):
    return {**schema, "description": description}


def _tool(name, description, required=(), /, **properties):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required), "additionalProperties": False}}}


TOOLS = [
    _tool("set_site", "Maaiveld, grondwaterstand en onderrand.",
          ground_level=_d(NUM, "m NAP"), water_level=_d(NUM, "m NAP"), bottom_drained=_d(BOOL, "onderkant doorlatend?")),
    _tool("set_soil", "Maak een grondsoort of wijzig genoemde parameters. Geef alleen wat gezegd is.", ["name"],
          name=TEXT, gamma_nat=_d(NUM, "kN/m³, boven water"), gamma_sat=_d(NUM, "kN/m³, onder water"),
          RR=NUM, CR=NUM, Ca=_d(NUM, "C-alfa"), cv=_d(NUM, "m²/s, bijvoorbeeld 2e-8"), ch=_d(NUM, "m²/s"),
          OCR=NUM, POP=_d(NUM, "kPa"), drained=_d(BOOL, "volledig gedraineerde laag, bijvoorbeeld doorlopend zand; geen cv nodig")),
    _tool("set_profile", "Zet de hele laagopbouw, van boven naar beneden. Vervangt de bestaande lagen.", ["layers"],
          layers={"type": "array", "minItems": 1, "items": {
              "type": "object", "properties": {"soil": TEXT, "bottom": _d(NUM, "onderkant in m NAP; 'min 3' is -3")},
              "required": ["soil", "bottom"], "additionalProperties": False}}),
    _tool("change_layer", "Wijzig één laag.", ["number_from_top"], number_from_top=_d(NUM, "1 is de bovenste laag"),
          soil=TEXT, bottom=_d(NUM, "m NAP")),
    _tool("set_fill", "Blijvende ophoging. Gebruik series voor gelijke slagen met een vast interval, anders lifts. "
          "Slagen vervangen de bestaande slagen.",
          gamma_nat=_d(NUM, "kN/m³"), gamma_sat=_d(NUM, "kN/m³"),
          lifts={"type": "array", "items": {"type": "object", "properties": {"day": TIME, "thickness": _d(NUM, "m")},
                                            "required": ["day", "thickness"], "additionalProperties": False}},
          series={"type": "object", "properties": {"count": NUM, "thickness": _d(NUM, "m per slag"), "interval": TIME, "start": TIME},
                  "required": ["count", "thickness", "interval"], "additionalProperties": False}),
    _tool("set_drains", "Verticale drains toevoegen of wijzigen.", spacing=_d(NUM, "hart-op-hart, m"),
          bottom=_d(NUM, "onderkant in m NAP"), length=_d(NUM, "of: lengte onder maaiveld, m"), day=TIME,
          pattern={"type": "string", "enum": ["driehoek", "vierkant"]}),
    _tool("set_surcharge", "Tijdelijke overhoogte (voorbelasting) toevoegen of wijzigen.",
          thickness=_d(NUM, "m"), day=_d(TIME, "aanbrengen"), removal=_d(TIME, "verwijderen, dagen vanaf de start; '3 maanden langer' is '+3 maanden'")),
    _tool("set_compensation", "Zettingscompensatie: extra blijvende grond. De server berekent de dikte zodat de bovenkant "
          "op moment `at` op niveau ligt. Of geef een vaste dikte.",
          at=_d(TIME, "moment waarop het niveau gehaald moet zijn, vaak de oplevering"),
          target_level=_d(NUM, "gewenste bovenkant, m NAP; standaard maaiveld plus de ontwerphoogte"),
          thickness=_d(NUM, "vaste dikte, m"), placed=_d(TIME, "dag van aanbrengen; standaard bij de laatste slag")),
    _tool("add_residual", "Toon de restzetting vanaf een moment.", ["start"], start=TIME,
          duration=_d(TIME, "duur na start, bijvoorbeeld '30 jaar'; standaard tot het einde van de berekening")),
    _tool("set_end", "Einde van de berekening.", ["end"], end=TIME),
    _tool("remove", "Verwijder een onderdeel.", ["part"],
          part={"type": "string", "enum": ["drains", "surcharge", "compensation", "residuals"]},
          number_from_top=_d(NUM, "alleen bij residuals: welke; anders allemaal")),
    _tool("keep_variant", "Bewaar het huidige resultaat onder een naam om mee te vergelijken (hoogstens twee).", ["name"], name=TEXT),
    _tool("undo", "Maak de wijzigingen van de vorige beurt ongedaan."),
]
_ALLOWED = {t["function"]["name"]: t["function"]["parameters"]["properties"].keys() for t in TOOLS}


def run_tool(project: Project, name: str, arguments: str) -> tuple[dict, str | None]:
    """Voert een aanroep uit. Geeft (argumenten, foutmelding of None)."""
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}, "de argumenten zijn geen geldige JSON"
    if name not in _ALLOWED or not isinstance(args, dict):
        return {}, f"onbekend gereedschap {name}"
    if unknown := args.keys() - _ALLOWED[name]:
        return args, f"onbekende velden: {', '.join(sorted(unknown))}"
    try:
        project.apply(name, args)
    except InputError as e:
        return args, str(e)
    return args, None
