# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""PoC zonder netwerk: OpenRouter is nagebootst, het rekenen is echt."""
import copy
import json

import httpx
import numpy as np
import pytest

from asettlement import Drains, Layer, Lift, Model1D, Settings, Soil, SoilProfile
from voice_agent.agent import Agent
from voice_agent.openrouter import OpenRouter, ServiceError
from voice_agent.project import EXAMPLE, InputError, Project, days
from voice_agent.server import Api
from voice_agent.tools import TOOLS, run_tool


class Fake:
    """Speelt vooraf bepaalde antwoorden van het taalmodel af en bewaart de verzoeken."""

    def __init__(self, *messages, keyterms=True):
        self.messages, self.requests, self.keyterms = list(messages), [], keyterms

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if request.url.path.endswith("transcriptions"):
            if "keyterms" in body and not self.keyterms:
                return httpx.Response(400, json={"error": {"message": "keyterms not supported"}})
            return httpx.Response(200, json={"text": " maaiveld op nul "})
        if request.url.path.endswith("speech"):
            return httpx.Response(200, content=b"mp3")
        message = self.messages.pop(0)
        return message if isinstance(message, httpx.Response) else httpx.Response(200, json={"choices": [{"message": message}]})

    def service(self):
        return OpenRouter("sk-test", httpx.MockTransport(self))


def calls(*items):
    return {"content": None, "reasoning_details": [{"type": "x"}], "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(items)]}


def example():
    p = Project()
    p.data = copy.deepcopy(EXAMPLE)
    p.confirm()
    return p


def change(p, method, **arguments):
    before, result = copy.deepcopy(p.data), p.result
    p.apply(method, arguments)
    p.commit(before, result)


def at(result, key, day):
    return result[key][np.searchsorted(result["days"], day, side="right") - 1]


@pytest.mark.parametrize("text, expected", [("274", 274), ("dag 30", 30), ("9 maanden", 273.94), ("30 jaar", 10957.5),
                                            ("2 jaar en 3 maanden", 821.81), ("1,5 jaar", 547.88), ("3 weken", 21)])
def test_times(text, expected):
    assert days(text) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("text", ["", "straks", "-3", "9 maanden min 2 dagen", "nan"])
def test_times_refused(text):
    with pytest.raises(InputError):
        days(text)


def test_whole_model_by_voice_equals_direct_calculation():
    """Alles inspreken in losse stukken geeft exact dezelfde som als de Python-API."""
    clay = dict(gamma_nat=15.5, gamma_sat=15.5, RR=0.03, CR=0.2, Ca=0.008, cv=7e-8, POP=10)
    fake = Fake(
        calls(("set_site", dict(ground_level=0, water_level=-1)),
              ("set_profile", dict(layers=[dict(soil="Klei", bottom=-3), dict(soil="zand", bottom=-5), dict(soil="klei", bottom=-14)]))),
        {"content": "Wat zijn de parameters van de klei?"},
        calls(("set_soil", dict(name="klei", **clay)), ("set_soil", dict(name="zand", gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True))),
        {"content": "En de ophoging?"},
        calls(("set_fill", dict(gamma_nat=18, gamma_sat=20, series=dict(count=4, thickness=1, interval="14 dagen"))),
              ("set_drains", dict(spacing=1.2, bottom=-14, day="30 dagen")),
              ("set_surcharge", dict(thickness=2, day="56", removal="274")), ("add_residual", dict(start="274"))),
        {"content": "Controleer het model op het scherm."})
    agent = Agent(fake.service())
    agent.turn("...")
    assert any("klei: gamma sat, RR, CR" in m for m in agent.project.missing())
    agent.turn("...")
    agent.turn("...")
    p = agent.project
    assert p.missing() == [] and p.result is None and p.needs_confirmation  # niet rekenen zonder bevestiging
    assert "centimeter" in agent.confirm()

    k = Soil(name="klei", RR=0.03, CR=0.2, Ca=0.008, gamma_sat=15.5, gamma_nat=15.5, cv=7e-8, POP=10)
    z = Soil(name="zand", RR=0.002, CR=0.006, Ca=1e-5, gamma_sat=20, drained=True, OCR=1)
    w = Soil(name="ophoging", gamma_nat=18, gamma_sat=20)
    direct = Model1D(
        profile=SoilProfile(ground_level=0, groundwater_level=-1, layers=[Layer(soil=k, bottom=-3), Layer(soil=z, bottom=-5), Layer(soil=k, bottom=-14)]),
        loads=[*(Lift(start=14 * i, thickness=1, soil=w) for i in range(4)), Lift(start=56, end=274, thickness=2, soil=w)],
        drains=Drains(spacing=1.2, bottom=-14, start=30), settings=Settings(max_cell_size=0.5)).calculate(p.result["days"])
    assert np.array_equal(direct.settlement, p.result["settlement"])

    # Het taalmodel krijgt zijn eigen bericht ongewijzigd terug, met één antwoord per aanroep
    messages = fake.requests[1][1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "tool"]
    assert messages[2]["reasoning_details"] and messages[3]["tool_call_id"] == "c0"


def test_compensation_reaches_target_and_follows_changes():
    p = example()
    change(p, "set_compensation", at="274 dagen")
    assert at(p.result, "surface", 274) == pytest.approx(4.0, abs=1e-3)
    first = p.result["compensation"]["thickness"]
    change(p, "set_surcharge", thickness=3)
    assert p.result["compensation"]["thickness"] > first
    assert at(p.result, "surface", 274) == pytest.approx(4.0, abs=1e-3)
    change(p, "set_compensation", target_level=4.3)
    assert at(p.result, "surface", 274) == pytest.approx(4.3, abs=1e-3)
    change(p, "set_compensation", thickness=1)
    assert p.result["compensation"]["gross"] == 5
    change(p, "set_compensation", at="100 dagen")  # dan ligt de overhoogte er nog
    assert p.result is None and "overhoogte" in p.error


def test_surcharge_lowers_residual_and_undo_restores():
    p = example()
    with_surcharge = p.result
    change(p, "remove", part="surcharge")
    assert p.result["residuals"][0]["residual"] > with_surcharge["residuals"][0]["residual"]
    assert p.previous == with_surcharge
    before, result = copy.deepcopy(p.data), p.result
    p.undo()
    p.commit(before, result)
    assert p.result == with_surcharge and not p.history


def test_surcharge_longer():
    p = example()
    change(p, "set_surcharge", removal="+3 maanden")
    assert p.data["surcharge"]["removal"] == pytest.approx(274 + 365.25 / 4)
    change(p, "remove", part="surcharge")
    assert run_tool(p, "set_surcharge", '{"removal": "+3 maanden"}')[1]


def test_residual_moment_can_be_added():
    p = example()
    change(p, "add_residual", start="1 jaar", duration="10 jaar")
    r = p.result["residuals"][1]
    assert r["end"] == pytest.approx(11 * 365.25)
    assert r["residual"] == at(p.result, "settlement", r["end"]) - at(p.result, "settlement", r["start"])


def test_factor_ten_in_cv_needs_confirmation():
    p = example()
    change(p, "set_soil", name="klei", cv=7e-7)
    assert p.result is None and any("cv gaat van" in w for w in p.warnings())
    change(p, "set_soil", name="klei", cv=8e-8)  # verbeterd: geen bevestiging meer nodig
    assert p.result is not None
    change(p, "set_soil", name="klei", cv=7e-7)
    p.confirm()
    assert p.result is not None and not p.warnings()


@pytest.mark.parametrize("name, arguments", [
    ("set_soil", dict(name="klei", CR=0.01)), ("set_soil", dict(name="klei", cv=-1)), ("set_soil", dict(name="klei", cv=0)),
    ("set_soil", dict(name="klei", OCR=2, POP=5)), ("set_profile", dict(layers=[dict(soil="klei", bottom=3)])),
    ("change_layer", dict(number_from_top=9, bottom=-2)), ("set_surcharge", dict(removal="10")), ("set_soil", dict(name="klei", c_v=1)),
    ("set_fill", dict(lifts=[dict(day="straks", thickness=1)])), ("confirm", {}), ("set_profile", dict(layers=["klei"])),
    ("set_drains", dict(bottom=2)), ("set_soil", dict(name="klei", cv=True))])
def test_bad_input_changes_nothing(name, arguments):
    p = example()
    before = copy.deepcopy(p.data)
    assert run_tool(p, name, json.dumps(arguments))[1]
    assert p.data == before


def test_failed_turn_rolls_back():
    fake = Fake(calls(("set_site", dict(ground_level=5))), httpx.Response(402, json={"error": {"message": "x"}}))
    agent = Agent(fake.service())
    with pytest.raises(ServiceError, match="tegoed"):
        agent.turn("maaiveld op 5")
    assert agent.project.data["ground_level"] is None and not agent.turns


def test_transcription_falls_back_without_keyterms():
    fake = Fake({"content": "Oké."}, keyterms=False)
    out = Api(fake.service()).talk({"audio": "UklGRg=="})
    assert out["transcript"] == "maaiveld op nul"
    assert ["keyterms" in body for path, body in fake.requests if path.endswith("transcriptions")] == [True, False]


def test_every_tool_is_a_project_method():
    assert all(callable(getattr(Project, t["function"]["name"])) for t in TOOLS)
