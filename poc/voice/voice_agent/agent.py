# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Eén gespreksbeurt: tekst erin, gereedschappen uitvoeren, antwoord eruit."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .openrouter import OpenRouter, ServiceError
from .project import Project, summary
from .tools import TOOLS, run_tool

PROMPT = Path(__file__).with_name("prompt.md").read_text(encoding="utf-8")
MAX_ROUNDS = 6
MAX_TURNS = 12  # het model staat elke beurt volledig in de context, dus oude beurten mogen weg


class Agent:
    def __init__(self, service: OpenRouter):
        self.service = service
        self.project = Project()
        self.turns: list[list[dict]] = []

    def turn(self, text: str) -> dict:
        """Lukt de beurt niet, dan blijven model en gesprek zoals ze waren."""
        project, saved = self.project, copy.deepcopy(self.project)
        before, result_before = copy.deepcopy(project.data), project.result
        context = json.dumps({"model": project.inputs(), "status": project.status()}, ensure_ascii=False)
        new = [{"role": "user", "content": text}]
        past = [m for turn in self.turns[-MAX_TURNS:] for m in turn]
        current = [{"role": "user", "content": f"{text}\n\n<huidig_model>\n{context}\n</huidig_model>"}]
        actions = []
        try:
            for _ in range(MAX_ROUNDS):
                message = self.service.chat([{"role": "system", "content": PROMPT}, *past, *current, *new[1:]], TOOLS)
                new.append({"role": "assistant", **message})
                calls = message.get("tool_calls") or []
                if not calls:
                    break
                outcomes = []
                for call in calls:
                    name = call["function"]["name"]
                    args, error = run_tool(project, name, call["function"]["arguments"])
                    actions.append({"tool": name, "arguments": args, "error": error})
                    outcomes.append({"gelukt": error is None, **({"fout": error} if error else {})})
                project.calculate()
                outcomes[-1]["status"] = project.status()  # één keer, na alle wijzigingen
                new += [{"role": "tool", "tool_call_id": c["id"], "content": json.dumps(o, ensure_ascii=False)}
                        for c, o in zip(calls, outcomes)]
            else:
                raise ServiceError("het taalmodel kwam er niet uit; zeg het in kleinere stukken")
        except Exception:
            self.project = saved
            raise
        project.commit(before, result_before)
        self.turns = [*self.turns, new][-MAX_TURNS:]
        return {"reply": (new[-1].get("content") or "Gedaan.").strip(), "actions": actions}

    def confirm(self) -> str:
        """De knop op het scherm. Het antwoord is een vaste zin, zonder taalmodel."""
        self.project.confirm()
        if self.project.error:
            return f"De berekening lukt niet: {self.project.error}."
        s = summary(self.project.result)
        text = f"De zetting na {s['eind']} is {s['eindzetting_cm']} centimeter."
        for r in s["restzettingen"]:
            text += f" De restzetting vanaf {r['vanaf']} is {r['restzetting_cm']} centimeter."
        return text
