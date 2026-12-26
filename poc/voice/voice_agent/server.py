# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""Lokale webserver voor één gebruiker. Luistert alleen op deze computer; de API-sleutel blijft hier."""
from __future__ import annotations

import copy
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import Agent
from .openrouter import OpenRouter, ServiceError
from .project import EXAMPLE, InputError, Project

PORT = int(os.environ.get("PORT", 8765))
PAGE = Path(__file__).parent / "static" / "index.html"
MAX_BODY = 25_000_000


def load_env(path=Path(".env")):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class Api:
    def __init__(self, service: OpenRouter):
        self.service, self.agent, self.lock = service, Agent(service), threading.Lock()

    def talk(self, body):
        start = time.perf_counter()
        text = str(body.get("text") or "").strip() or self.service.transcribe(body["audio"])
        heard = time.perf_counter()
        if not text:
            raise InputError("ik heb niets verstaan")
        out = self.agent.turn(text)
        return {"transcript": text, **out,
                "seconds": {"herkennen": round(heard - start, 1), "taalmodel": round(time.perf_counter() - heard, 1)}}

    def confirm(self, body):
        return {"reply": self.agent.confirm()}

    def undo(self, body):
        project = self.agent.project
        before, result = copy.deepcopy(project.data), project.result
        project.undo()
        project.commit(before, result)
        return {}

    def reset(self, body):
        self.agent = Agent(self.service)
        return {}

    def example(self, body):
        self.reset(body)
        self.agent.project.data = copy.deepcopy(EXAMPLE)
        return {}


def make_handler(api: Api, port: int):
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, content, kind="application/json; charset=utf-8"):
            data = content if isinstance(content, bytes) else json.dumps(content, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self._send(403, {"error": "alleen lokaal"})
            if self.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/state":
                with api.lock:
                    return self._send(200, {"state": api.agent.project.view(), "has_key": api.service.has_key})
            self._send(404, {"error": "niet gevonden"})

        def do_POST(self):
            # Een andere website kan geen JSON sturen zonder toestemming, en geen vreemde Host gebruiken
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self._send(403, {"error": "alleen lokaal"})
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                return self._send(413, {"error": "de opname is te lang"})
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                if self.path == "/speak":
                    return self._send(200, api.service.speak(str(body["text"])), "audio/mpeg")
                action = {"/talk": api.talk, "/confirm": api.confirm, "/undo": api.undo,
                          "/reset": api.reset, "/example": api.example}.get(self.path)
                if action is None:
                    return self._send(404, {"error": "niet gevonden"})
                with api.lock:
                    out = action(body)
                    out["state"] = api.agent.project.view()
                self._send(200, out)
            except (InputError, ServiceError) as e:
                self._send(400, {"error": str(e)})
            except (KeyError, TypeError, ValueError) as e:
                self._send(400, {"error": f"onverwacht antwoord of verzoek ({type(e).__name__}: {e})"})

        def log_message(self, *args):
            pass

    return Handler


def main():
    load_env()
    service = OpenRouter(os.environ.get("OPENROUTER_API_KEY", ""))
    server = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(Api(service), PORT))
    url = f"http://localhost:{PORT}"
    print(f"A-Settlement spraak-PoC op {url}  (stoppen: Ctrl+C)")
    if not service.has_key:
        print("Let op: geen OPENROUTER_API_KEY gevonden. Zet hem in .env; tot die tijd werkt alleen het voorbeeld.")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
