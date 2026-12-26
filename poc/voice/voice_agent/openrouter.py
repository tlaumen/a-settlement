# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Tom Laumen - ARI.engineer
"""De drie aanroepen naar OpenRouter: herkennen, praten met het taalmodel, uitspreken."""
from __future__ import annotations

import os

import httpx

URL = "https://openrouter.ai/api/v1"
MODELS = {"LLM_MODEL": "anthropic/claude-haiku-5.5", "STT_MODEL": "elevenlabs/scribe-v2",
          "TTS_MODEL": "elevenlabs/eleven-flash-v2.5", "TTS_VOICE": "sarah"}
KEYTERMS = ["RR", "CR", "C-alfa", "cv", "ch", "OCR", "POP", "gamma nat", "gamma sat", "NAP", "maaiveld",
            "grondwaterstand", "slappe klei", "klei", "veen", "zand", "leem", "drains", "hart-op-hart", "slag",
            "ophoging", "overhoogte", "voorbelasting", "zettingscompensatie", "restzetting", "wateroverspanning",
            "driehoekspatroon", "kilonewton", "tot de min"]
_HELP = {401: "de API-sleutel klopt niet", 402: "het tegoed op OpenRouter is op", 404: "dit model bestaat niet op OpenRouter",
         429: "te veel aanvragen, probeer het zo opnieuw"}


class ServiceError(RuntimeError):
    pass


class OpenRouter:
    def __init__(self, key: str, transport: httpx.BaseTransport | None = None):
        self.models = {k: os.environ.get(k) or v for k, v in MODELS.items()}
        self.has_key = bool(key)
        self.http = httpx.Client(base_url=URL, timeout=60, transport=transport,
                                 headers={"Authorization": f"Bearer {key}", "X-Title": "A-Settlement voice PoC"})
        self._keyterms = True

    def _post(self, path, body) -> httpx.Response:
        if not self.has_key:
            raise ServiceError("er is geen OPENROUTER_API_KEY ingesteld; zet hem in poc/voice/.env en start opnieuw")
        try:
            r = self.http.post(path, json=body)
        except httpx.HTTPError as e:
            raise ServiceError(f"OpenRouter is niet bereikbaar ({type(e).__name__})") from e
        if r.is_error:
            try:
                detail = r.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                detail = r.text[:200]
            error = ServiceError(f"OpenRouter {r.status_code}: {_HELP.get(r.status_code, detail)}")
            error.status = r.status_code
            raise error
        return r

    def transcribe(self, wav_base64: str) -> str:
        body = {"model": self.models["STT_MODEL"], "language": "nl", "input_audio": {"data": wav_base64, "format": "wav"}}
        if self._keyterms:
            try:
                return self._post("/audio/transcriptions", {**body, "keyterms": KEYTERMS}).json()["text"].strip()
            except ServiceError as e:
                if getattr(e, "status", None) != 400:
                    raise
                self._keyterms = False  # deze aanbieder kent geen keyterms; verder zonder
        return self._post("/audio/transcriptions", body).json()["text"].strip()

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        data = self._post("/chat/completions", {"model": self.models["LLM_MODEL"], "messages": messages, "tools": tools,
                                                "reasoning": {"effort": "low"}, "max_tokens": 4000}).json()
        if "choices" not in data:  # OpenRouter kan een fout van de aanbieder met status 200 doorgeven
            raise ServiceError(f"OpenRouter: {data.get('error', {}).get('message', 'onverwacht antwoord')}")
        return data["choices"][0]["message"]

    def speak(self, text: str) -> bytes:
        return self._post("/audio/speech", {"model": self.models["TTS_MODEL"], "voice": self.models["TTS_VOICE"],
                                            "input": text[:1500], "response_format": "mp3",
                                            "provider": {"options": {"elevenlabs": {"language_code": "nl"}}}}).content
