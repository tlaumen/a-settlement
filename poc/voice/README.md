# PoC: A-Settlement met spraak

Bouw een 1D-zettingsmodel op door te praten en bekijk daarna varianten. Alles loopt via OpenRouter, met één API-sleutel.
Dit is een proefversie, los van de rekenkern: die wordt alleen aangeroepen en is niet aangepast.

## Starten
Je hebt [uv](https://docs.astral.sh/uv/) nodig en een sleutel van openrouter.ai met wat tegoed.

    cd poc/voice
    cp .env.example .env        # vul OPENROUTER_API_KEY in
    uv run voice-agent

Uv compileert de rekenkern zelf. De pagina opent op http://localhost:8765. Houd de knop of de spatiebalk ingedrukt terwijl
je praat. Typen kan ook: zo zie je of een fout uit de spraakherkenning of uit het taalmodel komt.

Zonder sleutel werkt "Voorbeeld laden" ook, maar kun je niet praten of typen.

## Opbouw
Afhankelijkheden lopen één kant op: `poc/voice` kent `asettlement`, niet andersom.

| Bestand | Doet | AI of netwerk |
|---|---|---|
| `voice_agent/project.py` | Conceptmodel, controles, zettingscompensatie, aanroep van `Model1D` | nee |
| `voice_agent/tools.py` | De gereedschappen voor het taalmodel; elk is een methode van `Project` | nee |
| `voice_agent/agent.py` | Eén gespreksbeurt: gereedschappen uitvoeren tot er een antwoord is | via `openrouter.py` |
| `voice_agent/prompt.md` | Werkwijze en getalregels voor het taalmodel | |
| `voice_agent/openrouter.py` | Herkennen (Scribe), gesprek (Haiku), voorlezen (ElevenLabs) | ja |
| `voice_agent/server.py` | Webserver, alleen op deze computer | |
| `voice_agent/static/index.html` | Scherm: opname, model, grafieken | |

    microfoon -> Scribe -> Haiku -> gereedschappen -> Project -> A-Settlement
                              ^                          |            |
                              +---- wat ontbreekt, ------+            v
                                    uitkomsten                     scherm

Het taalmodel bewaart en berekent niets. Het kan ook niet bevestigen: vóór de eerste som, en bij elke nieuwe waarschuwing
(ongebruikelijke waarde, of cv meer dan een factor 3 anders) druk je zelf op de knop.

## Resultaten bekijken
Na de eerste som rekent elke wijziging direct door. De vorige uitkomst blijft als stippellijn staan. Je kunt zeggen:

- "Toon de restzetting vanaf negen maanden, over dertig jaar."
- "Compenseer de zetting, zodat we op dag 274 op niveau zitten."
- "Maak de overhoogte een meter hoger" of "laat hem drie maanden langer liggen."
- "Bewaar dit als variant A en zet de drains op anderhalve meter."
- "Ga een stap terug."

## Rekenregels van de PoC
- **Restzetting**: zetting op het eindmoment min de zetting op het beginmoment. Valt het begin samen met het verwijderen van
  de overhoogte, dan zit de zwel daarna er dus in.
- **Zettingscompensatie**: extra blijvende grond, standaard aangebracht bij de laatste slag, zo dik dat de bovenkant op
  het gekozen moment op maaiveld plus ontwerphoogte ligt. De extra zetting door die grond telt mee. Na elke wijziging
  wordt de dikte opnieuw bepaald. Zetting ná dat moment wordt niet gecompenseerd. Een vaste dikte kan ook.
- **Overhoogte** komt boven op de blijvende ophoging en de compensatie.
- Alleen een oneindig brede ophoging; drains van 66 mm zonder versmering. Een maand is 365,25/12 dagen.
- De grenzen voor "ongebruikelijk" staan in `PLAUSIBLE` in `project.py`. Ze vangen versprekingen en zijn geen norm.

## Privacy
Je opname, de tekst en het hele model gaan naar OpenRouter en de aanbieders erachter. Gebruik geen vertrouwelijke
projectgegevens. De sleutel blijft op je computer in `.env`; dat bestand staat in `.gitignore`.

## Testen
    uv run pytest

De tests bootsen OpenRouter na en rekenen echt.
