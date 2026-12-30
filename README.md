# A-Settlement

**In English.** A-Settlement calculates the settlement of soft soil under fills over time. It combines the NEN-Bjerrum
isotach model with Darcy consolidation, vertical drains (Hansbo), load spreading (Buisman) and fill that loses weight as it
sinks below the groundwater. `Model1D` handles wide fills and `Model2D` cross-sections with slopes, one vertical at a time.
The solver is written in Zig and a 1D calculation takes a few milliseconds. Input and output are Pydantic models. The API and
error messages are in English, the rest of this page is in Dutch; the example below speaks for itself. Results have been
checked against analytical solutions and D-Settlement, not against field measurements. No warranty: check results yourself.

Zettingsmodel in Zig met een Python-API: NEN-Bjerrum (isotachen), Darcy-consolidatie, Hansbo-drains,
spanningsspreiding volgens Buisman en onderwaterzakken. Versie 0.4.0.

    pip install a-settlement            # of: uv pip install a-settlement

## Rekenvoorbeeld
Drie meter ophoging op slappe klei, met drains en een meter tijdelijke overhoogte:

```python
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
result = model.calculate(end=10950)   # 30 jaar

result.settlement_at(270)                          # 0.97 m
result.residual_settlement(270, 10950)             # 0.02 m, van dag 270 tot 30 jaar
result.degree_of_consolidation(270, top_layer)     # 97 %, gemiddeld over de laag
result.degree_of_consolidation(270, top_layer, method="min")   # 97 %, de slechtste cel
```

Twee standaardgrafieken, met `pip install "a-settlement[plot]"`:

```python
import matplotlib.pyplot as plt

result.plot_settlement()              # ophoogschema, belasting op maaiveld en zetting tegen log(tijd)
result.plot_depth([60, 270, 10950])   # wateroverspanning, korrelspanning en rek over de diepte
plt.show()
```

Beide geven een matplotlib-`Figure`, dus opslaan kan met `.savefig("zetting.png")`.

- **Eenheden**: m, dag, kPa en kN/m³; alleen `cv` en `ch` in m²/s. Alle niveaus in hetzelfde stelsel, bijvoorbeeld NAP.
- **Grondsoorten**: een `Soil` geldt voor lagen én ophoging. Een ophoging gebruikt alleen de volumegewichten; een laag heeft
  ook RR, CR, Ca, OCR of POP, en cv nodig (geen cv bij `drained=True`).
- **Lagen**: van boven naar beneden, elk met alleen de onderkant. De bovenste begint op `ground_level`.
- **`gamma_nat`** geldt boven de grondwaterstand, **`gamma_sat`** eronder.
- **Stijghoogte**: zonder opgave overal de grondwaterstand; zie [Stijghoogte](#stijghoogte).
- **Tijdelijk**: een belasting met `end` wordt die dag verwijderd; zonder `end` blijft hij liggen.
- **Tijdstippen**: je geeft alleen de einddatum. Het model bewaart de toestand op elke dag dat er iets verandert (slag, einde
  van geleidelijk ophogen, verwijderen, start van de drains), daarna in een oplopende reeks vanaf 0,1 dag, en op het einde. De
  methoden werken voor elke dag en interpoleren daartussen lineair. Op een dag met een sprong geldt de toestand net ervoor.
- **`degree_of_consolidation`** is het aanpassingspercentage 100·(1 - u/Δσ) voor de totale belasting op dat moment. Na het verwijderen
  van overhoogte kan het boven 100 % komen: de laag zwelt dan nog.

Meer op het resultaat, als numpy-arrays en in de JSON:
- per dag in `times`: `settlement`, `fill_height` (zoals aangebracht), `surface_load` (op maaiveld, na onderwaterzakken) en
  `bottom_load` (in de onderste cel, na spreiding en onderwaterzakken);
- per dag en per cel op `levels`: `excess_pressure`, `effective_stress` en `strain`.

## Stijghoogte
Met alleen `groundwater_level` is de waterspanning hydrostatisch. Wijkt de stijghoogte in de diepte af,
geef die dan met `heads`, per laag:

```python
from asettlement import HeadAtLevel, HeadAtX, LayerHead

SoilProfile(ground_level=0.0, groundwater_level=-0.5, layers=[top_layer, deep_layer],
            heads={top_layer: LayerHead(top=-0.5, bottom=-2.0),    # lineair ertussen
                   deep_layer: -2.0})
```

Voor een laag die er niet in staat, geldt de grondwaterstand. In JSON is de sleutel de plaats van de laag in `layers`, vanaf 0:
`"heads": {"0": {"top": -0.5, "bottom": -2.0}, "1": -2.0}`. Zo wordt hij ook bewaard in `profile.heads`.

Of met losse punten over de diepte, bijvoorbeeld uit peilbuizen:

```python
SoilProfile(ground_level=0.0, groundwater_level=-0.5, layers=[top_layer, deep_layer],
            heads=[HeadAtLevel(level=-3.0, head=-0.5), HeadAtLevel(level=-9.0, head=-2.0)])
```

- Boven het bovenste punt geldt de grondwaterstand, onder het onderste punt de stijghoogte van dat punt.
- Sprongen tussen lagen mogen. Bij losse punten zijn dat twee punten op hetzelfde niveau.
- `groundwater_level` blijft het freatisch vlak: het bepaalt waar `gamma_nat` of `gamma_sat` geldt, en het onderwaterzakken.
- In een laag die deels boven water ligt, geldt de bovenste waarde van een verloop op de grondwaterstand.
- De waterspanning is nooit negatief, en boven de grondwaterstand altijd nul.

De beginspanningen zijn vergeleken met D-Settlement in 16 sommen uit de GEOLib-testset, met verloop, sprongen en stijghoogten
onder de bovenkant van een laag. Ze zijn gelijk, op het verschil door het rekengrid na.

## 1D of 2D
| | `Model1D` | `Model2D` |
|---|---|---|
| Voor | brede ophoging, één profiel | dwarsprofiel met taluds of stroken |
| Belastingen | `Lift` (grond), `UniformLoad` (kPa) | `FillPolygon` (grond), `StripLoad` en `UniformLoad` (kPa) |
| Spreiding | geen | Buisman |
| Uitkomst | `Result1D` | `Result2D`, met per verticaal een `Result1D` |

```python
from asettlement import FillPolygon, Model2D, StripLoad

cross_section = Model2D(
    profile=model.profile,
    loads=[
        FillPolygon(soil=sand, start=0, points=[(-20, 0), (-14, 3), (14, 3), (20, 0)]),
        StripLoad(start=300, q=10, x1=-3, x2=3),
    ],
    verticals=[0, 14, 20],
)
result_2d = cross_section.calculate(end=10950)

vertical = result_2d.at(x=14)              # Result1D, met dezelfde methoden als hierboven
vertical.settlement_at(10950)              # 0.87 m
```

Voor het hele dwarsprofiel staan `result_2d.x` en `result_2d.results` in dezelfde volgorde.

Alleen grond (`Lift`, `FillPolygon`) verliest gewicht als hij onder water zakt; druk in kPa niet. Slagen mogen verschillende
gewichten hebben. De onderste zakt het eerst onder water: in 1D ligt een latere slag boven op de vorige, in 2D bepaalt de
polygoon de hoogte. Een `FillPolygon` moet op het maaiveld of op een andere ophoging liggen; zweven geeft een fout.

**Onderwaterzakken in 2D.** De teen voelt via de spreiding ook het gewicht van de ophoging ernaast, en die zakt veel dieper
weg. Dat verlies telt mee. Het model rekent daarvoor eerst grove hulpverticalen door op de knikken van de ophoging en van de
grond eronder, en in het midden van elk stuk ertussen (bij brede stukken op 0,75 keer de profieldiepte van de knikken). Uit die zettingen volgt het
gewichtsverlies langs de ophoging, en dat wordt gespreid naar elke gevraagde verticaal. Je eigen `verticals` hebben geen
invloed op elkaar of op de nauwkeurigheid. Ten opzichte van een fijne, herhaalde berekening van hetzelfde model was de grootste
fout 11 mm bij 2,6-3 m zetting (negen vormen); zonder deze stap was dat 87-310 mm.

### Verlopend maaiveld en verlopende lagen
In een `Model2D` mag elk niveau een lijn zijn: maaiveld en lagen met punten (x, niveau), grondwaterstand en stijghoogte met
`HeadAtX`. Tussen de punten is het verloop lineair, erbuiten horizontaal.

```python
clay_layer = Layer(soil=clay, bottom=[(-25, -3.0), (0, -4.0), (25, -3.0)])
wedge = Layer(soil=clay, bottom=[(-25, -7.0), (0, -4.0), (25, -8.0)])    # wigt uit bij x = 0
pleistocene = Layer(bottom=-12.0, soil=Soil(name="pleistocene", gamma_nat=18, gamma_sat=20, RR=0.002, CR=0.006, Ca=1e-5, OCR=1, drained=True))
sloping = SoilProfile(
    ground_level=[(-25, 0.0), (25, -0.8)],
    groundwater_level=[HeadAtX(x=-25, head=-0.5), HeadAtX(x=25, head=-1.0)],
    layers=[clay_layer, wedge, pleistocene],
    heads={wedge: LayerHead(top=[HeadAtX(x=-25, head=-0.5), HeadAtX(x=25, head=-1.0)], bottom=-2.0),
           pleistocene: -2.0},
)
```

- **Lagen** mogen uitwiggen tot dikte nul, maar elkaar niet kruisen.
- **Stijghoogte per laag** hoort bij de boven- en onderkant van de laag, en mag zelf ook over x verlopen. Losse punten over de
  diepte (`HeadAtLevel`) gelden op vaste niveaus en vragen één vaste grondwaterstand.
- **Ophoging** volgt met de onderkant het maaiveld, op 1 cm nauwkeurig. Zet dus ook een punt van de polygoon waar het maaiveld
  eronder knikt.
- **Spreiding** gaat uit van het echte niveau van de onderkant van de ophoging. Een punt dat hoger ligt, krijgt er niets van.
  De uitvoer van D-Settlement (bm3-12, ophoging naast een sloot) wijst op hetzelfde uitgangspunt.
- **Beginspanning** volgt uit de grond recht boven elk punt, zonder spreiding van een bestaand talud.

Getoetst met 1D-sommen per verticaal, een numerieke integratie van de spreiding, en Tutorial-2c van D-Settlement met alleen
eigen invoer: onder de ophoging 0,1 % verschil in eindzetting. Het maaiveld verloopt daar maar 7 cm; de zetting bij een steil
talud is niet met D-Settlement vergeleken.

**Beperkingen van 2D.** Elke verticaal rekent met de grond ter plaatse; water stroomt alleen verticaal.
- Het verlies van de droge toplaag (niet de ophoging) volgt alleen uit de zetting van de eigen verticaal.
- Buisman geeft naast de ophoging minder spanning dan Boussinesq: houd daar rekening mee bij belendingen.

**Opbarsten.** Wordt de wateroverspanning ergens zo groot als de totale spanning, dan is er geen korrelspanning meer over en
bestaat er geen evenwicht. De berekening stopt dan met een fout die dag, niveau en grondsoort noemt (grens: σ' < 0,1 % van
σ'0). Dit gebeurt vooral bij de teen, met een dichte laag op een doorlatende die zijn water niet kwijt kan. Het model kent
alleen verticale stroming; water dat in werkelijkheid opzij wegloopt, blijft hier zitten.

## JSON en REST
Alle invoer en uitvoer zijn Pydantic-modellen, dus ze passen direct achter een REST-API:

```python
from fastapi import FastAPI
from asettlement import Model1D, Result1D

app = FastAPI()

@app.post("/settlement")
def settlement(model: Model1D, end: float) -> Result1D:
    return model.calculate(end)
```

Zonder server werkt `model.model_dump_json()` en `Model1D.model_validate_json(tekst)`. "Blijft liggen" is in Python
`math.inf` en in JSON de tekst `"Infinity"`; weglaten mag ook. Elke belasting heeft in JSON een `type`: `lift`, `uniform`,
`polygon` of `strip`.

## Aannames
- Druk en samendrukking zijn positief.
- Lineaire rek.
- Consolidatie met `cv` (m²/s) en voor drains `ch`. Intern volgt daaruit
  k0 = cv·γw·CR/(ln10·σp)·OCR^(RR/CR) en k = k0·10^(-ε/CR). Voorbij de grensspanning is cv dan constant;
  daaronder is hij een factor CR/RR hoger, en kruiprek verlaagt hem iets.
- `drained=True` houdt u in een laag op 0. Gebruik dit alleen voor zand dat tot buiten de ophoging doorloopt.
- Water is onsamendrukbaar: de term n/Kw uit D-Settlement is weggelaten.
- Onderwaterzakken geldt voor de droge toplaag van de grond én voor de ophoging, zoals in D-Settlement.
- Zetting van het hele grondprofiel bepaalt hoever de ophoging zakt; de grondwaterstand is constant.
- De stijghoogte bepaalt alleen de waterspanning op t=0. Consolidatie en drains voeren de wateroverspanning af tot die
  waterspanning, en dus niet tot het freatisch vlak.
- Op t=0 is de grond in evenwicht met het eigen gewicht; OCR/POP legt de grensspanning
  op de isotache van t0, standaard 1 dag (kruipsnelheid Cα/(ln10·t0)).
- Met OCR=1 kruipt de grond op t=0 dus al snel, ook zonder belasting.

## Grid en tijdstappen
Beide kiest het model zelf. Cellen zijn 0,05 m aan elke laagrand (en bij een knik in de stijghoogte) en groeien naar het
midden van de laag met een factor 1,5 tot hooguit 1 m. Afwijken kan met `Settings(cell_size=..., max_cell_size=...)`, of per
laag met `Layer(cell_size=...)`. In 40 willekeurige profielen (tot 4 lagen van 1-8 m) scheelde de zetting hooguit 3 mm met een
veel fijner grid; in een enkele kleilaag van 6 m was het 4 mm. Lezen tussen twee opgeslagen dagen gaf hooguit 3 mm en 0,3 kPa
verschil met een som die precies op die dag eindigt; meestal minder dan 0,1 mm.

Eén hele stap tegenover twee halve geeft de foutschatting; dt past zich aan zodat die
onder `Settings.tolerance` blijft (gemiddeld over de diepte). Na elke belastingstap begint dt bij `Settings.first_step`.
Wil je de wateroverspanning in de eerste minuten na een stap zien, kies dan een kleinere
`first_step` (bijvoorbeeld 1e-5) en `tolerance`.

## GEOLib
Met `pip install "a-settlement[geolib]"` kun je een `DSettlementModel` direct doorrekenen, ook op Linux:

```python
from geolib.models import DSettlementModel
from asettlement.geolib_adapter import calculate_dsettlement

dm = DSettlementModel()
dm.parse(Path("som.sli"))              # of opbouwen met add_soil, add_layer, ...
result = calculate_dsettlement(dm)     # Result2D, dus result.at(x=...)
```

`convert_dsettlement(dm)` geeft in plaats daarvan onze eigen invoer: een `Model2D` per verticaal, omdat drains onder een deel van
het dwarsprofiel kunnen liggen. De adapter vertaalt alleen;
model en GEOLib veranderen niet. Wat onze kern niet kan, geeft een `NotSupported`-fout met de reden. Er is één uitzondering:
een ontgraving, dus een bovenkant van de ophoging onder maaiveld, telt nu zonder melding als nul. Let bij zelf opgebouwde
modellen op twee GEOLib-standaarden:
- `stress_distribution_loads` staat op SIMULATE en wordt geweigerd; zet hem op NONE.
- `precon_pressure_within_layer` staat op constant en geeft een waarschuwing: bij ons loopt σp met de diepte mee.

**Exporteren.** Andersom maakt `to_dsettlement` van een eigen model een `DSettlementModel`, en daarmee een `.sli`-bestand:

```python
dm = model.to_dsettlement(end=10950)   # Model1D of Model2D
dm.serialize(Path("ophoging.sli"))
```

- **1D** wordt een zeer brede ophoging in 2D met één verticaal; de spreiding scheelt dan minder dan 0,001 %. De echte
  1D-vorm van D-Settlement kan niet: die kent alleen druk, geen ophoging van grond, en GEOLib schrijft de 1D-laagopbouw niet weg.
- **2D**: geef genoeg `verticals`, in elk geval op de knikken van de ophoging. D-Settlement haalt het onderwaterzakken daaruit
  (zie punt 5 bij de benchmark); ons model heeft ze daar niet voor nodig.
- **Druk in kPa** wordt een heel dunne, zware laag van 1000 kN/m³. Verwijderen gaat met een even grote negatieve druk.
- **Niet mogelijk** en dus een `NotSupported`-fout: `duration`, delen van dagen, versmering of beperkte afvoer van drains,
  een dichte bovenkant, verschillende `t0`, en ophogingen die niet op het maaiveld of de vorige slag liggen.
- **Verlopende lagen** gaan mee, met hun stijghoogten. Een strooklast op een hellend maaiveld, `HeadAtLevel` in
  verlopende lagen en drains bij een verlopende grondwaterstand kunnen niet.
- **Stijghoogten** gaan mee per laag. Zit er midden in een laag een knik, dan wordt de laag daar gesplitst.
- Niveaus, stijghoogten en drainmaten gaan in hele millimeters; bij afronden volgt een waarschuwing.

Getoetst door te exporteren en weer in te lezen: dat geeft dezelfde zetting op 0,1 mm, en bij verlopende lagen
op 0,5 mm. De bestanden zijn nog niet in
D-Settlement zelf geopend.

Controle van het inlezen: van de 209 sommen in de GEOLib-testset geven alle 11 ondersteunde (23 verticalen) via GEOLib dezelfde
uitkomst als zonder, en worden de andere 198 om dezelfde reden geweigerd.

## Benchmark tegen D-Settlement
Acht sommen uit GEOLib (D-Settlement 23.2; Darcy, NEN-Bjerrum, lineaire rek) zijn vastgelegd in
`tests/test_dsettlement.py`. Verschil in % van de eindzetting:

| Som | Eind | Grootste verschil onderweg |
|---|---|---|
| bm3-3f, g, h (rekmodel) | 0,1-0,2 | 0,1-0,2 |
| bm3-3e (rekmodel) | 0,8 | 1,9 |
| bm4-8c (consolidatie) | 0,0 | 3,9 |
| Tutorial-1a, b, e (vier lagen) | 0,0-0,1 | 3,5-4,6 |
| Tutorial-2c, d (drains; niet in de test), onder de ophoging | 0,0-0,1 | 6,6-6,9 |
| idem, 25 m buiten de teen (zetting 0,1 m) | 1,7-3,5 | 2,8-4,0 |
| idem, op de teen (D-Settlement 0,45-0,52 m, zie punt 5) | 26-39 | 26-39 |

Verklaring van de verschillen:

1. **Bergingsterm.** Bewust niet overgenomen, want de waterbalans sluit dan niet:

       deze kern:      RR/(ln10·σ') · (σ̇ - u̇) + ε̇_kruip = Q(u)
       D-Settlement:   RR/(ln10·σp) · (σ̇ - u̇) + ε̇_kruip = Q(u)      rek zelf wel met RR·log(σ')

   met σp de initiële grensspanning en Q(u) de uitstroming. Boven σp loopt D-Settlement
   achter (Tutorial-2), eronder voor (Tutorial-1). De eindzetting verandert nauwelijks. Afgeleid uit
   de `.sld`-uitvoer, niet uit broncode: een nabouw met σp volgt Tutorial-2c op 0,3 %, bm4-8c op
   0,8 % en Tutorial-1 op 0,9-1,2 % na dag 1.
2. **Ons grid.** De vergelijking gebruikt het standaardgrid (0,05-1 m, fijner bij dunne proefmonsters); dat kost in
   Tutorial-1 ongeveer 2 mm (0,5 %) ten opzichte van cellen van 0,01-0,1 m.
3. **Tijdstappen van D-Settlement.** De eerste stap is 0,1 dag; dat geeft tot 16-20 mm op dag 1 in Tutorial-1.
4. **Kolommen.** D-Settlement knipt een ophoging in kolommen met constante hoogte, wij rekenen met de echte
   vorm. Een nabouw met dezelfde kolommen volgt bm3-13b en bm1-7 t/m 1-9 op 0,0001 kPa; het verschil met de
   echte vorm is 0,3 kPa van 72 bij kolommen van 0,5 m, en 1,3 kPa bij de teen in Tutorial-2 (kolommen van 1 m).
5. **Onderwaterzakken bij de teen.** D-Settlement lijkt de zetting lineair te interpoleren tussen de opgegeven verticalen.
   In Tutorial-2 ligt er 35 m tussen teen en kruin, waardoor het gewichtsverlies boven het talud te klein is. Een nabouw
   daarvan volgt hun belasting op de teen op 0,1-0,2 kPa, en geeft 460 mm waar D-Settlement 518 mm geeft; de rest zit in de
   bovenste meter, waar de korrelspanning maar 2-3 kPa is. Dezelfde nabouw met een fijne zettingslijn geeft 351 mm, en onze
   kern 315 mm. Dit is afgeleid uit de uitvoer en niet met D-Settlement zelf nagerekend.

bm3-8f (20 % verschil) is geen bruikbare referentie: D-Settlement heeft daar één binnenpunt over de
hoogte en geeft een negatieve korrelspanning en een terugspringende zetting.

## Ontwikkelen
    pip install ziglang numpy pydantic scipy pytest matplotlib d-geolib
    python build.py
    python -m pytest

Getest met Zig 0.17.1. `ziglang` levert de compiler; een aparte installatie is niet nodig. Voor Windows, macOS en Linux
(x86-64 en ARM) zijn er kant-en-klare wheels; op andere platformen compileert pip de kern zelf.

Uitbrengen: verhoog `__version__` in `asettlement/__init__.py`, vul `CHANGELOG.md` aan, leg alles vast in git en
draai `python publish.py` (eerst met `--dry-run`). Dat bouwt alle wheels, test die voor je eigen computer en publiceert op PyPI.

| Bestand | Inhoud |
|---|---|
| `src/solver.zig` | De oplosser. Begin met lezen bij `nenBjerrum` en `stap`. |
| `asettlement/_soil.py`, `_models.py`, `_result.py` | De publieke invoer en uitvoer |
| `asettlement/_loads.py` | Belasting per cel en de spreiding volgens Buisman |
| `asettlement/_submerging.py` | Gewichtsverlies van de ophoging ernaast (2D) |
| `asettlement/_plots.py` | De twee standaardgrafieken |
| `asettlement/_core.py` | Grid, beginspanningen en koppeling met Zig |
| `asettlement/geolib_adapter.py`, `_sli.py`, `_export.py` | GEOLib-adapter: D-Settlement-invoer lezen en maken |
| `examples/` | Voorbeelden in 1D en 2D, en een meting van de rekentijd |
| `dsettlement.py` | Vergelijkt met de D-Settlement-resultaten uit de GEOLib-repository van Deltares |
| `tests/` | Analytische oplossingen, Buisman, D-Settlement, GEOLib en de API |

Wat er nog komt, en wat bewust niet, staat in de [roadmap](https://github.com/tlaumen/a-settlement/blob/main/ROADMAP.md).

## Auteurs
- Claude Opus 5.6
- Tom Laumen - ARI.engineer

## Licentie
Copyright (C) 2026 Tom Laumen - ARI.engineer. Vrije software onder de GNU Affero General Public License,
versie 3 of later (AGPL-3.0-or-later); zie `LICENSE`. Zonder enige garantie: controleer uitkomsten zelf voordat
je er een ontwerp op baseert.

De bestanden in `tests/dsettlement_data` zijn van Deltares en vallen onder de MIT-licentie in die map.

A-Settlement is geen product van Deltares en is er niet aan verbonden. D-Settlement en GEOLib zijn van
Deltares; ze worden hier alleen genoemd om resultaten te vergelijken en invoer in te lezen.
