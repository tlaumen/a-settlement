# Roadmap

A-Settlement is vooral een rekenkern: grondopbouw en belasting erin, zetting en spanningen eruit. De volgorde hieronder is de
volgorde van belang; er horen geen data bij. Per punt staat of `src/solver.zig` moet veranderen.

## Gepland

1. ✅ **Export naar GEOLib.** Klaar in 0.3.0: `model.to_dsettlement(end)` maakt van een `Model1D` of `Model2D` een
   `DSettlementModel`, en dus een `.sli`-bestand.
2. ✅ **Stijghoogte per laag.** Klaar in 0.4.0: `SoilProfile(heads=...)`, per laag of met losse punten over de diepte.
3. ✅ **Verlopend maaiveld en verlopende lagen.** Klaar in 0.4.0: maaiveld, lagen, grondwaterstand en stijghoogte per
   laag mogen over x verlopen.
4. **Natuurlijke rek.** Van belang bij grote rek, zoals in veen. *Rekenkern: ja.*
5. **Ontgraven.** Een deel van het profiel weghalen, met een nieuw maaiveld en een nieuwe bovenrand voor de consolidatie. Een
   negatieve belasting is geen vervanging: de grond blijft dan in het model en verliest bovenin alle korrelspanning. De
   GEOLib-import telt een bovenkant van de ophoging onder maaiveld nu als nul. *Rekenkern: waarschijnlijk.*
6. **Eenvoudiger invoer.** *Rekenkern: waarschijnlijk niet.*
   - gedraineerd zand zonder samendrukkingsparameters is onsamendrukbaar;
   - `verticals` standaard op de knikken en in het midden van de ophoging;
   - `end` standaard 10.950 dagen (30 jaar);
   - minder velden in `Settings`, en geen `cell_size` per laag.
7. **Slecht doorlatende bovengrens.** `SoilProfile(top_drained=...)` kent nu alleen volledig open of volledig dicht. Daartussen
   komt een weerstand, op te geven als dikte en doorlatendheid k van de afdekkende laag. *Rekenkern: ja, klein.*
8. **Vacuümconsolidatie.** Drains met onderdruk. *Rekenkern: ja.*

## Voor versie 1.0
- De GEOLib-export openen en doorrekenen in D-Settlement zelf.
- Toetsing aan een gemeten praktijkgeval. Tot nu toe is alleen getoetst aan analytische oplossingen en D-Settlement.

## Niet gepland
- Ophogen tot een eindniveau, een fit op zakbaakmetingen en bandbreedtes. Dat kan buiten de rekenkern, met herhaalde sommen.
- Een grondwaterstand die in de tijd verandert.
- Koppejan, Terzaghi-consolidatie en spanningsspreiding volgens Boussinesq: er is bewust één model.
- Horizontale vervormingen en zandwanden.
