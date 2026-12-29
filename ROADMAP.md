# Roadmap

A-Settlement is vooral een rekenkern: grondopbouw en belasting erin, zetting en spanningen eruit. De volgorde hieronder is de
volgorde van belang; er horen geen data bij. Per punt staat of `src/solver.zig` moet veranderen.

## Gepland

1. ✅ **Export naar GEOLib.** Klaar in 0.3.0: `model.to_dsettlement(end)` maakt van een `Model1D` of `Model2D` een
   `DSettlementModel`, en dus een `.sli`-bestand.
2. **Varierende waterstand over breedte model**
3. **Stijghoogte per laag.** Bijvoorbeeld een diep zandpakket met een andere stijghoogte dan het freatisch vlak. De
   GEOLib-import kan dit al, de eigen invoer nog niet. *Rekenkern: waarschijnlijk niet.*
4. **Natuurlijke rek.** Van belang bij grote rek, zoals in veen. *Rekenkern: ja.*
5. **Verlopende lagen.** Laaggrenzen die over het dwarsprofiel van `Model2D` variëren. *Rekenkern: nee.*
6. **Eenvoudiger invoer.** *Rekenkern: waarschijnlijk niet.*
   - gedraineerd zand zonder samendrukkingsparameters is onsamendrukbaar;
   - `verticals` standaard op de knikken en in het midden van de ophoging;
   - `end` standaard 10.950 dagen (30 jaar);
   - minder velden in `Settings`, en geen `cell_size` per laag.
7. **Slecht doorlatende bovengrens.** `SoilProfile(top_drained=...)` kent nu alleen volledig open of volledig dicht. Daartussen
   komt een weerstand, op te geven als dikte en doorlatendheid k van de afdekkende laag. *Rekenkern: ja, klein.*
8. **Vacuümconsolidatie.** Drains met onderdruk. *Rekenkern: ja.*
