# Changelog

Versienummers volgen [Semantic Versioning](https://semver.org). Zolang de versie met 0 begint, kan de API nog veranderen.

## 0.1.0

Eerste versie.

- Rekenkern in Zig: NEN-Bjerrum (isotachen, lineaire rek), Darcy-consolidatie met `cv`, Hansbo-drains en gedraineerde lagen.
- `Model1D` voor brede ophogingen en `Model2D` voor dwarsprofielen, met spanningsspreiding volgens Buisman.
- Onderwaterzakken van de ophoging en de droge toplaag. In 2D telt het gewichtsverlies van de ophoging ernaast mee, en
  ophogingen mogen verschillende gewichten hebben.
- Resultaten: zetting, restzetting en aanpassingspercentage per laag, en de spanningen en rek per diepte.
- Twee standaardgrafieken: zetting met ophoogschema en belasting tegen de tijd, en rek en spanningen over de diepte.
- Invoer en uitvoer als Pydantic-modellen, dus direct als JSON te gebruiken.
- Een duidelijke foutmelding als de grond opbarst.
- Adapter voor `DSettlementModel` uit GEOLib.
