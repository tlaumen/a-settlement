# Changelog

Versienummers volgen [Semantic Versioning](https://semver.org). Zolang de versie met 0 begint, kan de API nog veranderen.

## 0.3.0

- **Nieuw:** `to_dsettlement(end)` maakt van een `Model1D` of `Model2D` een `DSettlementModel` van GEOLib, en
  daarmee een `.sli`-bestand voor D-Settlement.
- De GEOLib-import leest dunne, zware trapeziumlasten met rechte randen nu als `StripLoad`, ook met onderwaterzakken.

## 0.2.0

- **Gewijzigd:** `calculate(end=...)` vervangt `calculate(times)`. Alle uitkomsten, ook over de diepte, worden op automatisch
  gekozen dagen bewaard. `settlement_at`, `residual_settlement`, `degree_of_consolidation` en `plot_depth` werken nu voor elke
  dag, met lineaire interpolatie.
- **Gewijzigd:** `result.history` is vervallen; `fill_height` en `surface_load` staan direct op het resultaat. `load` heet nu
  `bottom_load`.
- **Gewijzigd:** het standaardgrid heeft cellen van 0,05 m aan de laagranden tot 1 m in het midden, in plaats van overal 0,1 m.
  Zettingen kunnen daardoor enkele millimeters verschillen van 0.1.0.
- **Gewijzigd:** `calculate_dsettlement(model, end=None)`, met standaard het einde van de consolidatie uit het model.
- **Opgelost:** de zettingslijn in `plot_settlement` was tot 15 mm te grof vlak na de start van de drains.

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
