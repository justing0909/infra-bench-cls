# SatlasPretrain co-location audit (R2#3)

Full SatlasPretrain static labels (S3 satlas-dataset-v1-labels-static.tar), run 2026-12-13.

Of the 3,346 InfraBench assets in the four classes SatlasPretrain supervised on
Sentinel-2, **1,906 (57.0%)** lie within 500 m of a same-category
SatlasPretrain static label (distance from the asset point to the label polygon).

## Headline: share matched within 500 m, strict 1:1 mapping

| | all | train | val | test |
|---|---|---|---|---|
| energy.generation.power_plant | 22.8% | 24.3% | 14.7% | 27.1% |
| energy.generation.solar_farm | 28.1% | 26.2% | 29.7% | 34.7% |
| transport.airport | 87.9% | 86.9% | 93.0% | 86.4% |
| water.wastewater.plant | 64.6% | 63.8% | 67.1% | 64.9% |

| | assets | matched | in Satlas-annotated tiles | share of those matched |
|---|---|---|---|---|
| energy.generation.power_plant | 545 | 124 | 511 | 24.3% |
| energy.generation.solar_farm | 631 | 177 | 551 | 32.1% |
| transport.airport | 871 | 766 | 857 | 89.4% |
| water.wastewater.plant | 1,299 | 839 | 1,252 | 67.0% |

## Sensitivity (all splits)

| | 250m | 500m | 1000m | tile600m |
|---|---|---|---|---|
| energy.generation.power_plant | 22.0% | 22.8% | 22.9% | 22.4% |
| energy.generation.solar_farm | 27.9% | 28.1% | 29.3% | 27.9% |
| transport.airport | 87.9% | 87.9% | 87.9% | 87.9% |
| water.wastewater.plant | 64.4% | 64.6% | 65.3% | 64.4% |

Cross mapping at 500 m (solar farms and power plants may match either
`solar_farm` or `power_plant`): energy.generation.power_plant 23.7%, energy.generation.solar_farm 28.2%.

## Caveats

- SatlasPretrain's labels were built from OSM around 2022-23. Assets added to OSM
  later cannot match, so the share is a lower bound on overlap with today's OSM
  but the right measure of what the pretrained model could have seen.
- Satlas labels a category only in tiles where it is annotated ("valid" tiles);
  an asset in a tile not annotated for its category cannot match. The
  `share_of_annotated` column restricts the denominator to annotated tiles.
- SatlasPretrain's labels carry no OSM ids, so co-location stands in for OSM
  identity. Both sources are OSM-derived, so a same-category label within
  500 m is almost always the same object, but a neighbouring facility of the
  same type can also match.
- A co-located label shows the object was in Satlas's label set; it was used for
  pretraining only if its tile is in Satlas's low-res train split
  (`n_matched_in_satlas_train_tiles` in `summary.csv`).
