# Goat Island land-cover model

The selected Random Forest uses 87 predictors and maps the 557.3-acre study area on a 2 m grid. Predictors include NAIP imagery and texture, seasonal Sentinel-2 indices and bands, terrain, SSURGO attributes, distance to persistent surface water, and annual satellite embeddings. Several inputs have coarser native resolution.

| Stage | Samples | Overall agreement | Macro F1 |
|---|---:|---:|---:|
| Training (Texas NLCD and Chesapeake labels) | 5,711 | | |
| Geographic validation (Chesapeake) | 1,143 | 65.6% | 0.60 |
| Held-out geographic test (Chesapeake) | 2,157 | 67.7% | 0.61 |

Evaluation uses eight classes and measures agreement with mapped reference labels. The seven-class presentation map combines woody and emergent herbaceous wetlands. Local NLCD comparisons describe mapped-label agreement at Goat Island.

- [2022 land-cover map](figures/land_cover_2022_7class.png), [GIS raster](land_cover_2022_7class_2m.tif), and [class areas](class_areas_7class.csv)
- [2018, 2020, and 2022 comparison](temporal_2018_2022/land_cover_comparison.png) and [class transitions](temporal_2018_2022/class_transitions.csv)
- [Model selection](selection.json), [prediction provenance](prediction_manifest.json), and [evaluation reports](evaluation_reports/)
- [Notebook 08](../../notebooks/08_ML_Land_Cover_Refinement.ipynb)
