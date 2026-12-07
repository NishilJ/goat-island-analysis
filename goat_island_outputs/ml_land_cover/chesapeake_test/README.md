Chesapeake external test, completed December 2, 2026

The frozen model achieved **0.262 macro F1 and 30.0% sample agreement across 3,407 reference cells**. The stricter semantic subset achieved **0.274 macro F1 and 31.6% agreement across 3,108 cells**. All requested samples had valid predictor values. These results show weak transfer to the selected Chesapeake sites; the earlier 0.809 NLCD-holdout F1 does not establish fine-resolution external accuracy.

| Class | Samples | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Open Water | 450 | 0.892 | 0.587 | 0.708 |
| Developed | 450 | 0.218 | 0.167 | 0.189 |
| Barren Land (Rock/Sand/Clay) | 314 | 0.000 | 0.000 | 0.000 |
| Non-wetland forest | 450 | 0.241 | 0.587 | 0.342 |
| Low vegetation | 450 | 0.160 | 0.027 | 0.046 |
| Agriculture | 393 | 0.361 | 0.366 | 0.364 |
| Woody Wetlands | 450 | 0.268 | 0.498 | 0.349 |
| Emergent Herbaceous Wetlands | 450 | 0.110 | 0.089 | 0.098 |

Forest versus woody-wetland confusion remains substantial: 176/450 reference forest samples were predicted as woody wetland, and 195/450 reference woody-wetland samples were predicted as forest. No sampled cell was predicted as Barren. Low vegetation and herbaceous wetlands also performed poorly. Water was the strongest class by F1.

The same frozen model exactly reproduced its earlier 0.809373 macro F1 across 3,670 NLCD holdout samples. Every Chesapeake sample was checked against its four exact native 1 m labels; all feature rows have the correct ordered 18 inputs and valid values. The original model file is unchanged. These checks found no label-alignment or model-loading mismatch. They do not identify one cause for the poor transfer.

Potential contributors include regional and year differences in vegetation and image appearance, coarse weak training labels versus fine reference labels, and remaining class-definition differences. Predictor distributions differ: see `predictor_distribution_comparison.csv`. This is descriptive evidence, not a causal attribution. Test imagery was acquired June 17 or June 23, 2021, matching the county reference year. No retraining, feature selection, or tuning used these test results.

Method: 2024 Edition detailed 56-class Chesapeake reference; 2021 labels and imagery for Prince George's and Dorchester counties; three predeclared geographic windows outside all prior training/selection rectangles. Selected categories map to the model's eight classes; ambiguous cover/use categories are excluded. Four native 1 m pixels must all map to the same class to make one eligible 2 m cell. Class-stratified random candidate draws retain at most one sample per 30 m block/site, targeting 150/class/site. Barren had 14 samples at Blackwater and agriculture had 93 at the northern Prince George's site because fewer blocks were available.

Reference coverage across the fixed windows: 26,072,062 total 2 m cells; 22,264,058 pure eligible cells; 762,057 mixed mapped cells excluded; 3,045,947 ambiguous or missing reference cells excluded. Purity is within a cell, not a buffer from all nearby edges. Native reference ESRI:102039 is identical to EPSG:5070; no reference resampling was used. Terrain processing uses a 10 m EPSG:5070 grid with the same 1 km relative-elevation method; sampling uses the aligned 2 m reference grid.

Interpretation: external **map agreement**, not field truth, Goat Island accuracy, or area-weighted landscape accuracy. Pooled precision, F1, and agreement depend on this stratified sample mix. The reference also uses NAIP and ancillary sources and has its own errors. Spatial spacing does not remove autocorrelation. Fine output spacing does not make Sentinel-2 or terrain measurements 2 m. The point figure shows tested locations, not a continuous prediction map.

Repeat only this test by running the self-contained "Chesapeake external test (frozen model)" section at the bottom of `notebooks/07_ML_Land_Cover.ipynb` in a fresh kernel. No training cells are needed. Earth Engine access is required; downloads go directly to the local folder. Reference files and predictor batches are cached. The saved frozen model is protected by SHA-256 checks.

Main outputs: `test_metrics.csv`, `all_samples_class_report.csv`, `all_samples_confusion_matrix.csv`, `confusion_matrix.png`, `reference_vs_prediction.png`, `predictions.csv`. Audit files include crosswalk, reference coverage and population counts, exact sample coordinates and all four source codes, predictor coverage, scene IDs, test manifest, and verification receipt.

Sources:
- [Official 2024 Edition release, DOI 10.5066/P14BEBRC](https://www.sciencebase.gov/catalog/item/66d099c9d34e98e8a924e574) (CC0 1.0; original metadata cached in `reference/release_catalog.json`).
- [User Guide](https://cicwebresources.blob.core.windows.net/docs/ScienceBase_UserGuide_2024ed%20.pdf), class values p.68 and county dates p.72.
- [Project/data viewer](https://www.chesapeakeconservancy.org/projects/cbp-land-use-land-cover-data-project).
