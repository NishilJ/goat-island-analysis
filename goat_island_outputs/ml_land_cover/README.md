# Experimental ML land cover outputs

The companion notebook is notebooks/07_ML_Land_Cover.ipynb.

Status at creation: notebook schema and Python syntax validated; live data preflight could not run because Earth Engine requires account authentication. No training samples, fitted model, evaluation results, or predictions have been generated.

Run cells sequentially. The authentication cell opens the standard Earth Engine sign-in flow if needed. Initial settings use 2022 imagery and regional pilot boxes; actual coverage and sample counts are checked at runtime. Soil features require prepared SSURGO polygons. Set NWI_PATH for an optional external comparison.

Expected products include samples CSV/GeoJSON, sampling audit, class reports and confusion matrices, model-comparison CSV, selected model, predictor raster, classified raster, uncalibrated confidence raster, acreage/coverage tables, PNG maps, optional NWI comparison, and provenance manifest. Source download/export operations need internet and can take time.

Predictions are experimental NLCD-trained outputs, not field-verified wetland delineations or independently established 2 m accuracy. Existing environmental constraints are unchanged.

Latest completed update: forest-balanced confidence-80 run with 481 forest and 480 woody-wetland training samples. Full model, tables, rasters and maps regenerated. Holdout records verified unchanged; see forest_balance_comparison.json for the controlled comparison.

Latest completed run: eight broad categories, 3,447 training and 3,670 geographic holdout samples, confidence >=80. Added samples support barren land, emergent wetlands, shrub cover and evergreen forest. All eight categories have both training and holdout support. Source codes 21, 22 and 43 remain unsupported by the strict confidence filter; see source_class_counts.csv. This class scheme and evaluation set differ from prior runs. Macro F1 is 0.809; emergent herbaceous wetlands remain weak (F1 0.462). Original environment constraints outputs are unchanged.

forest_balance_comparison.json and sampling_check/ are historical experiments from before the eight-category scheme; they do not describe the latest model.
