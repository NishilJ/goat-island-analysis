# V2 land-cover refinement

- **Final seven-class outputs**: [map](land_cover_2022_7class.png), [acreage](class_areas_7class.csv), and [GIS raster](land_cover_2022_7class_2m.tif). Wetlands combines codes 90 and 95.
- **Eight-class source**: [raster](land_cover_2022_2m.tif), [acreage](class_areas.csv), and [original vs. V2 figure](figures/goat_original_vs_refined.png).
- **Selected model**: [frozen selection](selection.json) and `models/`. Notebook 08 is the analysis entry point.
- **Evaluation**: [development comparison](development_model_comparison.csv), [fresh-test summary](fresh_test_metrics.csv), [confirmation results](confirmation_test/), and detailed class reports in [evaluation_reports](evaluation_reports/).
- **Local checks**: [NLCD agreement](goat_nlcd_agreement/) and [local reference review](local_reference_review/).
- **Experiments**: [added training, seven-class retraining, soil predictors, and other diagnostics](experiments/).
- **Boundary**: the V2 map now covers eight parcels (557.3 acres). See [prediction manifest](prediction_manifest.json).

## Run details

Land-cover refinement — completed automated run

Completed automated refinement

Selected candidate: soils_water_embeddings_87; development macro F1 0.600. Selection was frozen before evaluating the new geographic test.

Fresh mapped-reference test (2,157 common-valid cells): refined RF F1 0.607; original RF 0.299; native 2021 NLCD 0.451. These scores apply to these geographic windows and this stratified pure-cell sample, not field truth or Goat Island accuracy.

Additional post-correction confirmation (2,291 cells): refined RF F1 0.652; original RF 0.304; native NLCD 0.519. No further model fitting or selection used these confirmation labels.

The 2022 V2 prediction covers all eight parcels (557.3 acres) and has 563,835 valid 2 m cells. The existing blind local review sample was drawn on the earlier footprint.


| Method | Fresh-test macro F1 | Sample agreement |
|---|---:|---:|
| Selected refinement | 0.607 | 67.7% |
| Original RF | 0.299 | 36.3% |
| Native 2021 NLCD | 0.451 | 54.1% |

Final confirmation comparison, after the documented CSV-category correction, on 2,291 further cells: selected refinement F1 0.652 and agreement 64.8%; original RF F1 0.304; native NLCD F1 0.519. All methods use the same cells. The original two-window scores above are retained as a geographic diagnostic; confirmation_test/ holds the later frozen-model check. Both use the same counties and mapped reference product; neither is independent local Texas field validation.

Training: 3,447 original Texas NLCD weak-reference points plus 2,264 fine-reference points from Prince George's south and Blackwater. Source weights 0.5 and 1 respectively. Development: 1,143 previously examined Prince George's north points. Fresh test: two predeclared, nonoverlapping spatial windows in the same Maryland counties, 2,157 requested fine-reference points. Same-counties spatial transfer is narrower evidence than a new-state test. Local Texas validation remains a separate human-review task.

Soils: the existing WSS archive covers all seven parcels and about 79% of the buffered study area. Prepared GeoPackage and map-unit acreage tables are in soils/. Matching official SDA point attributes were retrieved for all sample roles. Soil IDs never enter the models. Missing values and ambiguous map-unit intersections are recorded and imputed explicitly. Current SDA attributes are used at prediction time; original WSS attributes remain as provenance.

Predictors: original 18; plus hydric percentage, ponding percentage, drainage class, soil flooding frequency and distance to mapped persistent water (23 raw); plus 64 date-matched annual embedding axes (87 raw). Categorical encoding and missing-value indicators expand the fitted input dimension. Distance is a 30 m JRC open-water proximity proxy capped at 3 km, not channel-connected HAND, flood depth, or wetland status. Embeddings have 10 m information and include NLCD in pretraining. Nearest-neighbor coarse-layer alignment does not create 2 m information.

Selection: development macro F1 only; tie within 0.001 favors fewer raw features. Model settings and source weights fixed in experiment_contract.json. selection.json freezes the chosen artifact and hashes before fresh-test evaluation. Historical NLCD holdout is diagnostic only. Same raw predictor population is used for candidate comparisons, and coverage exclusions are in sample_coverage.csv. No fresh-test tuning is performed.

Fine references use the declared Chesapeake crosswalk, exclude ambiguous use/cover categories, and require four native 1 m labels mapping to one model class within each 2 m cell. Spatial sampling is at most one point per 30 m block/site. Metrics are conditional on the stratified/spaced sample and pure-cell selection, not area-weighted accuracy; spatial autocorrelation and reference error remain. Input data and ancillary sources can be shared with the mapped reference. No field verification is implied.

Products: land_cover_2022_2m.tif; model_confidence_2m.tif (uncalibrated); disagreement_with_original_2m.tif; class_areas.csv; soils/hydric_map_unit_pct_2m.tif; per-class reports and confusion matrices; development/fresh-test metrics; PNG figures; cached request receipts and experiment/model hashes. Outputs remain separate from all original ML and environmental-constraints products.

Local reference review: local_reference_review/review_labels.csv, review_points.geojson, and 14 blind PNG sheets for 280 cells. Class fields are blank. Visible cover and wetland status should be reviewed separately with independent, date-appropriate evidence; unresolved labels remain blank. Recorded use of soils/NWI cannot be presented as independent verification of those same predictor inputs. The hidden design table provides inclusion probabilities for later area-weighted analysis if reference completion permits. No independent local score has been calculated.

Repeat the staged steps in notebooks/08_ML_Land_Cover_Refinement.ipynb. Cached downloads are reused. The original model and constraints manifest hashes are checked by verification.json. Do not retune this experiment against the fresh-test results; a changed training design needs a separate experiment and new final reference areas.

## Goat Island agreement with same-year NLCD

On 2,498 native 30 m NLCD cells with at least 50% parcel overlap, V2 had **63.9% mapped agreement** and **0.285 macro F1**. The original RF had 50.7% agreement and 0.267 macro F1. These scores measure agreement with the 2022 NLCD map. Independent field validation is still pending.
