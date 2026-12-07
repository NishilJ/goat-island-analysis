Land-cover refinement — completed automated run

Completed automated refinement

Selected candidate: soils_water_embeddings_87; development macro F1 0.600. Selection was frozen before evaluating the new geographic test.

Fresh mapped-reference test (2,157 common-valid cells): refined RF F1 0.607; original RF 0.299; native 2021 NLCD 0.451. These scores apply to these geographic windows and this stratified pure-cell sample, not field truth or Goat Island accuracy.

Additional post-correction confirmation (2,291 cells): refined RF F1 0.652; original RF 0.304; native NLCD 0.519. No further model fitting or selection used these confirmation labels.

The 2022 Goat Island prediction has 492,305 valid 2 m cells. The independent local reference package has 280 blank review records; local accuracy remains pending reference review. Original model and environmental-constraints outputs are preserved.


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

Using 2022 NLCD and our eight-class crosswalk, the refined map has **68.1% native-scale agreement** and **0.269 macro F1**, versus 54.4% and 0.242 for the original RF. This compares majority-aggregated predictions on 2,181 native 30 m NLCD cells with at least 50% exact parcel overlap.

The 2 m grid area-agreement values are 67.4% refined versus 53.6% original. These repeat coarse reference labels; they are not hundreds of thousands of independent 2 m validation observations.

The overall improvement is dominated by woody wetlands. Against NLCD, refined non-wetland forest recall is only **6.3%**, while woody-wetland recall is **99.4%**. Forest versus woody-wetland discrimination remains weak locally. The NLCD comparison does not establish which map is correct: NLCD supplied weak training labels and also contributes to embedding pretraining. This is map agreement, not independent local field accuracy. Local reference review remains necessary.

Full per-class reports, confusion matrices, native-grid majority rasters, and the official source receipt are saved in `ml_land_cover_v2/goat_nlcd_agreement/`.
