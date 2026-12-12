# Goat Island Preserve Site Analysis

This project screens trail and access improvements for Goat Island Preserve in southeastern Dallas County. It combines environmental conditions inside the preserve with community access and field observations. The analytical extent covers **eight parcels and 557.3 acres**. The study boundary defines where results apply.

[Goat Island Preserve Final Report on ArcGIS StoryMaps](https://storymaps.arcgis.com/stories/faf8250853f64764b1014b8035ed8c70)

## Start with the results

The repository includes saved figures, GIS layers, and summary tables under [goat_island_outputs](goat_island_outputs/). These files can be viewed without rerunning the analysis.

| Product | Where to find it | How to use it |
| --- | --- | --- |
| Study area | [Dissolved boundary](goat_island_outputs/preserve_boundary.geojson), [selected parcels](goat_island_outputs/selected_project_parcels.geojson), and [one-mile study area](goat_island_outputs/one_mile_study_area.geojson) | Use the project boundary to reproduce parcel totals. Use the surrounding ring in the environmental notebooks for comparisons outside the parcels. |
| Vegetation and land cover | [EVI change](goat_island_outputs/vegetation/evi_change_2018_2026.png), [2024 Annual NLCD map](goat_island_outputs/land_cover/land_cover_map_2024.png), and [2022 modeled land cover](goat_island_outputs/ml_land_cover_v2/figures/land_cover_2022_7class.png) | Compare vegetation greenness over time and see how each land-cover product represents forest, wetlands, and other cover. |
| Terrain, soils, and flooding | [Lidar elevation and slope](goat_island_outputs/terrain/lidar_terrain_map.png), [soil map units and trail limitations](goat_island_outputs/soils/soil_map_units.png), and [FEMA flood zones](goat_island_outputs/flooding/flood_zones_map.png) | Locate physical constraints relevant to trail construction and maintenance. |
| Flood history and trail exposure | [Streamgage history](goat_island_outputs/standalone_flood/flood_history_panels.png) and [FEMA trail mileage](goat_island_outputs/standalone_flood/trail_miles_by_fema_zone.csv) | Compare the timing of high river flows with the extent of mapped paths in flood zones. |
| Community and road access | [Driving distance and time](goat_island_outputs/community_access/model_2a_travel_distance_and_time.png), [access gaps](goat_island_outputs/community_access/model_2b_access_gap.png), and [preserve road proximity](goat_island_outputs/community_access/preserve_road_access.png) | Compare modeled access among neighborhoods and see how road proximity varies inside the preserve. |
| Final trail screening | [Integrated trail suitability map](goat_island_outputs/trail_screening/integrated/integrated_trail_screening.png) | Prioritize field review using environmental constraint levels, road proximity, and potential wet ground. |

GIS-ready layers are saved as GeoJSON, GeoTIFF, or GeoPackage depending on the analysis. CSV summaries support the figures. The StoryMap contains the field photo tour and observations.

## Set up local Jupyter

Clone the repository and open Jupyter from the repository root. Use a dedicated Python environment and select it as the Jupyter kernel. The commands below install the core local analysis and Earth Engine packages into the active environment.

```sh
git clone https://github.com/NishilJ/goat-island-analysis.git
cd goat-island-analysis
python -m pip install jupyterlab geopandas shapely pyogrio pyproj rasterio numpy pandas scipy matplotlib pillow networkx scikit-learn joblib requests earthengine-api geemap osmnx
python -m jupyterlab
```

- **Review the saved results first.** Open [Notebook 06](notebooks/06_Review_Exports.ipynb) to display existing maps and tables. [Notebook 09](notebooks/09_Trail_Corridor_Screening.ipynb) can regenerate the final map from the included layers without Earth Engine.
- **Authenticate only for Earth Engine steps.** For notebooks that request Earth Engine data, sign in with an authorized Google account and use an Earth Engine-enabled Cloud project to which you have access. Some project IDs are configured in the notebooks and shared helpers. Check the notebook setup before starting a refresh.
- **Confirm access to the FEMA asset before rerunning Notebook 02b.** Its configured Earth Engine asset is a project dependency. If the asset is unavailable, the saved flood products can still be reviewed. To refresh from a different FEMA source, verify the layer and record its provenance and effective date.
- **Install `osmium` only for rebuilding the local road extract.** Notebook 04 uses the checked-in road network by default. Its optional preparation cell accepts a local Texas OpenStreetMap PBF.

## Reproduce or update the analysis

| Notebook | Purpose and dependencies |
| --- | --- |
| [00 — Study area](notebooks/00_Study_Area.ipynb) | Builds the eight-parcel boundary and one-mile buffer from the [park parcel shapefile](Park_Parcels/Park_Parcles.shp) and [supplemental DCAD geometry](Park_Parcels/supplemental_project_parcels.geojson). Keep the shapefile companion files together. |
| [01 — Vegetation](notebooks/01_Vegetation.ipynb) and [01b — Land cover and development](notebooks/01b_Land_Cover_Development.ipynb) | Retrieve Sentinel-2, Annual NLCD, and aerial imagery products for vegetation trends, land cover, and impervious cover. Use the saved year-specific summaries when comparing results with the report. |
| [02 — Terrain](notebooks/02_Terrain.ipynb), [02b — Flooding](notebooks/02b_Flooding.ipynb), and [02c — Soils](notebooks/02c_Soil_Constraints.ipynb) | Prepare elevation and slope, FEMA zones and floodways, and USDA trail-soil limitations. The 1 m lidar product uses USGS source tiles. The soils notebook uses the saved soil map units and Soil Data Access tables. |
| [07 — Regional land-cover model](notebooks/07_ML_Land_Cover.ipynb) and [08 — Selected land-cover model](notebooks/08_ML_Land_Cover_Refinement.ipynb) | Fit and evaluate Random Forest models, then map land cover. Run 07 before 08 when rebuilding training and prediction artifacts. Review the [selected model guide](goat_island_outputs/ml_land_cover_v2/README.md) for predictors, reference labels, and geographic evaluation. |
| [03 — Environmental constraints](notebooks/03_Environmental_Constraints.ipynb) | Aligns the terrain, land-cover, floodway, soil, and water layers to the 10 m screening grid. The saved modeled land cover supports the wetland comparison. |
| [04 — Community access](notebooks/04_Community_Access.ipynb) | Uses ACS block groups, the saved road network, and Notebook 03's environmental grid for the entrance scenarios. Separate plotting cells recreate the single-south-access StoryMap figures from their saved block-group estimates. The road proximity map reads the prepared distance raster. |
| [09 — Final trail screening](notebooks/09_Trail_Corridor_Screening.ipynb) | Combines the environmental grid, road-distance raster, lidar elevation, and hydric soils. Existing paths, mapped water, roads, and the Belt Line Road closure provide map context. |
| [Standalone flood history and exposure](notebooks/Standalone_Flood_History_and_Exposure.ipynb) | Uses the saved project boundary and mapped paths to compare historical satellite-observed water, FEMA flood zones, and USGS Trinity River discharge. It downloads its public source data and runs independently of the numbered workflow. |

### Maintenance checks

- **Before a refresh**, decide which source actually needs to change. Run only the affected notebooks and their downstream steps. Keep input dates, effective dates where available, and run settings with the refreshed outputs.
- **For a trail screening update**, check the saved environmental and road-distance grids, the lidar raster, and the soil and water layers before running Notebook 09. Notebook 04 reads the prepared `preserve_road_access_10m.tif`. A change to which roads are included in the distance calculation requires rebuilding that input.
- **For a closure update**, verify road status and update the shared [Belt Line closure geometry](goat_island_outputs/community_access/belt_line_closure.geojson) before exporting the road proximity and trail suitability figures. The closure is a cartographic overlay. The proximity analysis includes the full mapped Belt Line alignment.
- **Before replacing StoryMap figures**, compare the new maps and summary tables against the eight-parcel boundary, check units and legends, and confirm that the captions describe the same run. Useful source records include the [lidar manifest](goat_island_outputs/terrain/lidar_terrain_manifest.json), [FEMA manifest](goat_island_outputs/flooding/manifest.json), [community access manifest](goat_island_outputs/community_access/manifest.json), and [flood history source record](goat_island_outputs/standalone_flood/sources.json).

## Interpretation

- **Trail suitability** ranks locations for field review. Project decisions also depend on ground conditions, property access, crossings, and current road conditions.
- **Community access** is modeled from representative block-group origins with assumed travel speeds. The access figures describe potential trips and community need. Visitor behavior and actual driving times require separate observations.
- **Land-cover model scores** measure agreement with mapped labels. The 2 m output grid includes predictors with coarser source resolutions. The vegetation indices and land-cover maps characterize land surface conditions. Habitat quality and wildlife connectivity require separate evidence.
- **Flooding** combines FEMA floodway exposure with seasonal high-flow context from the USGS streamgage. Local inundation, depth, and trail conditions require separate observations. Check the effective FEMA mapping before using the results for decisions that depend on regulatory boundaries.

Road and path data © OpenStreetMap contributors, [Open Database License](https://www.openstreetmap.org/copyright).
