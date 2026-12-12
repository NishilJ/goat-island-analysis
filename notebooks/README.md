# Goat Island Preserve analysis

The study area comprises eight parcels totaling 557.3 acres. Notebook 00 builds the shared boundary from the park parcel layer and supplemental Dallas Central Appraisal District geometry. The selected parcel and dissolved boundary layers are in `goat_island_outputs`.

| Notebook | Analysis |
|---|---|
| 00 | Study boundary and one-mile buffer |
| 01 and 01b | Sentinel-2 vegetation trends, Annual NLCD land cover, and impervious surface |
| 02, 02b, and 02c | Terrain, FEMA flood hazards, and USDA soil trail limitations |
| 03 | Environmental screening for low-impact trails |
| 04 | Community need, road proximity, and network accessibility |
| 06 | Review saved maps and tables |
| 07 | Regional Random Forest and mapped-reference evaluation |
| 08 | Selected 87-predictor Random Forest, Chesapeake evaluation, and Goat Island land cover |
| 09 | Final trail suitability from environmental constraints, road proximity, and potential wet ground |

Run notebooks from the repository root or the notebooks folder. Remote imagery retrieval requires authenticated Earth Engine access. The final trail figure uses saved environmental and road-access layers and runs locally.

The suitability map is a planning screen. Model evaluation measures agreement with mapped reference labels. Field work would establish trail conditions, crossings, and public access.

## Standalone flood analysis

[Flood history and exposure](Standalone_Flood_History_and_Exposure.ipynb) consolidates Htoi San Roi's analysis of historical surface water, FEMA floodways, mapped trails, and Trinity River high flows. It reads the saved project boundary and mapped paths, downloads public source data, and writes to `goat_island_outputs/standalone_flood`.
