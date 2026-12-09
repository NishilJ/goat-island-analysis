## Additional training in three priority classes

Four unused Maryland windows provided 2021 Chesapeake labels. We screened each window against the previous training, development, test, and confirmation windows and retained one sample per 30 m block. The table shows the samples with all required imagery, terrain, water, and embedding inputs.

| New training area | Barren land | Non-wetland forest | Woody wetlands |
|---|---:|---:|---:|
| Dorchester near Cambridge | 2 | 150 | 150 |
| Southern Dorchester | 85 | 150 | 150 |
| Northeastern Prince George’s | 7 | 150 | 150 |
| Western Prince George’s | 102 | 150 | 150 |

Both models use the same 87 inputs, Random Forest settings, source weights, and 1,143 Chesapeake development samples.

| Model | Training samples | Macro F1 | Agreement | Barren F1 | Forest F1 | Woody wetlands F1 |
|---|---:|---:|---:|---:|---:|---:|
| Current V2 | 5,711 | 0.600 | 65.6% | 0.889 | 0.678 | 0.612 |
| Expanded training | 7,107 | 0.565 | 63.0% | 0.857 | 0.658 | 0.626 |

The development scores describe agreement with a mapped reference. An independent test of the expanded model is pending. The selected V2 model remains the production artifact for Notebook 08.

See `goat_island_outputs/ml_land_cover_v2/experiments/priority_class_training/` for window bounds, sample coordinates, per-class reports, and the candidate. Repeat with `python notebooks/archive/ml_experiments/v2_priority_training.py .` from the project root.
