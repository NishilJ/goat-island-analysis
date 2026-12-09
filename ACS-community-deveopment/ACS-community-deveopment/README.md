# AI4ESS — Community & Development Analysis
## Goat Island Preserve, Dallas, TX

## Overview
This module supports the **AI4ESS** project for **Goat Island Preserve** (≈ 2800 Post Oak Rd, Dallas, TX 75217). We analyze Census/ACS demographics (population, income, vehicle availability), examine surrounding development and parcels, and identify communities with potential access needs — all in service of three goals:

1. **Expand public recreation** at the preserve
2. **Ensure ecological sustainability** of the preserve and its buffer zones
3. **Balance surrounding development** to maximize the preserve's potential

The analysis identifies which nearby communities would most benefit from improved access to the preserve and where development pressures or demographic needs are greatest.

## Study Area
- **Preserve location:** ~2800 Post Oak Rd, Dallas, TX 75217
- **Coordinates:** ≈ 32.706°N, 96.656°W
- **County:** Dallas County, TX (FIPS 48/113)
- **Analysis radius:** Census tracts within ~5 miles of the preserve
- **Context:** The preserve sits along the Trinity River corridor in southeastern Dallas, surrounded by a mix of residential, industrial, and undeveloped land.

## Project Structure
```
ai4ess-community-dev/
├── notebooks/
│   ├── 01_census_data_acquisition.ipynb   # Fetch ACS data for Dallas County tracts
│   ├── 02_demographic_analysis.ipynb      # Demographics maps & statistics
│   ├── 03_development_parcels.ipynb       # Surrounding land use & development
│   └── 04_access_needs_scoring.ipynb      # Composite access-need index
├── utils/
│   ├── census_helpers.py                  # Census API wrapper functions
│   └── mapping.py                         # Reusable mapping utilities
├── data/                                  # Downloaded / cached spatial data (.gitignore'd)
├── outputs/
│   └── maps/                              # Exported demographic & analysis maps
├── .env.example                           # Template for Census API key
├── .gitignore                             # Git rules for data, checkpoints, OS files
├── requirements.txt                       # Python dependencies
└── README.md
```

## Setup & Workflow (GitHub)

### 1. Clone the repository
```bash
git clone https://github.com/<your-org-or-username>/ai4ess-community-dev.git
cd ai4ess-community-dev
```

### 2. Set up virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate       # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Census API Key
Get a free Census API key at: https://api.census.gov/data/key_signup.html
- Copy `.env.example` to `.env` and set `CENSUS_API_KEY=your_key_here`, OR
- Export as environment variable: `export CENSUS_API_KEY="your_key_here"`

### 4. Run Notebooks
Launch Jupyter Notebook / JupyterLab or open in VS Code:
```bash
jupyter notebook
```
Run the notebooks in sequential order:
1. `01_census_data_acquisition.ipynb`
2. `02_demographic_analysis.ipynb`
3. `03_development_parcels.ipynb`
4. `04_access_needs_scoring.ipynb`

> **Note on Google Colab:** The notebooks remain 100% compatible with Google Colab. Group members can open any notebook directly from GitHub in Colab via `https://colab.research.google.com/github/<username>/<repo>`.

## Key Data Sources
| Source | Variables | Geography |
|--------|-----------|-----------|
| ACS 5-Year (2022) | Population, Median HH Income, Vehicles Available, Poverty | Tract / Block Group |
| TIGER/Line Shapefiles | Tract & county boundaries | Dallas County |
| OpenStreetMap / Local Parcels | Land use, building footprints, zoning | Around preserve |

## Tools
- **Python / Jupyter**: pandas, geopandas, matplotlib, folium, osmnx, scikit-learn
- **ArcGIS Pro**: Final cartographic maps, spatial joins, geodatabase management

## Deliverables
- [ ] Demographic choropleth maps (population density, median income, zero-vehicle HH%)
- [ ] Development / parcel analysis map (surrounding land use & building density)
- [ ] Access-need composite index map (which communities need the preserve most)
- [ ] Priority communities table with recommendations
- [ ] ArcGIS Pro cartographic layouts
- [ ] Summary report: where recreational improvements & access enhancements would be most effective
