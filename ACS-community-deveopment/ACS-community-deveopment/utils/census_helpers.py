"""
census_helpers.py — Utility functions for fetching and processing Census/ACS data.

Usage:
    from utils.census_helpers import fetch_acs_data, get_tiger_tracts_url
"""

import os
import requests
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# ACS 5-Year variable codes (2022 vintage — update year as needed)
# ---------------------------------------------------------------------------
ACS_VARIABLES = {
    # Total population
    "total_population": "B01003_001E",
    # Median household income (dollars)
    "median_hh_income": "B19013_001E",
    # Vehicles available: total households
    "vehicles_total_hh": "B25044_001E",
    # Vehicles available: no vehicle (owner-occupied)
    "vehicles_none_owner": "B25044_003E",
    # Vehicles available: no vehicle (renter-occupied)
    "vehicles_none_renter": "B25044_010E",
    # Total housing units
    "total_housing_units": "B25001_001E",
    # Median age
    "median_age": "B01002_001E",
    # Poverty status — below poverty level
    "poverty_below": "B17001_002E",
    # Poverty status — total for whom determined
    "poverty_total": "B17001_001E",
}


def _load_fallback_dataset() -> pd.DataFrame | None:
    """Attempt to locate and load a bundled local ACS dataset if API key is absent."""
    search_paths = [
        Path("data/dallas_county_acs2022.csv"),
        Path("../data/dallas_county_acs2022.csv"),
        Path(__file__).resolve().parent.parent / "data" / "dallas_county_acs2022.csv",
    ]
    for p in search_paths:
        if p.exists():
            df = pd.read_csv(p)
            # Ensure geoid is padded string
            if "geoid" in df.columns:
                df["geoid"] = df["geoid"].astype(str).str.zfill(11)
            for col in ACS_VARIABLES.keys():
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df
    return None


def fetch_acs_data(
    state_fips: str,
    county_fips: str | None = None,
    year: int = 2022,
    variables: dict | None = None,
    geography: str = "tract",
    api_key: str | None = None,
) -> pd.DataFrame:
    """
    Fetch ACS 5-Year data from the Census Bureau API, or fall back to bundled dataset.

    Parameters
    ----------
    state_fips : str
        Two-digit FIPS code for the state (e.g., "48" for Texas).
    county_fips : str | None
        Three-digit county FIPS (e.g., "113" for Dallas County, TX).
    year : int
        ACS vintage year (e.g., 2022 for 2018-2022 5-year estimates).
    variables : dict | None
        Dict mapping friendly names -> ACS variable codes.
    geography : str
        "tract" or "block group".
    api_key : str | None
        Census API key. Falls back to CENSUS_API_KEY env var or bundled dataset.

    Returns
    -------
    pd.DataFrame with columns: state, county, tract, [block group], + variable names.
    """
    if variables is None:
        variables = ACS_VARIABLES

    key = api_key or os.environ.get("CENSUS_API_KEY", "")

    # If no key is set, try using the bundled dataset first
    if not key:
        fallback_df = _load_fallback_dataset()
        if fallback_df is not None:
            print("ℹ️  No CENSUS_API_KEY provided — loaded bundled Dallas County ACS dataset (offline mode).")
            print("   (To fetch live data from Census API in the future, get a free key at https://api.census.gov/data/key_signup.html)")
            return fallback_df

    var_codes = list(variables.values())
    var_str = ",".join(var_codes)
    base_url = f"https://api.census.gov/data/{year}/acs/acs5"

    if geography == "tract":
        geo_clause = f"for=tract:*&in=state:{state_fips}"
        if county_fips:
            geo_clause += f"%20county:{county_fips}"
    elif geography == "block group":
        if not county_fips:
            raise ValueError("county_fips required for block group geography")
        geo_clause = (
            f"for=block%20group:*&in=state:{state_fips}%20county:{county_fips}"
        )
    else:
        raise ValueError(f"Unsupported geography: {geography}")

    url = f"{base_url}?get=NAME,{var_str}&{geo_clause}"
    if key:
        url += f"&key={key}"

    try:
        resp = requests.get(url, timeout=60)
        # Check if Census redirected to missing key page
        if "missing_key" in resp.url or resp.headers.get("x-datawebapi-keyerror") == "1":
            fallback_df = _load_fallback_dataset()
            if fallback_df is not None:
                print("ℹ️  Census API key missing or invalid — loaded bundled Dallas County ACS dataset (offline mode).")
                return fallback_df
            raise ValueError(
                "Census API rejected request: A Census API key is required.\n"
                "Get a free key at: https://api.census.gov/data/key_signup.html"
            )

        resp.raise_for_status()
        data = resp.json()

        df = pd.DataFrame(data[1:], columns=data[0])
        rename_map = {v: k for k, v in variables.items()}
        df.rename(columns=rename_map, inplace=True)

        for col in variables.keys():
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    except Exception as e:
        fallback_df = _load_fallback_dataset()
        if fallback_df is not None:
            print(f"ℹ️  Could not connect to live Census API ({e}) — loaded bundled Dallas County ACS dataset.")
            return fallback_df
        raise e


def compute_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived columns useful for access-need analysis.

    New columns:
        - pct_zero_vehicle: % of households with no vehicle
        - poverty_rate: % below poverty line
        - geoid: full Census GEOID (state+county+tract)
    """
    df = df.copy()

    # Percent zero-vehicle households
    if {"vehicles_none_owner", "vehicles_none_renter", "vehicles_total_hh"}.issubset(
        df.columns
    ):
        df["zero_vehicle_hh"] = df["vehicles_none_owner"] + df["vehicles_none_renter"]
        df["pct_zero_vehicle"] = (
            df["zero_vehicle_hh"] / df["vehicles_total_hh"].replace(0, float("nan"))
        ) * 100

    # Poverty rate
    if {"poverty_below", "poverty_total"}.issubset(df.columns):
        df["poverty_rate"] = (
            df["poverty_below"] / df["poverty_total"].replace(0, float("nan"))
        ) * 100

    # Build GEOID if not present
    if "geoid" not in df.columns:
        geo_parts = []
        for col in ["state", "county", "tract"]:
            if col in df.columns:
                geo_parts.append(col)
        if geo_parts:
            df["geoid"] = df[geo_parts].astype(str).apply("".join, axis=1)

    df["geoid"] = df["geoid"].astype(str).str.zfill(11)
    return df


def get_tiger_tracts_url(state_fips: str, year: int = 2022) -> str:
    """Return the TIGER/Line shapefile URL for Census tracts."""
    return (
        f"https://www2.census.gov/geo/tiger/TIGER{year}/TRACT/"
        f"tl_{year}_{state_fips}_tract.zip"
    )


def get_tiger_blockgroups_url(state_fips: str, year: int = 2022) -> str:
    """Return the TIGER/Line shapefile URL for block groups."""
    return (
        f"https://www2.census.gov/geo/tiger/TIGER{year}/BG/"
        f"tl_{year}_{state_fips}_bg.zip"
    )
