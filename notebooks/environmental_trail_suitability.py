"""Build the Goat Island environmental trail suitability screen from local layers."""

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.plot import plotting_extent
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds
from scipy.ndimage import label, uniform_filter


CLASSES = {
    1: ("Higher suitability", "#a6cd75"),
    2: ("Conditional suitability", "#f3d583"),
    3: ("High constraint · 1 flag", "#edaa75"),
    4: ("Mapped open water", "#4688b5"),
    6: ("Insufficient information", "#c0c3c8"),
    7: ("High constraint · 2 flags", "#c66755"),
    8: ("High constraint · 3–4 flags", "#843343"),
}
ACRE_M2 = 4046.8564224


def run(root, destination=None):
    data = Path(root) / "goat_island_outputs"
    output = Path(destination) if destination else data / "environmental_constraints/trail_suitability"
    boundary_path = data / "preserve_boundary.geojson"
    boundary = gpd.read_file(boundary_path)
    ids = set(boundary.parcel_ids.iloc[0].split(";"))
    boundary_hash = hashlib.sha256(boundary.geometry.iloc[0].wkb).hexdigest()
    sources = {
        "terrain": "terrain/lidar_terrain_1m.tif",
        "land_cover": "land_cover/land_cover_2024.tif",
        "modeled_cover": "ml_land_cover_v2/land_cover_2022_7class_2m.tif",
        "floodway": "flooding/mapped_floodways.geojson",
        "flood_zones": "flooding/fema_zones.geojson",
        "soils": "soils/soil_trail_limitations.geojson",
        "water": "hydrography/mapped_open_water.geojson",
        "paths": "trail_screening/existing_mapped_paths.geojson",
    }
    for receipt in ("terrain/lidar_terrain_manifest.json", "land_cover/run_manifest.json",
                    "flooding/manifest.json", "ml_land_cover_v2/prediction_manifest.json"):
        metadata = json.loads((data / receipt).read_text(encoding="utf-8"))
        if set(metadata["parcel_ids"]) != ids or metadata.get("boundary_hash", boundary_hash) != boundary_hash:
            raise ValueError(f"Refresh the boundary-dependent source recorded in {receipt}")
    crs = "EPSG:26914"
    boundary = boundary.to_crs(crs)
    parcel = boundary.geometry.union_all()
    lattice = rasterio.Affine(10, 0, 0, 0, -10, 0)
    window = from_bounds(*parcel.buffer(300).bounds, transform=lattice)
    window = window.round_offsets().round_lengths()
    transform = rasterio.windows.transform(window, lattice)
    with rasterio.open(data / sources["terrain"]) as terrain, WarpedVRT(
        terrain, crs=crs, transform=transform, width=int(window.width),
        height=int(window.height), resampling=Resampling.average, nodata=-9999,
    ) as aligned:
        elevation, slope = aligned.read(masked=True).filled(np.nan)
    shape = slope.shape
    inside = geometry_mask([parcel], shape, transform, invert=True)
    if not np.all(np.isfinite(elevation[inside]) & np.isfinite(slope[inside])):
        raise ValueError("Lidar coverage is incomplete on the parcel grid")
    grid = dict(out_shape=shape, transform=transform)

    def vector(source):
        return gpd.read_file(data / sources[source]).to_crs(crs)

    def mask(source, all_touched=False):
        return rasterize(vector(source).geometry, **grid, dtype="uint8",
                         all_touched=all_touched).astype(bool)

    def align(source):
        with rasterio.open(data / sources[source]) as raster, WarpedVRT(
            raster, crs=crs, transform=transform, width=shape[1], height=shape[0], nodata=255,
        ) as aligned:
            return aligned.read(1)

    land = align("land_cover")
    with rasterio.open(data / sources["modeled_cover"]) as src:
        modeled = src.read(1, masked=True)
        wetland_pct = np.full(shape, -9999, dtype="float32")
        wet_pixels = (modeled == 90).astype("float32") * 100
        reproject(wet_pixels.filled(-9999), wetland_pct, src_transform=src.transform, src_crs=src.crs,
                  src_nodata=-9999, dst_transform=transform, dst_crs=crs,
                  dst_nodata=-9999, resampling=Resampling.average)
    wetland_pct[~inside] = -9999
    if np.any(inside & (wetland_pct < 0)):
        raise ValueError("Missing model coverage within the preserve")
    soil = vector("soils")
    ratings = {"Not limited": 1, "Somewhat limited": 2, "Very limited": 3, "Not rated": 0}
    unknown_ratings = set(soil.soil_paths_trails_class.dropna()) - ratings.keys()
    if unknown_ratings:
        raise ValueError(f"Unrecognized soil ratings: {unknown_ratings}")
    rating = rasterize(zip(soil.geometry, soil.soil_paths_trails_class.map(ratings).fillna(0)),
                       **grid, dtype="uint8")
    poor_drainage = soil.drainage_class.fillna("").str.lower().isin(
        ["poorly drained", "very poorly drained", "somewhat poorly drained"]
    )
    wet_soil = poor_drainage | soil.ponding_pct.fillna(0).gt(0)
    wet_units = rasterize(zip(soil.geometry, wet_soil.astype("uint8")), **grid, dtype="uint8").astype(bool)
    valid_elevation = np.isfinite(elevation)
    neighborhood = uniform_filter(np.where(valid_elevation, elevation, 0).astype("float64"), size=21)
    support = uniform_filter(valid_elevation.astype("float64"), size=21)
    local_mean = neighborhood / np.maximum(support, 1e-8)
    wet_ground = wet_units & (elevation < local_mean - 1)

    soil_water = soil.muname.fillna("").str.strip().str.casefold().eq("water")
    soil_water_mask = rasterize(zip(soil.geometry, soil_water.astype("uint8")),
                                **grid, dtype="uint8").astype(bool)
    water = (land == 11) | mask("water", all_touched=True) | soil_water_mask
    nlcd_wetland = np.isin(land, [90, 95])
    wetland = wetland_pct >= 50
    floodway = mask("floodway")
    known = (np.isfinite(slope) & valid_elevation & (rating > 0) & (land != 255)
             & (wetland_pct >= 0) & mask("flood_zones"))
    flags = {
        "FEMA floodway": floodway,
        "NLCD wetland": nlcd_wetland,
        "Very limited trail soils": rating == 3,
        "Mean slope ≥10°": slope >= 10,
    }
    flag_count = np.count_nonzero(list(flags.values()), axis=0)
    conditional = (rating == 2) | (slope >= 5) | wet_ground
    suitability = np.select(
        [water, flag_count >= 3, flag_count == 2, flag_count == 1, ~known, conditional],
        [4, 8, 7, 3, 6, 2], default=1,
    ).astype("uint8")
    suitability[~inside] = 0
    if set(np.unique(suitability[inside])) - CLASSES.keys():
        raise ValueError("Unclassified parcel pixels")
    cell_acres = abs(transform.a * transform.e) / ACRE_M2
    parcel_cells = int(inside.sum())
    areas = []
    for code, (name, _) in CLASSES.items():
        pixels = int(np.count_nonzero(suitability == code))
        areas.append({"code": code, "class": name, "pixels": pixels,
                      "acres": pixels * cell_acres, "percent": 100 * pixels / parcel_cells})

    patches, _ = label(suitability == 1)
    largest = int(np.bincount(patches.ravel())[1:].max(initial=0))
    output.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output / "ml_wetland_pct_10m.tif", "w", driver="GTiff",
                       height=shape[0], width=shape[1], count=1, dtype="float32",
                       crs=crs, transform=transform, nodata=-9999, compress="deflate") as dst:
        dst.write(wetland_pct, 1)
        dst.set_band_description(1, "2022 modeled wetland coverage (%)")
    comparable = inside & ~water & (land != 255)
    changed_flags = comparable & (wetland != nlcd_wetland)
    raster_path = output / "trail_suitability_10m.tif"
    with rasterio.open(raster_path, "w", driver="GTiff", height=shape[0], width=shape[1],
                       count=1, dtype="uint8", crs=crs, transform=transform,
                       nodata=0, compress="deflate") as dst:
        dst.write(suitability, 1)
        dst.write_colormap(1, {code: tuple(bytes.fromhex(color[1:])) + (255,)
                               for code, (_, color) in CLASSES.items()} | {0: (0, 0, 0, 0)})
        dst.set_band_description(1, "Environmental trail suitability class")
    with rasterio.open(raster_path) as src:
        assert np.array_equal(src.read(1), suitability)
    pd.DataFrame(areas).to_csv(output / "suitability_area.csv", index=False)
    high_cells = np.isin(suitability, [3, 7, 8])
    combinations, counts = np.unique(np.stack(list(flags.values()), axis=-1)[high_cells],
                                     axis=0, return_counts=True)
    breakdown = [{"flags": " + ".join(name for name, active in zip(flags, combo) if active),
                  "flag_count": int(combo.sum()), "pixels": int(count),
                  "acres": count * cell_acres} for combo, count in zip(combinations, counts)]
    pd.DataFrame(breakdown, columns=["flags", "flag_count", "pixels", "acres"]).sort_values(
        ["flag_count", "acres"], ascending=False,
    ).to_csv(output / "high_constraint_breakdown.csv", index=False)
    paths = gpd.clip(vector("paths"), parcel, keep_geom_type=True)
    draw_map(output, boundary, paths, suitability, flag_count, transform)
    manifest = {
        "wetland_method": "2022 ML class 90 share of valid 2 m pixels per 10 m cell. The screening flag uses 2024 NLCD classes 90 and 95. A 50% ML threshold is used for comparison only. Water takes precedence.",
        "hypothetical_ml_flags_relative_to_2024_nlcd": {
            "added_flag_acres": float((changed_flags & wetland).sum() * cell_acres),
            "removed_flag_acres": float((changed_flags & nlcd_wetland).sum() * cell_acres),
        },
        "boundary_hash": boundary_hash, "parcel_ids": sorted(ids), "sources": sources,
        "grid": {"crs": crs, "transform": list(transform)[:6], "shape": shape},
        "terrain_method": "Area-weighted mean of valid 1 m lidar elevation and slope within each 10 m screening cell.",
        "map_display": "The PNG shows the exact count of high-constraint flags on land. The GeoTIFF retains the suitability classes.",
        "vector_acres": parcel.area / ACRE_M2, "classified_acres": parcel_cells * cell_acres,
        "precedence": [
            "Open water: NLCD class 11, USGS NHD mapped open water, or an NRCS SSURGO map unit named Water.",
            "High constraint: FEMA floodway, NLCD wetland (90 or 95), very limited NRCS trail soils, and mean slope >= 10 degrees.",
            "Insufficient information: required layer coverage missing or soil not rated, unless a higher-priority class applies.",
            "Conditional: somewhat limited soil, slope >= 5 degrees, or potential wet ground.",
            "Higher suitability: remaining cells with complete inputs.",
        ],
        "wet_ground_rule": "More than 1 m below the mean of available parcel lidar elevations in a 210 m window and mapped soil with poor drainage or reported ponding.",
        "largest_higher_suitability_patch_acres": largest * cell_acres,
        "limitations": [
            "Averaging slope can smooth short steep sections. Use the native lidar grid when checking individual routes. Local means near parcel edges use fewer elevation cells.",
            "Flags can reflect related conditions. Their count shows overlap and does not measure hazard severity.",
            "FEMA layer effective date remains unverified. NLCD and modeled land cover do not delineate jurisdictional wetlands.",
            "Existing OpenStreetMap paths are context only, with completeness and access unverified.",
            "Separate route-level checks are needed for crossings, connectivity and field conditions.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(areas).to_string(index=False))
    return output / "trail_suitability.png"


def draw_map(output, boundary, paths, suitability, flag_count, transform):
    colors = ["#f3d583", "#edaa75", "#c66755", "#984456", "#62253b"]
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_facecolor("#f8f7f3")
    extent = plotting_extent(suitability, transform)
    land = np.isin(suitability, [1, 2, 3, 7, 8])
    scale = ax.imshow(np.ma.masked_where(~land, flag_count), cmap=ListedColormap(colors),
                      norm=BoundaryNorm(np.arange(-0.5, 5), len(colors)),
                      extent=extent, interpolation="nearest")
    overlay = np.isin(suitability, [4, 6])
    ax.imshow(np.ma.masked_where(~overlay, suitability == 6), extent=extent,
              cmap=ListedColormap([CLASSES[4][1], CLASSES[6][1]]),
              vmin=0, vmax=1, interpolation="nearest")
    boundary.boundary.plot(ax=ax, color="#303537", linewidth=0.75, zorder=3)
    if not paths.empty:
        paths.plot(ax=ax, color="#242627", linewidth=0.9, linestyle="--", zorder=4)
    xmin, ymin, xmax, ymax = boundary.total_bounds
    ax.set(xlim=(xmin - 160, xmax + 160), ylim=(ymin - 220, ymax + 180), aspect="equal")
    ax.set_axis_off()
    x, y = xmin + 60, ymin - 85
    ax.plot([x, x + 500], [y, y], color="#303537", linewidth=2)
    ax.text(x + 250, y + 45, "500 m", ha="center", fontsize=9)
    ax.annotate("N", xy=(0.96, 0.88), xytext=(0.96, 0.78), xycoords="axes fraction",
                ha="center", arrowprops={"arrowstyle": "->", "color": "#303537"})
    fig.suptitle("Goat Island Preserve | Environmental trail suitability", y=0.96,
                 fontsize=18, fontweight="bold")
    bar_axis = fig.add_axes([0.34, 0.16, 0.32, 0.027])
    fig.colorbar(scale, cax=bar_axis, orientation="horizontal", ticks=range(5))
    bar_axis.set_title("Overlapping high-constraint flags", fontsize=10, pad=5)
    legend = [Patch(facecolor=CLASSES[code][1], label=CLASSES[code][0])
              for code in (4, 6) if np.any(suitability == code)]
    legend += [Line2D([0], [0], color="#242627", linestyle="--", label="Existing mapped path"),
               Line2D([0], [0], color="#303537", label="Eight-parcel boundary")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.065),
               frameon=False, ncol=4, fontsize=9)
    fig.text(0.5, 0.04, "Flags: FEMA floodway, NLCD wetland (2024), very limited trail soils, and mean slope ≥10°.",
             ha="center", fontsize=9, color="#454a4e")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.24)
    fig.savefig(output / "trail_suitability.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    run(args.root, args.destination)
