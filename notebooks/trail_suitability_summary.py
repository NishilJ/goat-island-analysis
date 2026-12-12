"""Render the final environmental and road-access suitability figure."""
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.plot import plotting_extent
from rasterio.vrt import WarpedVRT
from scipy.ndimage import uniform_filter


def draw(root):
    data = Path(root) / "goat_island_outputs"
    trails = data / "trail_screening"
    out = trails / "integrated"
    with rasterio.open(data / "environmental_constraints/trail_suitability/trail_suitability_10m.tif") as source:
        classes = source.read(1)
        extent = plotting_extent(source)
        grid = dict(crs=source.crs, transform=source.transform, height=source.height, width=source.width)
    with rasterio.open(data / "community_access/preserve_road_access_10m.tif") as source, WarpedVRT(
        source, **grid, resampling=Resampling.nearest,
    ) as aligned:
        distance = aligned.read(1, masked=True).filled(np.nan)
    def layer(name):
        return gpd.read_file(data / name).to_crs(grid["crs"])

    with rasterio.open(data / "terrain/lidar_terrain_1m.tif") as source, WarpedVRT(
        source, **grid, resampling=Resampling.average,
    ) as lidar:
        elevation = lidar.read(1, masked=True).filled(np.nan)
    valid = np.isfinite(elevation) & (classes > 0) & (classes != 4)
    support = uniform_filter(valid.astype(float), size=21)
    total = uniform_filter(np.where(valid, elevation, 0).astype(float), size=21)
    local_mean = total / np.maximum(support, 1e-8)
    low_ground = np.clip(local_mean - elevation, 0, 1)
    soil = layer("soils/soil_trail_limitations.geojson").dropna(subset=["hydric_pct"])
    hydric = rasterize(zip(soil.geometry, soil.hydric_pct / 100), out_shape=classes.shape,
                       transform=grid["transform"], dtype="float32", fill=np.nan)
    wet_ground = low_ground * np.clip(hydric, 0, 1)
    within_tier = np.exp(-distance / 300) - 0.5 * wet_ground
    tiers = {1: 4, 2: 4, 3: 3, 7: 2, 8: 1}
    score = np.full(classes.shape, np.nan)
    for code, rank in tiers.items():
        cells = (classes == code) & valid & np.isfinite(within_tier)
        score[cells] = 20 * (rank + np.clip(within_tier[cells], 0, 1))
    assert np.isfinite(score).any() and not np.isfinite(score[classes == 4]).any()

    boundary = layer("preserve_boundary.geojson")
    roi = boundary.geometry.union_all()
    paths = layer("trail_screening/existing_mapped_paths.geojson")
    gaps = layer("community_access/parcel_gaps.geojson")
    roads = layer("trail_screening/osm_access_lines.geojson")
    roads = roads[roads.highway.isin(["primary", "secondary", "tertiary", "residential",
                                     "unclassified", "service", "construction"])]
    fig, ax = plt.subplots(figsize=(12, 6))
    roads.plot(ax=ax, color="#b1b6bb", linewidth=.85)
    boundary.plot(ax=ax, color="#e4e4e4", zorder=2)
    ax.imshow(np.ma.masked_where(classes != 4, classes), extent=extent,
              cmap=ListedColormap(["#377da9"]), interpolation="nearest", zorder=3)
    image = ax.imshow(score, extent=extent, cmap="YlGn", vmin=20, vmax=100,
                      interpolation="nearest", zorder=4)
    boundary.boundary.plot(ax=ax, color="#333a40", linewidth=.7, zorder=5)
    paths.plot(ax=ax, color="#253647", linestyle="--", linewidth=.9, zorder=6)
    gaps.plot(ax=ax, color="#333a40", linestyle=":", linewidth=1.5, zorder=6)
    xmin, ymin, xmax, ymax = roi.bounds
    ax.set(xlim=(xmin-300, xmax+300), ylim=(ymin-240, ymax+210))
    ax.set_axis_off()
    ax.set_title("Goat Island Preserve | Trail suitability and access", fontsize=17, fontweight="bold")
    bar = fig.colorbar(image, ax=ax, shrink=.74, ticks=[20, 40, 60, 80, 100])
    bar.set_label("Relative suitability score")
    handles = [
        Line2D([], [], color="#b1b6bb", label="Mapped road"),
        Line2D([], [], color="#253647", linestyle="--", label="Existing mapped path"),
        Patch(facecolor="#377da9", label="Mapped water"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.075),
               frameon=False, ncol=len(handles))
    fig.text(.5,.045,"Environmental constraints set the score range. Road proximity and potential wet ground refine it.",
             ha="center", fontsize=9)
    fig.text(.5,.02,"10 m screening grid • Road and path data © OpenStreetMap contributors",ha="center",fontsize=8)
    fig.subplots_adjust(bottom=.16)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "integrated_trail_screening.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wet-ground adjustment applies to {np.count_nonzero(np.isfinite(score) & (wet_ground > 0)):,} cells.")
    return path
