"""Build parcel-clipped lidar elevation and slope products from USGS tiles."""

import json
import math
from contextlib import ExitStack
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.merge import merge
from rasterio.plot import plotting_extent
import requests


def run(root, out):
    boundary = gpd.read_file(root / "goat_island_outputs/preserve_boundary.geojson")
    west, south, east, north = boundary.buffer(0).total_bounds
    query = requests.get("https://tnmaccess.nationalmap.gov/api/v1/products", params={
        "datasets": "Digital Elevation Model (DEM) 1 meter",
        "bbox": f"{west-.001},{south-.001},{east+.001},{north+.001}",
    }, timeout=40)
    query.raise_for_status()
    urls = sorted({i["downloadURL"] for i in query.json()["items"]
                   if "/TX_Pecos_Dallas_2018_D19/TIFF/" in i.get("downloadURL", "")})
    if not urls:
        raise RuntimeError("No Pecos–Dallas lidar DEM tiles found")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="90"), ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(url)) for url in urls]
        crs = sources[0].crs
        if any(s.res != (1, 1) or s.crs != crs for s in sources):
            raise ValueError("Unexpected source grid")
        boundary = boundary.to_crs(crs)
        geom = boundary.geometry.union_all()
        x0, y0, x1, y1 = geom.buffer(5).bounds
        bounds = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
        values, transform = merge(sources, bounds=bounds, dtype="float32", nodata=np.nan,
                                  target_aligned_pixels=True)
    elevation = values[0]
    dy, dx = np.gradient(elevation)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    inside = geometry_mask([geom], elevation.shape, transform, invert=True)
    valid = inside & np.isfinite(elevation) & np.isfinite(slope)
    coverage = valid.sum() / inside.sum()
    if coverage < .995:
        raise ValueError(f"Incomplete lidar coverage: {coverage:.2%}")
    out.mkdir(parents=True, exist_ok=True)
    raster = out / "lidar_terrain_1m.tif"
    with rasterio.open(raster, "w", driver="GTiff", count=2, height=inside.shape[0],
                       width=inside.shape[1], crs=crs, transform=transform, dtype="float32",
                       nodata=-9999, compress="deflate", tiled=True) as dst:
        for i, (band, name) in enumerate([(elevation, "elevation_m_NAVD88"), (slope, "slope_deg")], 1):
            dst.write(np.where(inside & np.isfinite(band), band, -9999), i)
            dst.set_band_description(i, name)
    with rasterio.open(raster) as src:
        assert np.array_equal((src.read_masks() > 0).all(axis=0), valid)
    low, high = np.percentile(elevation[valid], [2, 98])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7))
    extent = plotting_extent(elevation, transform)
    colors = ["#ffffcc", "#fed976", "#fd8d3c", "#bd0026"]
    axes[0].imshow(np.ma.masked_where(~valid, elevation), extent=extent,
                   cmap="terrain", vmin=low, vmax=high)
    axes[1].imshow(np.ma.masked_where(~valid, slope), extent=extent,
                   cmap=ListedColormap(colors), norm=BoundaryNorm([0, 2, 5, 10, 91], 4))
    for ax, title in zip(axes, ["Bare-earth elevation", "Surface slope"]):
        boundary.boundary.plot(ax=ax, color="#2f3435", linewidth=.55)
        ax.set_title(title, fontweight="bold")
        ax.set_axis_off()
        ax.annotate("N", xy=(.95,.90), xytext=(.95,.77), xycoords="axes fraction",
                    ha="center", arrowprops={"arrowstyle":"->"})
        x, y = extent[0] + 100, extent[2] + 90
        ax.plot([x, x + 500], [y, y], color="#2f3435", linewidth=2)
        ax.text(x + 250, y + 50, "500 m", ha="center", fontsize=8)
    fig.suptitle("Goat Island Preserve | 1 m lidar terrain", fontsize=17, fontweight="bold")
    bar = fig.colorbar(axes[0].images[0], ax=axes[0], orientation="horizontal",
                       fraction=.05, pad=.05, extend="both", label="Elevation (m, NAVD88)")
    axes[1].legend(handles=[Patch(facecolor=c, label=n) for c,n in
                            zip(colors, ["<2°", "2–<5°", "5–<10°", "≥10°"])],
                   loc="upper center", bbox_to_anchor=(.5,-.02), ncol=4, frameon=False)
    fig.subplots_adjust(top=.89, bottom=.16, left=.025, right=.975, wspace=.06)
    fig.text(.5,.04,"USGS 3DEP Pecos–Dallas lidar, flown in 2019. Elevation colors use the parcel 2nd–98th percentiles.",
             ha="center", fontsize=9)
    fig.savefig(out / "lidar_terrain_map.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    metadata = {"source_urls": urls, "flight_year": 2019, "vertical_datum": "NAVD88 (GEOID12B)",
                "grid_m": 1, "coverage_pct": float(coverage * 100),
                "parcel_ids": boundary.parcel_ids.iloc[0].split(";"),
                "slope_method": "Centered elevation differences on the 1 m mosaic, before clipping",
                "elevation_display_percentiles_m": [float(low), float(high)],
                "elevation_m": {"min": float(elevation[valid].min()), "max": float(elevation[valid].max())},
                "slope_pct_area_below_2_deg": float(100 * np.mean(slope[valid] < 2))}
    (out / "lidar_terrain_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
