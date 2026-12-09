"""Map three Goat Island imagery vintages with the frozen refinement model."""

import argparse
from contextlib import ExitStack
import hashlib
from itertools import pairwise
import json
import math
from pathlib import Path
import sys
import time

import ee
import geopandas as gpd
import joblib
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.plot import plotting_extent
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window
import requests

import ml_land_cover_refinement as refinement


YEARS = (2018, 2020, 2022)
CLASSES = {code: name for code, name in refinement.CLASSES.items() if code != 95}
CLASSES[90] = "Wetlands"
ACRES = 4 / 4046.8564224
NODATA = 255


def historical_tiles(refresh, root, cache, year, roi, base, mask):
    namespace, recipe_hash = refresh.predictor_namespace(root)
    namespace["YEAR"] = year
    image, sources = namespace["predictors"](roi)
    bands = refinement.BASE[:-2]
    if image.bandNames().getInfo() != refinement.BASE:
        raise ValueError("Unexpected base predictor schema")
    export = image.select(bands).clip(roi).unmask(-9999, False)
    signature = hashlib.sha256(json.dumps([
        export.serialize(), list(base.transform), base.shape, recipe_hash,
    ]).encode()).hexdigest()[:16]
    folder = cache / f"base_{year}_{signature}"
    folder.mkdir(exist_ok=True)
    values = np.full((len(bands), *base.shape), -9999, dtype="float32")
    for row in range(0, base.height, 512):
        for col in range(0, base.width, 512):
            height, width = min(512, base.height - row), min(512, base.width - col)
            rows, cols = slice(row, row + height), slice(col, col + width)
            if not mask[rows, cols].any():
                continue
            transform = base.transform * rasterio.Affine.translation(col, row)
            print(f"{year} imagery tile at row {row}, column {col}", flush=True)
            values[:, rows, cols] = refresh.download_window(
                export, transform, width, height, bands, folder / f"{row}_{col}.tif"
            )
    return values, sources


def auxiliary_tiles(cache, year, roi, base):
    crs = "EPSG:5070"
    xmin, ymin, xmax, ymax = transform_bounds(base.crs, crs, *base.bounds, densify_pts=21)
    left, bottom = math.floor(xmin / 10) * 10, math.floor(ymin / 10) * 10
    right, top = math.ceil(xmax / 10) * 10, math.ceil(ymax / 10) * 10
    width, height = (right - left) // 10, (top - bottom) // 10
    transform = rasterio.Affine(10, 0, left, 0, -10, top)
    image = (refinement.auxiliary_image(year, roi.buffer(100))
             .reproject(ee.Projection(crs).atScale(10)).clip(roi.buffer(40)).unmask(-9999))
    # Keep the original band groups, including the water band in the first group.
    bands = [refinement.WATER, *refinement.EMBEDDINGS]
    for start in range(0, len(bands), 16):
        group = bands[start:start + 16]
        export = image.select(group)
        signature = hashlib.sha256(json.dumps([
            export.serialize(), list(transform), width, height,
        ]).encode()).hexdigest()[:16]
        path = cache / f"aux_{year}_{start}_{signature}.tif"
        if not path.exists():
            print(f"{year} auxiliary bands {start + 1}–{start + len(group)}", flush=True)
            for attempt in range(3):
                try:
                    url = export.getDownloadURL({
                        "crs": crs, "crs_transform": list(transform)[:6],
                        "dimensions": [width, height], "format": "GEO_TIFF",
                    })
                    response = requests.get(url, timeout=180)
                    response.raise_for_status()
                    partial = path.with_suffix(".partial")
                    partial.write_bytes(response.content)
                    with rasterio.open(partial) as src:
                        if (src.shape != (height, width) or src.count != len(group)
                                or src.crs.to_string() != crs
                                or not src.transform.almost_equals(transform)):
                            raise ValueError("Unexpected auxiliary raster grid")
                    partial.replace(path)
                    break
                except (ee.EEException, requests.RequestException):
                    if attempt == 2:
                        raise
                    time.sleep(3 * (attempt + 1))
        yield path, group


def soil_attributes(source, base):
    polygons = gpd.read_file(source / "soils/goat_soils.gpkg", layer="soil_units").to_crs(base.crs)
    grid = rasterize(
        [(geometry, int(key)) for geometry, key in zip(polygons.geometry, polygons.mukey)],
        out_shape=base.shape, transform=base.transform, fill=0, dtype="int32",
    )
    rows = json.loads((source / "soils/local_sda_attributes.json").read_text())["rows"]
    attributes = pd.DataFrame(rows).rename(columns={
        "hydclprs": "hydric_pct", "pondfreqprs": "ponding_pct",
        "drclassdcd": "drainage_class", "flodfreqdcd": "soil_flood_frequency",
    })
    attributes.mukey = attributes.mukey.astype(str)
    attributes = attributes.set_index("mukey")
    for field in refinement.SOIL_NUMERIC:
        attributes[field] = pd.to_numeric(attributes[field], errors="coerce")
    for field in refinement.SOIL_CATEGORICAL:
        attributes[field] = attributes[field].replace({"": np.nan, None: np.nan})
    return grid, attributes


def predict(base, model, features, mask, soils, values, auxiliary, water=None):
    grid, attributes = soils
    classes = np.full(base.shape, NODATA, dtype="uint8")
    if water is None:
        water = np.full(base.shape, np.nan, dtype="float32")
        read_water = True
    else:
        read_water = False
    with ExitStack() as stack:
        groups = []
        for path, bands in auxiliary:
            source = stack.enter_context(rasterio.open(path))
            vrt = stack.enter_context(WarpedVRT(
                source, crs=base.crs, transform=base.transform, width=base.width,
                height=base.height, src_nodata=-9999, nodata=-9999,
            ))
            groups.append((vrt, bands))
        for row in range(0, base.height, 96):
            height = min(96, base.height - row)
            rows = slice(row, row + height)
            window = Window(0, row, base.width, height)
            valid = mask[rows]
            if not valid.any():
                continue
            original = base.read(window=window)
            block = original if values is None else np.concatenate(
                (values[:, rows], original[-2:]), axis=0,
            )
            block = block[:, valid]
            if not (np.isfinite(block) & (block != -9999)).all():
                raise ValueError(f"Missing base predictors starting at row {row}")
            columns = dict(zip(refinement.BASE, block))
            keys = pd.Series(grid[rows][valid].astype(str))
            for field in (*refinement.SOIL_NUMERIC, *refinement.SOIL_CATEGORICAL):
                columns[field] = keys.map(attributes[field]).to_numpy()
            for vrt, bands in groups:
                for field, band in zip(bands, vrt.read(window=window)):
                    if field == refinement.WATER:
                        if read_water:
                            water[rows] = band
                        continue
                    columns[field] = band[valid]
            columns[refinement.WATER] = water[rows][valid]
            data = pd.DataFrame(columns, columns=features)
            aux = data[[refinement.WATER, *refinement.EMBEDDINGS]].to_numpy()
            if not (np.isfinite(aux) & (aux != -9999)).all():
                raise ValueError(f"Missing auxiliary predictors starting at row {row}")
            for start in range(0, len(data), 30000):
                if start == 0:
                    predictions = []
                predictions.append(model.predict(data.iloc[start:start + 30000]))
            classes[rows][valid] = np.concatenate(predictions)
    return classes, water


def report(output, maps, mask, outline, base):
    area_rows, transitions, summaries = [], [], []
    for year, image in maps.items():
        for code, name in CLASSES.items():
            count = int(np.count_nonzero(image == code))
            area_rows.append(dict(year=year, class_code=code, land_cover=name, pixels=count,
                                  acres=count * ACRES, percent=100 * count / mask.sum()))
    for start, end in [*pairwise(YEARS), (YEARS[0], YEARS[-1])]:
        previous, current = maps[start][mask], maps[end][mask]
        changed = int(np.count_nonzero(previous != current))
        summaries.append(dict(start_year=start, end_year=end, changed_acres=changed * ACRES,
                              changed_percent=100 * changed / mask.sum()))
        for a in CLASSES:
            for b in CLASSES:
                count = int(np.count_nonzero((previous == a) & (current == b)))
                transitions.append(dict(start_year=start, end_year=end, from_class=CLASSES[a],
                                        to_class=CLASSES[b], pixels=count, acres=count * ACRES))
    pd.DataFrame(area_rows).to_csv(output / "class_areas.csv", index=False)
    pd.DataFrame(transitions).to_csv(output / "class_transitions.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "change_summary.csv", index=False)
    codes = sorted(CLASSES)
    cmap = ListedColormap([refinement.COLORS[code] for code in codes])
    norm = BoundaryNorm([*codes, codes[-1] + 1], cmap.N)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    for axis, (year, image) in zip(axes, maps.items()):
        axis.imshow(np.ma.masked_where(~mask, image), extent=plotting_extent(base),
                    cmap=cmap, norm=norm, interpolation="nearest")
        outline.boundary.plot(ax=axis, color="#292f35", linewidth=0.45)
        axis.set_title(str(year), fontweight="bold")
        axis.set_axis_off()
    left, bottom, _, _ = base.bounds
    axes[0].plot([left + 100, left + 1100], [bottom + 110, bottom + 110], color="#292f35")
    axes[0].text(left + 600, bottom + 150, "1 km", ha="center", fontsize=8)
    axes[-1].text(0.95, 0.90, "↑ N", transform=axes[-1].transAxes, ha="center")
    fig.suptitle("Goat Island Preserve | Modeled land cover", fontsize=16, fontweight="bold")
    fig.legend(handles=[Patch(color=refinement.COLORS[c], label=CLASSES[c]) for c in codes],
               loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / "land_cover_comparison.png", dpi=220)
    plt.close(fig)


def run(root):
    sys.path.insert(0, str(root / "notebooks"))
    import ml_land_cover_refresh as refresh

    source = root / "goat_island_outputs/ml_land_cover_v2"
    output = source / "temporal_2018_2022"
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    selection = json.loads((source / "selection.json").read_text())
    model_path = source / selection["model_file"]
    if refinement.sha(model_path) != selection["model_sha256"]:
        raise ValueError("Selected model differs from the frozen 2022 model")
    artifact = joblib.load(model_path)
    model, features = artifact["model"], artifact["features"]
    if len(features) != 87:
        raise ValueError("Expected the frozen 87-predictor model")
    ee.Initialize(project=refinement.EE_PROJECT)
    geographic = gpd.read_file(root / "goat_island_outputs/preserve_boundary.geojson").to_crs(4326)
    roi = ee.Geometry(json.loads(json.dumps(geographic.geometry.union_all().__geo_interface__)))
    baseline = root / "goat_island_outputs/ml_land_cover"
    with rasterio.open(baseline / "goat_predictors_2022_2m.tif") as base:
        outline = geographic.to_crs(base.crs)
        mask = geometry_mask([outline.geometry.union_all().__geo_interface__], base.shape,
                             base.transform, invert=True)
        soils = soil_attributes(source, base)
        original_sources = json.loads((baseline / "run_manifest.json").read_text(encoding="utf-8"))
        provenance = {2022: original_sources["imagery_provenance"]["goat_island"]}
        maps = {}
        water = None
        for year in (2022, 2018, 2020):
            print(f"Processing {year}", flush=True)
            values = None
            if year != 2022:
                values, provenance[year] = historical_tiles(refresh, root, cache, year, roi, base, mask)
            embeddings = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
                          .filterBounds(roi.buffer(100)).filterDate(f"{year}-01-01", f"{year + 1}-01-01"))
            provenance[year]["embedding_ids"] = embeddings.aggregate_array("system:index").getInfo()
            year_map, water = predict(base, model, features, mask, soils, values,
                                      auxiliary_tiles(cache, year, roi, base), water)
            del values
            if not np.array_equal(year_map != NODATA, mask):
                raise ValueError(f"Coverage differs from parcel mask in {year}")
            if year == 2022:
                with rasterio.open(source / "land_cover_2022_2m.tif") as saved:
                    if (saved.crs != base.crs or saved.transform != base.transform
                            or not np.array_equal(saved.read(1), year_map)):
                        raise ValueError("2022 reproduction differs from the published baseline")
            year_map[year_map == 95] = 90
            maps[year] = year_map
            profile = dict(base.profile, count=1, dtype="uint8", nodata=NODATA, compress="deflate")
            with rasterio.open(output / f"land_cover_{year}_2m.tif", "w", **profile) as dst:
                dst.write(year_map, 1)
                dst.write_colormap(1, {c: tuple(bytes.fromhex(refinement.COLORS[c][1:])) + (255,)
                                       for c in CLASSES} | {NODATA: (0, 0, 0, 0)})
        report(output, {year: maps[year] for year in YEARS}, mask, outline, base)
        refinement.dump(output / "manifest.json", {
            "model_sha256": selection["model_sha256"], "model_refitted": False,
            "baseline_2022_reproduced_pixel_for_pixel": True, "imagery": provenance,
            "static_predictors": [*refinement.BASE[-2:], *refinement.SOIL_NUMERIC,
                                  *refinement.SOIL_CATEGORICAL, refinement.WATER],
            "crs": base.crs.to_string(), "transform": list(base.transform)[:6],
            "shape": base.shape, "valid_pixels_each_year": int(mask.sum()),
            "reporting_classes": CLASSES, "wetlands_merge": {"95": 90},
            "interpretation": "Mapped transitions are candidate changes without dated reference validation.",
        })
    print(f"Completed {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
