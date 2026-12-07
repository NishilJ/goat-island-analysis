"""External Chesapeake map-agreement test of the frozen Goat Island RF.

Prepare references without Earth Engine; extract predictors only after sign-in.
No training, feature selection, or threshold tuning occurs in this module.
"""
from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import json
import shutil
import time

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import box

SEED = 6379
YEAR = 2021
SAMPLES_PER_CLASS_SITE = 150
PROJECT = "stalwart-glider-279103"
GUIDE = "https://cicwebresources.blob.core.windows.net/docs/ScienceBase_UserGuide_2024ed%20.pdf"
RELEASE = "https://www.sciencebase.gov/catalog/item/66d099c9d34e98e8a924e574"
COUNTIES = {
    "prince_georges": "68011be0d4be0263cab0ff61",
    "dorchester": "68011bdcd4be0263cab0ff4c",
}
# Fixed before viewing predictions. No performance-based window selection.
SITES = [
    ("pg_south", "prince_georges", [-76.85, 38.73, -76.79, 38.79]),
    ("pg_north", "prince_georges", [-76.85, 38.94, -76.79, 39.00]),
    ("blackwater", "dorchester", [-76.17, 38.35, -76.11, 38.41]),
]
CLASSES = {11: "Open Water", 21: "Developed", 31: "Barren Land (Rock/Sand/Clay)",
           41: "Non-wetland forest", 52: "Low vegetation", 81: "Agriculture",
           90: "Woody Wetlands", 95: "Emergent Herbaceous Wetlands"}
NAMES = {
    10: "Tidal Waters", 11: "Lakes & Reservoirs", 12: "Riverine Ponds", 13: "Terrene Ponds",
    14: "Streams & Rivers", 15: "Bare Shore", 20: "Roads", 21: "Structures",
    22: "Other Impervious", 23: "Tree Canopy over Roads", 24: "Tree Canopy over Structures",
    25: "Tree Canopy over Other Impervious", 26: "Tree Canopy over Turf Grass",
    27: "Turf Grass", 28: "Bare Developed", 30: "Extractive Barren", 31: "Extractive Impervious",
    32: "Solar Arrays", 33: "Solar Field Barren", 34: "Solar Field Herbaceous",
    35: "Solar Field Shrubland", 36: "Suspended Succession Barren",
    37: "Suspended Succession Herbaceous", 38: "Suspended Succession Shrubland",
    40: "Forest", 41: "Forested, Other", 42: "Natural Succession Barren",
    43: "Natural Succession Herbaceous", 44: "Natural Succession Shrubland",
    45: "Harvested Forest Barren", 46: "Harvested Forest Herbaceous",
    50: "Riverine Wetlands Barren", 51: "Riverine Wetlands Herbaceous",
    52: "Riverine Wetlands Shrubland", 53: "Riverine Wetlands Forested Other",
    54: "Riverine Wetlands Forest", 55: "Riverine Wetlands Harvested Forest",
    60: "Terrene Wetlands Barren", 61: "Terrene Wetlands Herbaceous",
    62: "Terrene Wetlands Shrubland", 63: "Terrene Wetlands Forested Other",
    64: "Terrene Wetlands Forest", 65: "Terrene Wetlands Harvested Forest",
    70: "Tidal Wetlands Barren", 71: "Tidal Wetlands Herbaceous",
    72: "Tidal Wetlands Shrubland", 73: "Tidal Wetlands Forested Other",
    74: "Tidal Wetlands Forest", 75: "Tidal Wetlands Harvested Forest",
    80: "Cropland Barren", 81: "Cropland Herbaceous", 82: "Orchard/Vineyard Barren",
    83: "Orchard/Vineyard Herbaceous", 84: "Orchard/Vineyard Shrubland",
    85: "Pasture/Hay Barren", 86: "Pasture/Hay Herbaceous",
}
GROUPS = {11: [10, 11, 12, 13, 14], 21: [20, 21, 22, 27], 31: [15, 42],
          41: [40, 41], 52: [43, 44], 81: list(range(80, 87)),
          90: [52, 53, 54, 62, 63, 64, 72, 73, 74], 95: [51, 61, 71]}
CROSSWALK = {raw: target for target, raw_codes in GROUPS.items() for raw in raw_codes}
COLORS = {11: "#3269b5", 21: "#db574d", 31: "#b6a78b", 41: "#3d803d",
          52: "#b8cf67", 81: "#e6bb45", 90: "#087b77", 95: "#72c3cf"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def paths(root):
    root = Path(root).resolve()
    out = root / "goat_island_outputs/ml_land_cover/chesapeake_test"
    out.mkdir(parents=True, exist_ok=True)
    return root, out


def crosswalk_table():
    rows = []
    for raw, name in NAMES.items():
        target = CROSSWALK.get(raw)
        if target is not None:
            note = "Approximate class correspondence; different mapping definitions."
            if raw == 27:
                note = "Managed turf assigned to NLCD Developed/Open Space; raw NLCD 21 absent from training."
            if raw in [41, 53, 63, 73]:
                note = "Tree-canopy other includes small/isolated trees; not identical to NLCD forest minimum area."
        elif raw in [23, 24, 25, 26]:
            note = "Excluded: canopy over developed use has ambiguous cover/use correspondence."
        elif raw in [45, 46, 55, 65, 75]:
            note = "Excluded: harvested land has ambiguous current cover versus land use."
        elif raw in [50, 60, 70]:
            note = "Excluded: bare wetland substrate is not vegetated wetland."
        else:
            note = "Excluded: developed/extractive/solar/suspended use lacks an unambiguous NLCD cover match."
        rows.append({"chesapeake_code": raw, "chesapeake_name": name,
                     "model_class": target, "model_name": CLASSES.get(target), "reason": note})
    return pd.DataFrame(rows)


def reference_file(county, cache, seed_cache=None):
    import requests
    catalog = cache / f"{COUNTIES[county]}.json"
    if not catalog.exists():
        response = requests.get(f"https://www.sciencebase.gov/catalog/item/{COUNTIES[county]}?format=json", timeout=90)
        response.raise_for_status()
        dump(catalog, response.json())
    metadata = json.loads(catalog.read_text(encoding="utf-8"))
    record = next(f for f in metadata["files"] if f"_{YEAR}_" in f["name"] and f["name"].endswith(".tif"))
    path = cache / record["name"]
    if not path.exists() and seed_cache is not None:
        candidate = Path(seed_cache) / path.name
        if candidate.exists() and candidate.stat().st_size == record["size"]:
            shutil.copy2(candidate, path)
    if not path.exists() or path.stat().st_size != record["size"]:
        # `url` opens the manager UI; publishedS3Uri is the actual public raster.
        response = requests.get(record["publishedS3Uri"], stream=True, timeout=180)
        response.raise_for_status()
        partial = path.with_suffix(".partial")
        with partial.open("wb") as f:
            for block in response.iter_content(1024 * 1024):
                f.write(block)
        if partial.stat().st_size != record["size"]:
            raise RuntimeError(f"Incomplete reference download: {path.name}")
        with rasterio.open(partial) as src:
            if src.count != 1 or src.res != (1.0, 1.0):
                raise ValueError("Expected single-band 1 m reference")
        partial.replace(path)
    return path, {"catalog": metadata["link"]["url"] if isinstance(metadata.get("link"), dict) else f"https://www.sciencebase.gov/catalog/item/{COUNTIES[county]}",
                  "download": record["publishedS3Uri"], "file": path.name,
                  "bytes": path.stat().st_size, "sha256": sha(path), "reference_year": YEAR,
                  "date_evidence": "2024 Edition User Guide p.72: T3 analysis and NAIP both 2021 for Dorchester and Prince George's."}


def site_reference(path, bounds):
    with rasterio.open(path) as src:
        if src.res != (1.0, 1.0) or src.transform.b or src.transform.d:
            raise ValueError("Expected unrotated native 1 m reference grid")
        b = transform_bounds("EPSG:4326", src.crs, *bounds, densify_pts=21)
        w = from_bounds(*b, transform=src.transform)
        # Even native-grid offsets align each four-pixel block with a 2 m cell.
        col = int(np.floor(w.col_off / 2) * 2)
        row = int(np.floor(w.row_off / 2) * 2)
        width = int(np.ceil((w.col_off + w.width - col) / 2) * 2)
        height = int(np.ceil((w.row_off + w.height - row) / 2) * 2)
        window = Window(col, row, width, height)
        raw = src.read(1, window=window, boundless=True, fill_value=0)
        transform = src.window_transform(window)
        # Published ESRI:102039 is mathematically identical to EPSG:5070.
        # Use the EPSG identifier accepted by Earth Engine, without resampling.
        from pyproj import CRS
        if not CRS(src.crs).equals(CRS(5070), ignore_axis_order=True):
            raise ValueError("Unexpected reference projection; review grid alignment")
        crs = rasterio.crs.CRS.from_epsg(5070)
    unknown = sorted(set(np.unique(raw)) - set(NAMES) - {0, 255})
    if unknown:
        raise ValueError(f"Unrecognized Chesapeake codes: {unknown}")
    lut = np.full(256, 255, dtype="uint8")
    for k, v in CROSSWALK.items():
        lut[k] = v
    mapped = lut[raw]
    four = mapped.reshape(height // 2, 2, width // 2, 2).transpose(0, 2, 1, 3).reshape(height // 2, width // 2, 4)
    known = np.all(four != 255, axis=2)
    pure = known & np.all(four == four[:, :, :1], axis=2)
    reference = np.where(pure, four[:, :, 0], 255).astype("uint8")
    transform2 = transform * rasterio.Affine.scale(2, 2)
    # Use the exact specified geographic window, not its projected bounding envelope.
    poly = gpd.GeoSeries([box(*bounds)], crs=4326).to_crs(crs).iloc[0]
    from rasterio.features import geometry_mask
    inside = geometry_mask([poly.__geo_interface__], out_shape=reference.shape, transform=transform2, invert=True)
    reference[~inside] = 255
    audit = {"total_2m_cells": int(inside.sum()), "pure_mapped_cells": int((pure & inside).sum()),
             "mixed_mapped_cells": int((known & ~pure & inside).sum()),
             "excluded_or_nodata_cells": int((~known & inside).sum())}
    # Raw code areas include only cell centers within the fixed window.
    inside1 = geometry_mask([poly.__geo_interface__], out_shape=raw.shape, transform=transform, invert=True)
    unique, counts = np.unique(raw[inside1], return_counts=True)
    raw_counts = [{"chesapeake_code": int(k), "area_m2": int(v), "mapped_class": CROSSWALK.get(int(k))} for k, v in zip(unique, counts)]
    raw_four = raw.reshape(height // 2, 2, width // 2, 2).transpose(0, 2, 1, 3).reshape(height // 2, width // 2, 4)
    return reference, transform2, crs, audit, raw_counts, raw_four


def sample_reference(reference, transform, crs, site, raw_four):
    rng = np.random.default_rng(SEED + sum(site.encode()))
    records, population = [], []
    occupied = set()
    for code in CLASSES:
        candidates = np.flatnonzero(reference == code)
        population.append({"site": site, "class": code, "eligible_pure_cells": len(candidates)})
        # Random candidates, at most one per 30 m block across all classes/site.
        # This deliberately spaced design is not a simple random pixel sample.
        for flat in rng.permutation(candidates):
            row, col = np.unravel_index(flat, reference.shape)
            x, y = rasterio.transform.xy(transform, row, col)
            block = (int(np.floor(x / 30)), int(np.floor(y / 30)))
            if block in occupied:
                continue
            occupied.add(block)
            detail = sorted(set(int(v) for v in raw_four[row, col]))
            records.append({"sample_id": f"{site}_{row}_{col}", "site": site, "label": code,
                            "row": int(row), "col": int(col), "x": x, "y": y,
                            "chesapeake_codes_1m": "|".join(str(v) for v in detail),
                            "strict_semantic": not bool(set(detail) & {27, 41, 53, 63, 73}),
                            "block_30m": f"{site}_{block[0]}_{block[1]}",
                            "block_500m": f"{site}_{int(x//500)}_{int(y//500)}"})
            if sum(r["label"] == code for r in records) == SAMPLES_PER_CLASS_SITE:
                break
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError(f"No eligible reference points in {site}")
    coords = gpd.GeoSeries(gpd.points_from_xy(frame.x, frame.y), crs=crs).to_crs(4326)
    frame["longitude"], frame["latitude"] = coords.x, coords.y
    frame["crs"] = crs.to_string()
    return frame, population


def prepare(project_root, reference_cache=None):
    root, out = paths(project_root)
    cache = out / "reference"
    cache.mkdir(exist_ok=True)
    current = root / "goat_island_outputs/ml_land_cover/selected_model.joblib"
    frozen = out / "frozen_model.joblib"
    if not frozen.exists():
        shutil.copy2(current, frozen)
    if sha(current) != sha(frozen):
        raise RuntimeError("Saved model differs from the frozen test model. Review model version explicitly; test copy was not overwritten.")
    bundle = joblib.load(frozen)
    if len(bundle["features"]) != 18 or set(bundle["classes"]) != set(CLASSES):
        raise ValueError("Expected the existing eight-class, 18-predictor model")
    crosswalk_table().to_csv(out / "crosswalk.csv", index=False)
    county_files, sources = {}, {}
    for county in COUNTIES:
        county_files[county], sources[county] = reference_file(county, cache, reference_cache)
    all_points, populations, audits, raw_rows, site_meta = [], [], [], [], {}
    # Prove no intersection with any former training/model-selection region.
    previous = json.loads((current.parent / "run_manifest.json").read_text(encoding="utf-8"))
    for site, county, bounds in SITES:
        for region_id, split, old_bounds in previous["training_regions"]:
            if box(*bounds).intersects(box(*old_bounds)):
                raise ValueError(f"External site overlaps previous region {region_id}")
        ref, transform, crs, audit, raw_counts, raw_four = site_reference(county_files[county], bounds)
        profile = {"driver": "GTiff", "height": ref.shape[0], "width": ref.shape[1], "count": 1,
                   "dtype": "uint8", "crs": crs, "transform": transform, "nodata": 255, "compress": "deflate"}
        with rasterio.open(out / f"{site}_reference_2m.tif", "w", **profile) as dst:
            dst.write(ref, 1)
        points, population = sample_reference(ref, transform, crs, site, raw_four)
        all_points.append(points)
        populations.extend(population)
        audits.append({"site": site, **audit})
        raw_rows.extend({"site": site, **r} for r in raw_counts)
        site_meta[site] = {"county": county, "bounds_wgs84": bounds, "crs": crs.to_string(),
                           "transform_2m": list(transform)[:6], "shape": list(ref.shape)}
    points = pd.concat(all_points, ignore_index=True)
    points.to_csv(out / "reference_samples.csv", index=False)
    pd.DataFrame(populations).to_csv(out / "eligible_class_counts.csv", index=False)
    pd.DataFrame(audits).to_csv(out / "reference_coverage.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(out / "raw_reference_areas.csv", index=False)
    gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points.longitude, points.latitude), crs=4326).to_file(out / "reference_samples.geojson", driver="GeoJSON")
    manifest = {"prepared_utc": datetime.now(timezone.utc).isoformat(), "year": YEAR,
                "model_sha256": sha(frozen), "model_training_year": bundle["year"],
                "features": bundle["features"], "reference_release": RELEASE, "guide": GUIDE,
                "reference_sources": sources, "sites": site_meta, "seed": SEED,
                "quota_per_class_site": SAMPLES_PER_CLASS_SITE,
                "sampling": "Class-stratified random candidate order; one sample maximum per native 30 m block/site; eight-class-pure 2x2 native 1 m cells only.",
                "purity": "All four 1 m pixels map to the same model class; this is not a buffer from every boundary.",
                "overlap_check": "No overlap with previous training or selection-holdout rectangles.",
                "crosswalk_sha256": sha(out / "crosswalk.csv"),
                "sample_sha256": sha(out / "reference_samples.csv"),
                "limitations": ["External map agreement, not field truth or Goat Island accuracy.",
                                "Chesapeake is also a mapped product using NAIP and ancillary data; mapping errors and shared inputs remain.",
                                "2021 imagery and reference matched locally; frozen model was trained with 2022 inputs in other regions.",
                                "Sample-based precision and overall agreement depend on the stratified/spaced sample mix; not area-weighted map accuracy.",
                                "Pure-cell selection excludes ambiguous categories and mapped mixed/boundary cells; does not assess every 2 m cell.",
                                "Sample spacing reduces adjacent duplicates but does not remove spatial autocorrelation.",
                                "Coarser Sentinel-2 and terrain are not independently measured at 2 m.",
                                "Managed turf and small tree patches differ from NLCD class definitions; report strict semantic subset separately."]}
    dump(out / "test_manifest.json", manifest)
    print(f"Prepared {len(points):,} reference samples; frozen model {manifest['model_sha256'][:12]}", flush=True)
    print(points.groupby(["site", "label"]).size().unstack(fill_value=0).to_string(), flush=True)
    return out


def predictor_functions(root):
    """Reuse the existing processing definitions, without running any training cells."""
    import ee
    notebook = root / "notebooks/07_ML_Land_Cover.ipynb"
    doc = json.loads(notebook.read_text(encoding="utf-8"))
    nodes = []
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            nodes.extend(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ["clear_s2", "predictors"])
    if len(nodes) != 2:
        raise ValueError("Could not locate original predictor functions")
    namespace = {"ee": ee, "YEAR": YEAR, "SOIL_PATH": None, "gpd": gpd, "json": json}
    source = ast.unparse(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(source, str(notebook), "exec"), namespace)
    return namespace, hashlib.sha256(source.encode()).hexdigest()


def extract(project_root, ee_project=PROJECT):
    import ee
    root, out = paths(project_root)
    manifest = json.loads((out / "test_manifest.json").read_text(encoding="utf-8"))
    frozen = out / "frozen_model.joblib"
    if sha(frozen) != manifest["model_sha256"] or sha(out / "reference_samples.csv") != manifest["sample_sha256"]:
        raise ValueError("Frozen model or reference samples changed; review before testing")
    ee.Initialize(project=ee_project)  # User signs in explicitly; no Drive export.
    namespace, source_hash = predictor_functions(root)
    manifest["predictor_function_sha256"] = source_hash
    features = manifest["features"]
    points = pd.read_csv(out / "reference_samples.csv")
    cache = out / "predictor_samples"
    cache.mkdir(exist_ok=True)
    provenance = {}
    batches = []
    for site, site_meta in manifest["sites"].items():
        print(f"Extracting {site} ({YEAR})", flush=True)
        namespace["METRIC_CRS"] = site_meta["crs"]
        region = ee.Geometry.Rectangle(site_meta["bounds_wgs84"], geodesic=False)
        image, ids = namespace["predictors"](region)
        if image.bandNames().getInfo() != features:
            raise ValueError("Predictor names/order differ from the frozen model")
        ids["naip_dates_utc"] = ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(region).filterDate(f"{YEAR}-01-01", f"{YEAR+1}-01-01").aggregate_array("system:time_start").getInfo()
        provenance[site] = ids
        projection = ee.Projection(site_meta["crs"], site_meta["transform_2m"])
        subset = points.loc[points.site == site]
        # Explicit 2 m reference projection: sample exactly those output-cell centers.
        for offset in range(0, len(subset), 150):
            batch = subset.iloc[offset:offset + 150]
            signature = hashlib.sha256(json.dumps({"ids": ids, "source": source_hash,
                "samples": batch.sample_id.tolist(), "sample_sha": manifest["sample_sha256"],
                "projection": site_meta["transform_2m"], "features": features}, sort_keys=True).encode()).hexdigest()
            dest = cache / f"{site}_{offset:04d}.json"
            record = json.loads(dest.read_text()) if dest.exists() else {}
            if record.get("signature") != signature:
                fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.longitude, r.latitude]), {"sample_id": r.sample_id}) for r in batch.itertuples()])
                for attempt in range(3):
                    try:
                        response = image.select(features).sampleRegions(collection=fc, properties=["sample_id"], projection=projection, geometries=False, tileScale=4).getInfo()
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2)
                record = {"signature": signature, "rows": [f["properties"] for f in response["features"]]}
                dump(dest, record)
            batches.extend(record["rows"])
            print(f"  {min(offset + 150, len(subset))}/{len(subset)} requested", flush=True)
        dump(out / "imagery_provenance.json", provenance)
    values = pd.DataFrame(batches)
    if values.empty:
        raise RuntimeError("No valid predictor rows")
    if values.sample_id.duplicated().any():
        raise ValueError("Duplicate extracted sample IDs")
    result = points.merge(values, on="sample_id", how="left", validate="one_to_one")
    result["predictor_valid"] = np.isfinite(result[features].to_numpy(float)).all(axis=1)
    result.to_csv(out / "samples_with_predictors.csv", index=False)
    result.groupby(["site", "label"]).predictor_valid.agg(["size", "sum"]).rename(columns={"size": "requested", "sum": "valid"}).to_csv(out / "predictor_coverage.csv")
    manifest["extracted_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["predictor_samples_sha256"] = sha(out / "samples_with_predictors.csv")
    manifest["imagery_provenance"] = "imagery_provenance.json"
    dump(out / "test_manifest.json", manifest)
    return result


def evaluate(project_root):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    root, out = paths(project_root)
    manifest = json.loads((out / "test_manifest.json").read_text(encoding="utf-8"))
    model_path = out / "frozen_model.joblib"
    if sha(model_path) != manifest["model_sha256"]:
        raise ValueError("Frozen model hash changed")
    if sha(out / "reference_samples.csv") != manifest["sample_sha256"]:
        raise ValueError("Reference samples changed")
    if sha(out / "samples_with_predictors.csv") != manifest.get("predictor_samples_sha256"):
        raise ValueError("Predictor table is stale or changed; rerun extraction before evaluation")
    bundle = joblib.load(model_path)
    data = pd.read_csv(out / "samples_with_predictors.csv")
    valid = np.isfinite(data[bundle["features"]].to_numpy(float)).all(axis=1)
    test = data.loc[valid].copy()
    if test.empty:
        raise ValueError("No valid test rows")
    test["prediction"] = bundle["model"].predict(test[bundle["features"]])
    test["correct"] = test.label == test.prediction
    test.to_csv(out / "predictions.csv", index=False)
    labels = list(CLASSES)
    summary = []
    groups = [("all_samples", test)] + [(s, test.loc[test.site == s]) for s in manifest["sites"]]
    # Category-pure 2 m cells are primary. This extra subset removes categories most affected by use/cover definitions.
    strict = test.loc[test.strict_semantic.astype(str).str.lower().eq("true")]
    groups.append(("strict_semantic_subset", strict))
    for name, frame in groups:
        if frame.empty:
            continue
        report = classification_report(frame.label, frame.prediction, labels=labels, target_names=[CLASSES[c] for c in labels], output_dict=True, zero_division=0)
        table = pd.DataFrame([{"class": c, "class_name": CLASSES[c], **report[CLASSES[c]]} for c in labels])
        table.to_csv(out / f"{name}_class_report.csv", index=False)
        cm = confusion_matrix(frame.label, frame.prediction, labels=labels)
        pd.DataFrame(cm, index=pd.Index(labels, name="reference"), columns=labels).to_csv(out / f"{name}_confusion_matrix.csv")
        supported = sorted(set(frame.label))
        summary.append({"subset": name, "samples": len(frame), "reference_classes": len(supported),
                        "sample_agreement": accuracy_score(frame.label, frame.prediction),
                        "macro_f1_supported_classes": f1_score(frame.label, frame.prediction, labels=supported, average="macro", zero_division=0),
                        "macro_f1_all_8": f1_score(frame.label, frame.prediction, labels=labels, average="macro", zero_division=0)})
        if name == "all_samples":
            fig, ax = plt.subplots(figsize=(10, 8))
            normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            short = ["Water", "Developed", "Barren", "Forest", "Low veg.", "Agriculture", "Woody wet.", "Herb. wet."]
            ax.set(xticks=range(8), yticks=range(8), xticklabels=short, yticklabels=short,
                   xlabel="Frozen model prediction", ylabel="Chesapeake reference", title="Chesapeake external test · 2021\nRow-normalized agreement on sampled pure 2 m cells")
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            for i in range(8):
                for j in range(8):
                    ax.text(j, i, f"{normalized[i,j]:.0%}\n({cm[i,j]})", ha="center", va="center", fontsize=8,
                            color="white" if normalized[i,j] > .5 else "black")
            fig.colorbar(im, ax=ax, label="Share of reference class")
            fig.tight_layout()
            fig.savefig(out / "confusion_matrix.png", dpi=180)
            plt.close(fig)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    # Same point sample, same legend, no interpolation into an invented full prediction map.
    cmap = ListedColormap([COLORS[c] for c in labels])
    index = {c: i for i, c in enumerate(labels)}
    fig, axes = plt.subplots(len(manifest["sites"]), 2, figsize=(12, 15), squeeze=False)
    for row, site in enumerate(manifest["sites"]):
        subset = test.loc[test.site == site]
        for col, field in enumerate(["label", "prediction"]):
            ax = axes[row, col]
            ax.scatter(subset.x / 1000, subset.y / 1000, c=subset[field].map(index), cmap=cmap, vmin=-.5, vmax=7.5, s=9)
            ax.set_aspect("equal")
            site_name = {"pg_south": "Prince George's south", "pg_north": "Prince George's north", "blackwater": "Blackwater"}[site]
            ax.set(title=f"{site_name} · {'Reference' if col == 0 else 'Prediction'}",
                   xlabel="Albers easting (km)", ylabel="Albers northing (km)")
            ax.ticklabel_format(useOffset=False, style="plain")
    fig.suptitle("Chesapeake: reference versus frozen model at sampled 2 m cells\n2021 imagery · stratified, spaced sample · points do not represent a continuous map", fontsize=13)
    fig.legend(handles=[Patch(facecolor=COLORS[c], label=CLASSES[c]) for c in labels], loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .95))
    fig.savefig(out / "reference_vs_prediction.png", dpi=180)
    plt.close(fig)
    if sha(model_path) != manifest["model_sha256"]:
        raise RuntimeError("Model unexpectedly changed")
    manifest["evaluated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["model_unchanged_after_test"] = True
    dump(out / "test_manifest.json", manifest)
    print(metrics.to_string(index=False), flush=True)
    return metrics
