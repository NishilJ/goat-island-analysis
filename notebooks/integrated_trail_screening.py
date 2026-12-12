"""Screen trail concepts using the published environmental and community analyses."""
from pathlib import Path
import json

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.plot import plotting_extent
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from shapely import covers, linestrings, points, prepare
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points


def run(root, destination=None):
    data = Path(root) / "goat_island_outputs"
    output = Path(destination) if destination else data / "trail_screening/integrated"
    output.mkdir(parents=True, exist_ok=True)
    environment = data / "environmental_constraints/trail_suitability"
    social = data / "community_access"
    boundary = gpd.read_file(data / "preserve_boundary.geojson")
    parcels = set(boundary.parcel_ids.iloc[0].split(";"))
    for folder in (environment, social):
        metadata = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        if set(metadata["parcel_ids"]) != parcels:
            raise ValueError(f"Refresh the boundary inputs in {folder}.")
    with rasterio.open(environment / "trail_suitability_10m.tif") as src:
        classes = src.read(1)
        grid = dict(crs=src.crs, transform=src.transform, height=src.height, width=src.width)
        extent = plotting_extent(src)
    def read_layer(name):
        return gpd.read_file(data / name).to_crs(grid["crs"])

    boundary = boundary.to_crs(grid["crs"])
    preserve = boundary.geometry.union_all()
    entrances = read_layer("community_access/entrances.geojson")
    communities = read_layer("community_access/community_access.geojson")
    gaps = read_layer("community_access/parcel_gaps.geojson")
    paths = read_layer("trail_screening/existing_mapped_paths.geojson")
    roads = read_layer("trail_screening/osm_access_lines.geojson")
    roads = roads[roads.highway.isin(["primary", "tertiary", "secondary", "residential",
                                     "unclassified", "construction", "service"])]
    with rasterio.open(data / "terrain/lidar_terrain_1m.tif") as source, WarpedVRT(
        source, **grid, resampling=Resampling.average,
    ) as lidar:
        elevation = lidar.read(1, masked=True).filled(np.nan)
    slough = read_layer("hydrography/parsons_slough.geojson").geometry.union_all()
    river = read_layer("community_access/road_access_trinity_river.geojson").geometry.union_all()
    channels = geometry_mask([slough, river], classes.shape, grid["transform"],
                             all_touched=True, invert=True)
    eligible = np.isin(classes, [1, 2, 3, 7, 8]) & np.isfinite(elevation) & ~channels
    restricted = paths.access.isin(["no", "private"]) | paths.foot.isin(["no", "private"])
    paths = paths.loc[~restricted]
    near_path = geometry_mask(paths.buffer(15), classes.shape, grid["transform"], invert=True)
    cost = np.ones(classes.shape)
    for code, weight in {1: 1, 2: 2, 3: 4, 7: 7, 8: 10}.items():
        cost[classes == code] = weight
    cost[near_path] *= .85
    rows, cols = np.where(eligible)
    index = np.full(classes.shape, -1)
    index[rows, cols] = np.arange(len(rows))
    x, y = rasterio.transform.xy(grid["transform"], rows, cols)
    coords = np.column_stack([x, y])
    starts, ends, weights = [], [], []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = (slice(max(0, -dr), min(classes.shape[0], classes.shape[0]-dr)),
             slice(max(0, -dc), min(classes.shape[1], classes.shape[1]-dc)))
        b = (slice(max(0, dr), min(classes.shape[0], classes.shape[0]+dr)),
             slice(max(0, dc), min(classes.shape[1], classes.shape[1]+dc)))
        length = 10 * np.hypot(dr, dc)
        ok = eligible[a] & eligible[b] & (np.abs(elevation[a] - elevation[b]) <= .20 * length)
        if dr and dc:
            ok &= eligible[1:, :-1] & eligible[:-1, 1:] if dc > 0 else eligible[1:, 1:] & eligible[:-1, :-1]
        starts.append(index[a][ok])
        ends.append(index[b][ok])
        weights.append(length * (cost[a][ok] + cost[b][ok]) / 2)
    a, b, weight = map(np.concatenate, (starts, ends, weights))
    prepare(preserve)
    within = covers(preserve, linestrings(np.stack((coords[a], coords[b]), axis=1)))
    a, b, weight = a[within], b[within], weight[within]
    graph = coo_matrix((np.r_[weight, weight], (np.r_[a, b], np.r_[b, a])),
                       shape=(len(rows), len(rows))).tocsr()
    _, components = connected_components(graph, directed=False)
    floodway = read_layer("flooding/mapped_floodways.geojson").geometry.union_all()
    with rasterio.open(social / "preserve_road_access_10m.tif") as source, WarpedVRT(
        source, **grid, resampling=Resampling.nearest,
    ) as road_access:
        road_distance = road_access.read(1, masked=True).filled(np.nan)
    records = []
    for gate in entrances.itertuples():
        component_part = min(preserve.geoms, key=gate.geometry.distance)
        point = nearest_points(gate.geometry, component_part)[1]
        offsets = np.linalg.norm(coords - [point.x, point.y], axis=1)
        candidates = np.flatnonzero((offsets <= 100) & covers(component_part, points(coords)))
        if not len(candidates):
            raise ValueError(f"No routable cell near {gate.gate}")
        sizes = np.bincount(components)
        start = min(candidates, key=lambda idx: (-sizes[components[idx]], offsets[idx]))
        distance, pred = dijkstra(graph, indices=start, return_predecessors=True)
        reachable = np.flatnonzero(np.isfinite(distance))
        end = reachable[np.argmax(np.linalg.norm(coords[reachable] - coords[start], axis=1))]
        nodes = [end]
        while nodes[-1] != start:
            nodes.append(int(pred[nodes[-1]]))
        nodes = np.array(nodes[::-1])
        line = LineString(coords[nodes])
        segment_m = np.linalg.norm(np.diff(coords[nodes], axis=0), axis=1)
        levels = classes[rows[nodes], cols[nodes]]
        high = np.isin(levels, [3, 7, 8]).astype(float)
        grades = 100 * np.abs(np.diff(elevation[rows[nodes], cols[nodes]])) / segment_m
        drive = communities[f"drive_{gate.gate}"].le(15)
        record = {"connection": gate.gate, "length_m": line.length,
                  "high_constraint_m": float(np.dot(segment_m, (high[:-1]+high[1:])/2)),
                  "max_modeled_grade_pct": grades.max(),
                  "near_mapped_path_pct": 100 * near_path[rows[nodes], cols[nodes]].mean(),
                  "floodway_m": line.intersection(floodway).length,
                  "road_reference_to_route_m": gate.geometry.distance(Point(coords[start])),
                  "modeled_road_proximity_at_start_m": float(road_distance[rows[start], cols[start]]),
                  "drive_15min_population": int(communities.total_pop[drive].sum()),
                  "drive_15min_higher_need_population": int(communities.total_pop[drive & communities.higher_need].sum()),
                  "walk_60min_population": int(communities.total_pop[communities[f"walk_{gate.gate}"].le(60)].sum()),
                  "bike_30min_population": int(communities.total_pop[communities[f"bike_{gate.gate}"].le(30)].sum()),
                  "geometry": line}
        records.append(record)
    routes = gpd.GeoDataFrame(records, crs=grid["crs"])
    assert routes.geometry.map(lambda line: preserve.buffer(0.1).covers(line)).all()
    routes.to_crs(4326).to_file(output / "candidate_alignments.geojson", driver="GeoJSON")
    routes.drop(columns="geometry").to_csv(output / "candidate_route_summary.csv", index=False)
    gaps.to_crs(4326).to_file(output / "parcel_connection_gaps.geojson", driver="GeoJSON")
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["white", "#a6cd75", "#f3d583", "#edaa75", "#4688b5", "white",
              "#c0c3c8", "#c66755", "#843343"]
    ax.imshow(np.ma.masked_equal(classes, 0), extent=extent, cmap=ListedColormap(colors),
              vmin=-.5, vmax=8.5, interpolation="nearest")
    roads.plot(ax=ax, color="#aaaeb5", linewidth=.8)
    boundary.boundary.plot(ax=ax, color="#4a4c50", linewidth=.6)
    paths.plot(ax=ax, color="#495760", linestyle="--", linewidth=.65, zorder=3)
    gaps.plot(ax=ax, color="#25272c", linestyle=":", linewidth=1.7, zorder=5)
    legend = []
    for label, color in [("west", "#092b60"), ("east", "#60266b")]:
        routes[routes.connection == label].plot(ax=ax, color=color, linewidth=2.6, zorder=4)
        legend.append(Line2D([], [], color=color, lw=2.6, label=f"{label.title()} trail concept"))
    xmin, ymin, xmax, ymax = preserve.bounds
    ax.set(xlim=(xmin-220, xmax+220), ylim=(ymin-260, ymax+230))
    ax.set_axis_off()
    legend.extend([
        Line2D([], [], color="#495760", linestyle="--", label="Existing mapped path"),
        Line2D([], [], color="#25272c", linestyle=":", label="Parcel gap"),
        Patch(color=colors[2], label="Conditional suitability"),
        Patch(color=colors[8], label="Multiple high constraints"),
        Patch(color=colors[4], label="Mapped water"),
    ])
    ax.legend(handles=legend, loc="lower left", frameon=False, ncol=2, fontsize=8)
    ax.set_title("Goat Island Preserve | Integrated trail screening", fontsize=17)
    fig.text(.5,.04,"Darker warm colors show more overlapping constraints. Road and path data © OpenStreetMap contributors.",
             ha="center", fontsize=9)
    fig.savefig(output / "integrated_trail_screening.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (output / "manifest.json").write_text(json.dumps({
        "parcel_ids": sorted(parcels),
        "inputs": ["Published NLCD-based environmental trail suitability", "1 m lidar elevation averaged to 10 m",
                   "Mapped paths, Trinity River and Parsons Slough", "Road-proximity raster, community access routes and ACS results"],
        "routing": "Least-cost path to the farthest reachable interior cell. Classes 1, 2, 3, 7, 8 cost 1, 2, 4, 7, 10 per meter. Eligible mapped paths get a 15% cost reduction.",
        "crossings": "Water and mapped channel cells excluded. No diagonal corner cutting. Elevation steps greater than 20% excluded. Exact access connection and crossing feasibility require field review.",
        "social": "Whole block-group population associated with the approach serving each route. Counts are scenario estimates and may overlap across routes.",
        "parcel_gaps_m": gaps.gap_m.tolist(),
    }, indent=2), encoding="utf8")
    return routes.drop(columns="geometry")
