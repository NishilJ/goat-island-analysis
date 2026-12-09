"""Compare access to Goat Island from 2024 ACS block groups using local OSM edges."""
import argparse
import gzip
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points


CRS = "EPSG:26914"
ROAD_SPEED = {"motorway": 95, "trunk": 80, "primary": 65, "secondary": 55,
              "tertiary": 45, "unclassified": 35, "residential": 30,
              "living_street": 15, "service": 15}
MODES = ["drive", "walk", "bike"]
SCENARIOS = ["west", "east", "dual"]


def communities(root, data, catchment, inputs, buildings):
    acs = gpd.read_file(data / "Community Road Access model/census_access_need.geojson").to_crs(CRS)
    acs["GEOID"] = acs.STATE + acs.COUNTY + acs.TRACT + acs.BLOCK_GROUP
    census = gpd.read_file(inputs / "block_groups_2024.geojson").to_crs(CRS)
    census = census[census.intersects(catchment)]
    if set(census.GEOID) != set(acs.GEOID):
        raise ValueError("Refresh ACS values for the corrected Census geography.")
    groups = census.merge(acs.drop(columns="geometry"), on="GEOID", validate="one_to_one")
    expected = .30 * groups.s_pop + .30 * groups.s_inc + .20 * groups.s_veh + .20 * groups.s_demo
    if not np.allclose(groups.need_score, expected, atol=.0051):
        raise ValueError("The source community-need score no longer matches its recorded weights.")
    groups["higher_need"] = groups.need_score >= groups.need_score.median()
    groups["no_vehicle_hh"] = groups.B25044_003E + groups.B25044_010E
    groups["origin"] = gpd.points_from_xy(groups.INTPTLON.astype(float), groups.INTPTLAT.astype(float),
                                           crs=4326).to_crs(CRS)
    # Preserve tract statistics as context, without counting shared ACS indicators twice.
    folder = root / "ACS-community-deveopment/ACS-community-deveopment/data"
    tracts = gpd.read_file(folder / "dallas_county_tracts.gpkg").to_crs(CRS)
    tracts = tracts[tracts.intersects(catchment)].copy()
    stats = pd.read_csv(folder / "dallas_county_acs2022.csv", dtype={"geoid": str})
    tracts = tracts.merge(stats, left_on="GEOID", right_on="geoid", validate="one_to_one", how="left")
    tracts["poverty_pct"] = 100 * tracts.poverty_below / tracts.poverty_total.replace(0, np.nan)
    tracts["geometry"] = tracts.intersection(catchment)
    footprints = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*buildings), crs=4326)).to_crs(CRS)
    footprints = footprints[footprints.within(catchment)]
    joins = gpd.sjoin(footprints, tracts[["GEOID", "geometry"]], predicate="within")
    tracts["mapped_buildings"] = tracts.GEOID.map(joins.GEOID.value_counts()).fillna(0).astype(int)
    tracts["mapped_buildings_km2"] = tracts.mapped_buildings / (tracts.area / 1e6)
    return groups, tracts[["GEOID", "poverty_pct", "mapped_buildings", "mapped_buildings_km2", "geometry"]]


def allowed(tags, mode):
    highway = tags["highway"]
    if highway in {"construction", "proposed", "planned", "abandoned", "raceway", "platform",
                   "rest_area", "services", "bus_stop", "busway", "corridor", "elevator"}:
        return False
    if tags.get("area") == "yes" or tags.get("service") in {"driveway", "parking_aisle"}:
        return False
    keys = {"walk": ["foot", "access"], "bike": ["bicycle", "vehicle", "access"],
            "drive": ["motorcar", "motor_vehicle", "vehicle", "access"]}[mode]
    access = next((tags[k] for k in keys if k in tags), "")
    if access in {"private", "no", "customers", "delivery", "permit", "agricultural", "forestry"}:
        return False
    road = highway.removesuffix("_link")
    if mode == "drive":
        return road in ROAD_SPEED
    if road in {"trunk", "motorway"}:
        return False
    if mode == "bike" and highway in {"footway", "steps", "pedestrian"}:
        return tags.get("bicycle") in {"yes", "designated", "permissive"}
    if mode == "walk" and highway == "cycleway" and "foot" not in tags:
        return False
    return road in ROAD_SPEED or highway in {"path", "track", "footway", "cycleway", "steps", "pedestrian"}


def read_network(path):
    buildings, roads, nodes = [], [], {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)
            if "building" in item:
                buildings.append(item["building"])
                continue
            if len(item["nodes"]) < 2:
                continue
            refs = []
            for key, lon, lat in item["nodes"]:
                nodes[key] = (lon, lat)
                refs.append(key)
            roads.append((refs, item["tags"]))
    project = Transformer.from_crs(4326, CRS, always_xy=True)
    x, y = project.transform(*zip(*nodes.values()))
    return buildings, roads, dict(zip(nodes, zip(x, y)))


def choose_gates(roads, coords, data, parcel):
    parking = gpd.read_file(data / "trail_screening/dorba_reference_points.geojson").to_crs(CRS)
    west = parking.loc[parking.reference.str.contains("parking", case=False), "geometry"].iloc[0]
    east_tract = gpd.read_file(data / "selected_project_parcels.geojson").to_crs(CRS)
    east_tract = east_tract.loc[east_tract.Parcel_Num.astype(str) == "65055362010020100", "geometry"].iloc[0]
    candidates = []
    for refs, tags in roads:
        if (tags.get("name") != "South Belt Line Road" or not allowed(tags, "drive")
                or tags.get("bridge") == "yes"):
            continue
        road = LineString([coords[key] for key in refs])
        if road.distance(east_tract) > 75:
            continue
        for distance in np.arange(0, road.length, 10):
            road_point = road.interpolate(distance)
            if road_point.distance(east_tract) <= 50:
                candidates.append(road_point)
    if not candidates:
        raise ValueError("No eligible Belt Line frontage found")
    with rasterio.open(data / "environmental_constraints/trail_suitability/trail_suitability_10m.tif") as src:
        raster = src.read(1)
        def screen(point):
            disk = point.buffer(100)
            mask = geometry_mask([disk], src.shape, src.transform, invert=True)
            cells = raster[mask & (raster != 0)]
            return {"land_review_acres": float(np.isin(cells, [1, 2]).sum() * 100 / 4046.8564224),
                    "water_acres": float((cells == 4).sum() * 100 / 4046.8564224),
                    "high_constraint_acres": float(np.isin(cells, [3, 7, 8]).sum() * 100 / 4046.8564224),
                    "parcel_offset_m": float(point.distance(parcel))}
        east = max(candidates, key=lambda pt: (screen(pt)["land_review_acres"], -pt.distance(east_tract)))
        rows = [{"gate": name, "geometry": pt, **screen(pt)} for name, pt in zip(["west", "east"], [west, east])]
    return gpd.GeoDataFrame(rows, crs=CRS)


def parcel_gaps(boundary, gates):
    parts = list(boundary.geometry.union_all().geoms)
    nearest = [min(range(len(parts)), key=lambda i: parts[i].distance(pt)) for pt in gates.geometry]
    graph = nx.Graph()
    for i, first in enumerate(parts):
        for j, second in enumerate(parts[:i]):
            graph.add_edge(i, j, distance=first.distance(second))
    chain = nx.shortest_path(graph, *nearest, weight="distance")
    segments = []
    for start, end in zip(chain, chain[1:]):
        gap = LineString(nearest_points(parts[start], parts[end]))
        segments.append({"gap_m": gap.length, "geometry": gap})
    return gpd.GeoDataFrame(segments, columns=["gap_m", "geometry"], geometry="geometry", crs=CRS)


def graph_for(mode, roads, coords):
    graph = nx.DiGraph()
    local_nodes = set()
    destination_nodes = {"west": set(), "east": set()}
    for refs, tags in roads:
        if not allowed(tags, mode):
            continue
        kind = tags["highway"].removesuffix("_link")
        speed = {"walk": 4.8, "bike": 15, "drive": ROAD_SPEED.get(kind, 30)}[mode]
        if mode == "drive" and tags["highway"].endswith("_link"):
            speed = 40
        default = "yes" if kind == "motorway" or tags.get("junction") == "roundabout" else "no"
        direction = tags.get("oneway", default)
        if mode == "walk" or (mode == "bike" and tags.get("oneway:bicycle") == "no"):
            direction = "no"
        if kind not in {"motorway", "trunk"} and not tags["highway"].endswith("_link"):
            local_nodes.update(refs)
        if tags.get("name") == "South Belt Line Road":
            destination_nodes["east"].update(refs)
        if tags.get("name") == "Post Oak Road":
            destination_nodes["west"].update(refs)
        for u, v in zip(refs, refs[1:]):
            minutes = math.dist(coords[u], coords[v]) * .06 / speed
            if direction != "-1":
                graph.add_edge(u, v, minutes=minutes)
            if direction not in {"yes", "true", "1"}:
                graph.add_edge(v, u, minutes=minutes)
    return graph, local_nodes, destination_nodes


def residential_origins(groups, roads, coords):
    samples = []
    for refs, tags in roads:
        if tags.get("highway") not in {"residential", "living_street"} or not allowed(tags, "drive"):
            continue
        for u, v in zip(refs, refs[1:]):
            start, end = coords[u], coords[v]
            length = math.dist(start, end)
            if length > 0:
                samples.append(((start[0]+end[0])/2, (start[1]+end[1])/2, length, u, v))
    streets = pd.DataFrame(samples, columns=["x", "y", "length", "u", "v"])
    points = gpd.GeoDataFrame(streets, geometry=gpd.points_from_xy(streets.x, streets.y), crs=CRS)
    joined = gpd.sjoin(points, groups[["GEOID", "geometry"]], predicate="within")
    result = []
    for group in groups.itertuples():
        local = joined[joined.GEOID == group.GEOID]
        if local.empty:
            result.append(group.origin)
            continue
        center = np.average(local[["x","y"]], axis=0, weights=local["length"])
        keys = np.unique(local[["u","v"]].to_numpy())
        sites = [Point(coords[k]) for k in keys if group.geometry.covers(Point(coords[k]))]
        result.append(min(sites, key=Point(center).distance) if sites else group.origin)
    return gpd.GeoSeries(result, crs=CRS, index=groups.index)


def route(groups, gates, roads, coords, mode):
    graph, local_nodes, gate_nodes = graph_for(mode, roads, coords)
    network = max(nx.weakly_connected_components(graph), key=len)
    nodes = sorted(network & local_nodes)
    tree = cKDTree([coords[node] for node in nodes])
    offsets, indices = tree.query([(pt.x, pt.y) for pt in groups.origin])
    groups[f"{mode}_snap_m"] = offsets
    for gate in gates.itertuples():
        eligible = network & gate_nodes[gate.gate]
        point = (gate.geometry.x, gate.geometry.y)
        target = min(eligible, key=lambda n: math.dist(point, coords[n]))
        gap = math.dist(point, coords[target])
        gates.loc[gate.Index, mode + "_snap_m"] = gap
        if gap > 200:
            raise ValueError(f"{gate.gate} road snap exceeds 200 m for {mode}")
        times = nx.single_source_dijkstra_path_length(graph.reverse(copy=False), target, weight="minutes")
        minutes = np.array([times.get(nodes[i], np.nan) for i in indices])
        minutes += (offsets + gap) / 80
        minutes[offsets > 500] = np.nan
        groups[f"{mode}_{gate.gate}"] = minutes
    groups[f"{mode}_dual"] = groups[[f"{mode}_west", f"{mode}_east"]].min(axis=1)
    groups[f"{mode}_saved"] = groups[f"{mode}_west"] - groups[f"{mode}_dual"]
    groups[f"{mode}_preferred"] = np.select(
        [groups[f"{mode}_dual"].isna(), groups[f"{mode}_west"].isna(),
         groups[f"{mode}_east"].isna(), groups[f"{mode}_east"] < groups[f"{mode}_west"]],
        ["unavailable", "east", "west", "east"], default="west",
    )


def summarize(groups):
    rows = []
    for mode in MODES:
        for scenario in SCENARIOS:
            time = groups[f"{mode}_{scenario}"]
            paired = time.notna() & groups[f"{mode}_west"].notna()
            improved = paired & (groups[f"{mode}_west"] - time >= 1)
            rows.append({"mode": mode, "scenario": scenario, "routed_groups": int(time.notna().sum()),
                         "unrouted_population": int(groups.total_pop[time.isna()].sum()),
                         "median_minutes": time.median(),
                         "population_saving_1min": int(groups.total_pop[improved].sum()),
                         "groups_saving_1min": int(improved.sum()),
                         "higher_need_population_saving_1min": int(groups.total_pop[improved & groups.higher_need].sum()),
                         **{f"population_within_{limit}min": int(groups.total_pop[time <= limit].sum())
                            for limit in (5, 10, 15, 30, 60)}})
    return pd.DataFrame(rows)


def draw(groups, boundary, out, roads, coords, road_distance):
    from rasterio.plot import plotting_extent

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.2), layout="constrained")
    groups.plot(ax=left, column="need_score", cmap="YlOrRd", linewidth=.55,
                edgecolor="#666666", legend=True, legend_kwds={"shrink": .65, "label": "Need score (1–10)"})
    boundary.plot(ax=left, color="#25354a", edgecolor="white", linewidth=.7)
    left.set_title("Community access need")
    extent = boundary.geometry.union_all().envelope.buffer(750)
    lines = [LineString([coords[k] for k in refs]) for refs, tags in roads
             if allowed(tags, "drive") or "belt line road" in tags.get("name", "").lower()]
    local_roads = gpd.clip(gpd.GeoSeries(lines, crs=CRS), extent)
    local_roads.plot(ax=right, color="#9ca3ab", linewidth=.7)
    boundary.plot(ax=right, color="#e6e6e6", zorder=2)
    with rasterio.open(road_distance) as src:
        distance = right.imshow(src.read(1, masked=True), extent=plotting_extent(src),
                                cmap="viridis_r", vmin=0, zorder=3)
    boundary.boundary.plot(ax=right, color="#25354a", linewidth=.6, zorder=4)
    xmin, ymin, xmax, ymax = extent.bounds
    right.set(xlim=(xmin, xmax), ylim=(ymin, ymax), title="Road proximity across the preserve")
    fig.colorbar(distance, ax=right, shrink=.65, label="Modeled distance from a road (m)")
    for axis in (left, right):
        axis.set_axis_off()
    fig.suptitle("Goat Island Preserve | Community access", fontsize=18, fontweight="bold")
    fig.supxlabel("2020–2024 ACS block groups • Roads in gray © OpenStreetMap contributors • Distance follows dry terrain on a 10 m grid",
                  fontsize=9)
    fig.savefig(out / "entrance_comparison.png", dpi=200)
    plt.close(fig)


def run(root, inputs, out):
    data = root / "goat_island_outputs"
    boundary = gpd.read_file(data / "preserve_boundary.geojson").to_crs(CRS)
    parcel = boundary.geometry.union_all()
    catchment = parcel.buffer(5000)
    buildings, roads, coords = read_network(inputs/"network.json.gz")
    groups, tracts = communities(root, data, catchment, inputs, buildings)
    internal = groups.copy()
    street_points = residential_origins(groups, roads, coords)
    groups["origin_method"] = np.where(street_points.geom_equals(groups.origin), "Census internal point", "Residential street")
    groups["origin"] = street_points
    groups["origin_lon"] = street_points.to_crs(4326).x
    groups["origin_lat"] = street_points.to_crs(4326).y
    gates = choose_gates(roads, coords, data, parcel)
    gaps = parcel_gaps(boundary, gates)
    print(gates.to_string(), flush=True)
    combined = pd.concat([groups, internal], ignore_index=True)
    for mode in MODES:
        route(combined, gates, roads, coords, mode)
    groups = combined.iloc[:len(groups)].copy()
    sensitivity = summarize(combined.iloc[len(groups):])
    summary = summarize(groups)
    if not np.allclose(summary.query("scenario == 'west'").population_saving_1min, 0):
        raise ValueError("Western baseline must have zero savings.")
    out.mkdir(exist_ok=True, parents=True)
    sensitivity.to_csv(out/"census_point_sensitivity.csv", index=False, float_format="%.3f")
    summary.to_csv(out/"scenario_summary.csv", index=False, float_format="%.3f")
    fields = ["GEOID", "NAME", "total_pop", "need_score", "higher_need", "INTPTLAT", "INTPTLON",
              "origin_method", "origin_lon", "origin_lat", "no_vehicle_hh", "pct_no_vehicle", "pop_density", "med_income", "pct_youth_sen", "pct_minority"]
    fields += [col for col in groups if col.startswith(("drive_", "walk_", "bike_"))]
    groups[fields + ["geometry"]].to_crs(4326).to_file(out/"community_access.geojson", driver="GeoJSON")
    gates.to_crs(4326).to_file(out/"entrances.geojson", driver="GeoJSON")
    gaps.to_crs(4326).to_file(out/"parcel_gaps.geojson", driver="GeoJSON")
    tracts.to_crs(4326).to_file(out/"tract_context.geojson", driver="GeoJSON")
    road_distance = data / "community_access/preserve_road_access_10m.tif"
    if road_distance.is_file():
        draw(groups, boundary, out, roads, coords, road_distance)
    metadata = {
        "parcel_ids": boundary.parcel_ids.iloc[0].split(";"),
        "area_acres": parcel.area / 4046.8564224,
        "catchment": "Dallas County 2024 TIGER/Line block groups intersecting a 5 km buffer of the eight-parcel boundary.",
        "coverage_check": "The block group GEOID set must match the saved ACS need layer exactly.",
        "acs_block_groups": len(groups), "total_population": int(groups.total_pop.sum()),
        "need_method": "Aashir's 2020–2024 ACS index: 30% population density, 30% inverse income, 20% no vehicle, 20% demographic composition. Higher need starts at the local median.",
        "median_need": float(groups.need_score.median()),
        "tract_context": "Brian's 2018–2022 ACS poverty rates apply to whole tracts. Maps clip to 5 km. OSM building density counts closed building ways with centroids in each clipped tract per square km. Mapping completeness varies.",
        "tract_count": len(tracts),
        "west": "Park access reference near county-listed Post Oak at Fulghum, using the mapped Trailforks parking point.",
        "east": "Hypothetical South Belt Line Road point. Sampled every 10 m within 50 m of the eastern parcel, excluding tagged bridges and restricted or construction ways. Maximizes area with higher or conditional suitability within a 100 m radius, then minimizes distance to eastern parcel.",
        "dual": "Minimum modeled time to either entrance for each mode. Each entrance serves a separate parcel group.",
        "gap_lengths_m": gaps.gap_m.tolist(),
        "connectivity": "Minimum summed straight-line gaps between parcel components. These segments do not establish a crossing or public right of way.",
        "origins": "For each block group, use the residential street node closest to the length-weighted mean of residential segment midpoints. Fall back to the Census internal point if no suitable street exists. Population figures sum entire block groups whose origin meets each threshold. They include residents beyond the buffer.",
        "routing": "Shortest travel time on directed OSM segments, with mode filters and node snaps. Walking and cycling describe possible network connections. Sidewalks, crossings, traffic, turns and safe facilities need independent review.",
        "speeds_kmh": {"walk": 4.8, "bike": 15, "drive": ROAD_SPEED, "drive_links": 40},
        "connectors": "Straight-line offsets to local road nodes at 4.8 km/h. Exclude origins over 500 m from network. Record entrance offsets.",
        "sources": ["https://www.dallascounty.org/departments/plandev/openspaces/locations/10-goat-island.php",
                    "https://www2.census.gov/geo/tiger/TIGER2024/BG/tl_2024_48_bg.zip",
                    "https://download.geofabrik.de/north-america/us/texas/texas-261208.osm.pbf",
                    "© OpenStreetMap contributors, ODbL https://www.openstreetmap.org/copyright"],
    }
    (out/"manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.inputs, args.out)

