"""Extract the Dallas study roads and building centroids from a Geofabrik Texas PBF."""
import gzip
import json
from pathlib import Path
import sys

import osmium
from shapely.geometry import Polygon


def extract(source, output):
    tags = ("highway", "name", "oneway", "junction", "access", "motor_vehicle",
            "motorcar", "vehicle", "bicycle", "foot", "oneway:bicycle", "service",
            "bridge", "maxspeed", "area", "construction", "sidewalk")
    ways = (osmium.FileProcessor(source).with_locations("sparse_mem_array")
            .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
            .with_filter(osmium.filter.KeyFilter("highway", "building")))
    partial = output.with_suffix(".partial")
    roads = buildings = 0
    with gzip.open(partial, "wt", encoding="utf8") as stream:
        for way in ways:
            if len(way.nodes) < 2 or not way.nodes[0].location.valid():
                continue
            first = way.nodes[0]
            if not (-96.86 < first.lon < -96.43 and 32.47 < first.lat < 32.79):
                continue
            if "highway" in way.tags:
                coords = [(node.ref, node.lon, node.lat) for node in way.nodes if node.location.valid()]
                record = {"id": way.id, "nodes": coords,
                          "tags": {k: way.tags[k] for k in tags if k in way.tags}}
                roads += 1
            elif way.is_closed() and len(way.nodes) > 3 and way.tags.get("building") != "no":
                polygon = Polygon([(n.lon, n.lat) for n in way.nodes if n.location.valid()])
                if polygon.is_empty:
                    continue
                record = {"building": list(polygon.centroid.coords[0])}
                buildings += 1
            else:
                continue
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    if roads == 0:
        raise ValueError("No roads extracted")
    partial.replace(output)
    print(roads, "roads and", buildings, "building footprints")


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
