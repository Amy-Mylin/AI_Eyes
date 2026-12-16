"""从 OSM map.json 生成厦软室外底图和待核路网。运行时传入快照路径与输出目录。"""
import gzip
import json
from datetime import date
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.ops import polygonize, unary_union

raw_path, out_path = map(Path, sys.argv[1:3])
snapshot_date = date.fromisoformat(sys.argv[3]).isoformat() if len(sys.argv) > 3 else date.today().isoformat()
opener = gzip.open if raw_path.suffix == ".gz" else open
with opener(raw_path, "rt", encoding="utf-8") as source_file:
    elements = json.load(source_file)["elements"]
nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
ways = {e["id"]: e for e in elements if e["type"] == "way"}
def coords(way):
    return [nodes[i] for i in way["nodes"]]

site = ways[613382836]
boundary = Polygon(coords(site))
origin = boundary.centroid
radian = math.pi / 180
scale_x = 6378137 * radian * math.cos(origin.y * radian)
scale_y = 6378137 * radian
def meters(a, b):
    return math.hypot((a[0] - b[0]) * scale_x, (a[1] - b[1]) * scale_y)

features = []
def add(el, category, geom, scope=None):
    props = dict(category=category, tags=el.get("tags", {}), version=el["version"],
                 edited=el["timestamp"], field_verified=False)
    if scope:
        props["scope"] = scope
    features.append(dict(type="Feature", id=f"{el['type']}/{el['id']}",
                         properties=props, geometry=mapping(geom)))

add(site, "boundary", boundary)
structures, walls, construction = [], [], []
def add_area(el, category, geom):
    clipped = geom.intersection(boundary)
    if clipped.area > 1e-12 and clipped.geom_type in ("Polygon", "MultiPolygon"):
        add(el, category, clipped)
        if category == "building":
            structures.append((el, clipped))
        if category == "construction":
            construction.append(clipped)

for way in ways.values():
    tags = way.get("tags", {})
    if "building" in tags and tags["building"] != "no":
        add_area(way, "building", Polygon(coords(way)))
    elif tags.get("leisure") in ("pitch", "garden", "stadium") or tags.get("landuse") == "construction":
        add_area(way, tags.get("leisure") or "construction", Polygon(coords(way)))
    elif tags.get("barrier") == "wall":
        wall = LineString(coords(way)).intersection(boundary)
        if wall.length:
            walls.append(wall)
            add(way, "wall", wall)

for rel in elements:
    tags = rel.get("tags", {})
    if rel["type"] != "relation" or tags.get("type") != "multipolygon" or not tags.get("building"):
        continue
    def rings(role):
        lines = [LineString(coords(ways[m["ref"]])) for m in rel["members"] if m["role"] == role]
        return unary_union(list(polygonize(lines)))
    add_area(rel, "building", rings("outer").difference(rings("inner")))

for el in elements:
    if el["type"] == "node" and el.get("tags", {}).get("name") and boundary.covers(Point(nodes[el["id"]])):
        add(el, "poi", Point(nodes[el["id"]]))

def line_parts(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    return [part for item in getattr(geom, "geoms", []) for part in line_parts(item)]

network_nodes, edges = {}, []
# 西北侧是通往校门的公共步道。保留完整来源线和共享节点，并单独标明道路归类。
approach_ways = {1412105600, 1412105601, 1412105605, 1412105606, 1412105607}
walk_types = {"path", "footway", "pedestrian", "steps"}
mixed_types = {"unclassified", "service", "residential", "living_street"}
def node_key(pos, pair):
    for original in pair:
        if meters(pos,nodes[original]) < 0.002:
            key = str(original)
            break
    else:
        # 裁剪点保留来源边身份，不能把邻近但不同的道路接起来。
        key = "clip-" + "-".join(map(str,sorted(pair))) + f"-{pos[0]:.9f}-{pos[1]:.9f}"
    network_nodes[key] = [round(v, 9) for v in pos]
    return key

for way in ways.values():
    tags = way.get("tags", {})
    road_type = tags.get("highway")
    if road_type not in walk_types | mixed_types:
        continue
    outside_approach = way["id"] in approach_ways
    geom = LineString(coords(way))
    if not outside_approach:
        geom = geom.intersection(boundary)
    parts = line_parts(geom)
    if not parts:
        continue
    add(way, "walk" if road_type in walk_types else "mixed", unary_union(parts),
        scope="public_approach" if outside_approach else None)
    for a,b in zip(way["nodes"], way["nodes"][1:]):
        segment = LineString([nodes[a], nodes[b]])
        if not outside_approach:
            segment = segment.intersection(boundary)
        for line in line_parts(segment):
            start,end = line.coords[0],line.coords[-1]
            length = meters(start,end)
            if length < 0.01:
                continue
            reasons = []
            if tags.get("foot",tags.get("access")) in ("no","private"):
                reasons.append("限制步行")
            if any(line.crosses(wall) for wall in walls):
                reasons.append("图上穿越围墙")
            if any(line.relate_pattern(area, "T********") for area in construction):
                reasons.append("与旧施工区内部相交")
            if any(line.relate_pattern(area, "T********") for el,area in structures
                   if el.get("tags",{}).get("name") != "通道"):
                reasons.append("与建筑内部投影相交")
            edges.append(dict(a=node_key(start,(a,b)), b=node_key(end,(a,b)), way=way["id"],
                              meters=round(length,2), kind="walk" if road_type in walk_types else "mixed",
                              excluded=reasons, field_verified=False))
            if outside_approach:
                edges[-1]["scope"] = "public_approach"

def components(kinds):
    adj = defaultdict(set)
    for e in edges:
        if e["kind"] in kinds and not e["excluded"]:
            adj[e["a"]].add(e["b"])
            adj[e["b"]].add(e["a"])
    unseen=set(adj)
    groups=[]
    while unseen:
        pending=[unseen.pop()]
        group=[]
        while pending:
            u=pending.pop()
            group.append(u)
            for v in adj[u] & unseen:
                unseen.remove(v)
                pending.append(v)
        groups.append(sorted(group))
    return sorted(groups,key=lambda g:(-len(g),g[0]))

source = "https://api.openstreetmap.org/api/0.6/map.json?bbox=118.0661,24.6163,118.0737,24.6219"
meta = dict(date=snapshot_date, source=source, boundary="way/613382836", crs="WGS84",
            attribution="© OpenStreetMap contributors", license="ODbL 1.0",
            navigation_enabled=False, field_verified_routes=0)
fc = dict(type="FeatureCollection", **meta, features=features)
graph = dict(**meta, nodes=network_nodes, edges=edges,
             walk_components=components({"walk"}), all_components=components({"walk","mixed"}))
def save(name, obj):
    (out_path/name).write_text(json.dumps(obj, ensure_ascii=False, indent=1),encoding="utf-8")
save("校园底图.geojson",fc)
save("候选路网.json",graph)
print("分类",Counter(f["properties"]["category"] for f in features))
print("校界面积（亩）",boundary.area*scale_x*scale_y/666.6667)
print("边",Counter(e["kind"] for e in edges),"节点",len(network_nodes),"排除",Counter(r for e in edges for r in e["excluded"]))
for mode in ("walk_components","all_components"):
    print(mode,[len(g) for g in graph[mode]])
for el,geom in structures:
    pt=geom.representative_point()
    print(el["id"],el.get("tags",{}).get("name"),"中心",tuple(round(v,6) for v in pt.coords[0]))

