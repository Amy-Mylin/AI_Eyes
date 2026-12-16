"""将现有 C 栋纹理模型及同源拍摄机位打成可直接离线打开的路线页。"""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_DIR = ROOT / "Moxing/gaosipomo_lab/走廊试建_20261110/走廊主模型"
CAMPUS_DIR = ROOT / "Big_idea/离线地图包/厦软全校底图-v0.1"
FLOOR_INDEX = HERE / "教学C栋楼层索引.json"
CORRIDORS = {
    "floor2": {
        "level": "二", "file": "教学C栋二楼走廊实景.html",
        "preview_times": {"a": 54, "b": 103},
        "tracks": [
            ("a", "707ac0870083e9a60b2f6796af8a9163.mp4", "二楼走廊原片",
             ((39.5, "C204"), (89.8, "C203"), (167.6, "C202"), (179, "楼梯区域"))),
            ("b", "f6f34d942970586aea54d6f35d5f2e1d.mp4", "从 D 栋过来 · 二楼走廊段",
             ((87.5, "C204"), (122, "C203"), (154, "C202"), (179, "壁画旁梯口"))),
        ]
    },
    "floor5": {
        "level": "五", "file": "教学C栋五楼走廊实景.html",
        "tracks": [
            ("c5", "b1e10ba2ecefb27ecff51ebd738f2278.mp4", "C501 至 C503 · 五楼走廊",
             ((24, "C501"), (105.5, "C502"), (150, "C503"), (153, "楼梯口")))
        ]
    }
}


def embedded_json(path, element_id):
    # 输入是本项目旧离线查看器。只取指定的 JSON，不执行内嵌代码。
    pattern = rf'<script\b[^>]*\bid="{re.escape(element_id)}"[^>]*>(.*?)</script>'
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.DOTALL)
    if match is None:
        raise ValueError(f"{path.name} 缺少 {element_id}")
    return json.loads(match[1])


def thumbnail(path):
    with Image.open(path) as image:
        image.thumbnail((200, 320), Image.Resampling.LANCZOS)
        data = io.BytesIO()
        image.convert("RGB").save(data, "JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def vector(value):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError("三维坐标无效")
    return arr.round(8).tolist()


def point_tracks(path):
    """读取 COLMAP images.bin 中机位对三维点的实际观测。"""
    tracks = {}
    observation = np.dtype([("xy", "<f8", 2), ("point", "<i8")])
    with path.open("rb") as fp:
        count, = struct.unpack("<Q", fp.read(8))
        for _ in range(count):
            fp.read(64)  # image id、四元数、平移以及 camera id
            name = bytearray()
            while (char := fp.read(1)) != b"\0":
                if not char:
                    raise ValueError("images.bin 在机位名处截断")
                name.extend(char)
            size, = struct.unpack("<Q", fp.read(8))
            points = np.frombuffer(fp.read(size * observation.itemsize), dtype=observation, count=size)["point"]
            tracks[name.decode("utf-8")] = set(points[points >= 0])
    return tracks


def bundle_view(entry, target):
    esbuild = ROOT / "AI_Visualization/View_Code/node_modules/esbuild/lib/main.js"
    subprocess.run(["node", "-e",
                    "require(process.argv[1]).buildSync({entryPoints:[process.argv[2]],"
                    "bundle:true,minify:true,legalComments:'inline',format:'iife',loader:{'.html':'text'},outfile:process.argv[3]})",
                    str(esbuild), str(entry), str(target)], check=True)
    return target.read_text(encoding="utf-8")


def build(samples, destination):
    poses = embedded_json(MODEL_DIR / "打开漫游.html", "poses")
    config = embedded_json(MODEL_DIR / "自由查看.html", "cfg")
    catalog = json.loads(FLOOR_INDEX.read_bytes())
    media_paths = {item["file"]: "教学楼素材/实拍视频/" + item["asset"]
                   for item in json.loads((HERE / "teaching_recordings.json").read_bytes())}
    record = json.loads((MODEL_DIR / "建模记录.json").read_bytes())
    selected = json.loads((samples / "frames.json").read_bytes())
    tracks = point_tracks(samples / "maps/images.bin")
    views = {v["name"]: v for v in poses["views"]}
    registered = {f["name"]: f for f in record["registered_frames"]}
    if (len(views) != len(poses["views"]) or set(views) != set(registered)
            or set(views) != set(tracks) or not set(views).issubset(selected)):
        raise ValueError("查看器、建模记录与原始选帧表的身份不一致")
    if poses["camera"] != record["camera"]:
        raise ValueError("漫游机位和建模记录的相机内参不同")
    basis = np.asarray(config["basis"])
    translation = np.asarray(config["translation"])
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(basis), 1):
        raise ValueError("纹理模型的坐标变换无效")
    routes = []
    inputs = {r["file"]: r for r in record["inputs"]}
    for entry in catalog["routes"]:
        clip = entry["clip"]
        ordered = sorted(((k, v) for k, v in selected.items() if v["clip"] == clip),
                         key=lambda item: (item[1]["time_s"], item[1]["index"]))
        count_key = ordered[0][0][0]
        if len(ordered) != record["selected"][count_key]:
            raise ValueError(f"{clip} 的选帧列表不完整")
        frames = []
        for name, sample in ordered:
            frame = {"frame": name, "time": sample["time_s"],
                     "photo": thumbnail(samples / "images" / name)}
            if name in views:
                view = views[name]
                check = registered[name]
                if (check["clip"] != clip or check["index"] != sample["index"]
                        or abs(view["t"] - sample["time_s"]) > 0.001
                        or abs(check["time_s"] - sample["time_s"]) > 0.001):
                    raise ValueError(f"{name} 的采集时间或原片不符")
                # GLB 与高斯查看器共用这一刚体变换；COLMAP 相机的第二轴朝下。
                rotation = np.asarray(view["R"])
                frame.update(position=vector(basis @ view["C"] + translation),
                             forward=vector(basis @ rotation[2]), up=vector(-basis @ rotation[1]))
            # 长片补抽时偶有两个文件名指向同一原片时刻。先比对原图与机位，再合并。
            if frames and frames[-1]["time"] == frame["time"]:
                prior = frames[-1]
                if (samples / "images" / prior["frame"]).read_bytes() != (samples / "images" / name).read_bytes():
                    raise ValueError(f"{clip} 同一时刻出现不同图像")
                if "position" in prior and "position" in frame:
                    same_center = np.linalg.norm(np.subtract(prior["position"], frame["position"])) < config["span"] * 1e-5
                    same_axes = all(np.linalg.norm(np.subtract(prior[k], frame[k])) < 1e-4 for k in ("forward", "up"))
                    if not (same_center and same_axes):
                        raise ValueError(f"{clip} 同一原帧的两份机位互相冲突")
                if "position" not in prior and "position" in frame:
                    frames[-1] = frame
                continue
            frames.append(frame)
        for previous, current in zip(frames, frames[1:]):
            if "position" in previous and "position" in current:
                if tracks[previous["frame"]].isdisjoint(tracks[current["frame"]]):
                    current["breakBefore"] = "no_shared_points"
        timestamps = {frame["frame"]: frame["time"] for frame in frames}
        positioned = {frame["frame"] for frame in frames if "position" in frame}
        if not all(mark["frame"] in positioned for mark in entry["marks"]):
            raise ValueError(f"{clip} 路标缺少有效机位")
        for span in entry["floorSpans"]:
            if not (1 <= span["level"] <= catalog["floorCount"] and span["source"]
                    and span["first"] in positioned and span["last"] in positioned
                    and timestamps[span["first"]] <= timestamps[span["last"]]):
                raise ValueError(f"{clip} 楼层范围或依据有误")
        routes.append({**entry, "sourceSha256": inputs[clip]["sha256"], "frames": frames,
                       "originalRel": media_paths[clip]})
    # 旧模型的“进入走廊”取第 5 张直行机位，可独立检查原点和平移方向。
    if not np.allclose(routes[0]["frames"][4]["position"], config["entry"], atol=1e-6):
        raise ValueError("轨迹未对齐原纹理模型的参考机位")
    glb = (MODEL_DIR / "走廊自由模型.glb").read_bytes()
    splat_input = MODEL_DIR / "走廊模型.ply"
    with splat_input.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != record["sha256"]:
            raise ValueError("高斯模型与建模记录不符")
    scene = {"buildingId": catalog["buildingId"], "camera": poses["camera"],
             "outside": config["outside"], "basis": basis.tolist(), "translation": translation.tolist(),
             "gaussians": record["gaussians"], "splatSourceSha256": record["sha256"], "metric": False,
             "glbSha256": hashlib.sha256(glb).hexdigest(), "routes": routes}
    with tempfile.TemporaryDirectory() as tmp:
        script = bundle_view(HERE / "viewer.js", Path(tmp) / "viewer.js")
        packed = Path(tmp) / "corridor.ksplat"
        subprocess.run(["node", str(HERE / "pack_splats.mjs"), str(splat_input), str(packed),
                        str(record["gaussians"])], check=True)
        splats = packed.read_bytes()
    license_text = (MODEL_DIR / "查看器许可.txt").read_text(encoding="utf-8")
    page = (HERE / "template.html").read_text(encoding="utf-8")
    content = json.dumps(scene, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = page.replace("__ROUTES__", content.replace("</script", "<\\/script"))
    page = page.replace("__MODEL__", base64.b64encode(gzip.compress(glb, compresslevel=6, mtime=0)).decode("ascii"))
    page = page.replace("__SPLATS__", base64.b64encode(gzip.compress(splats, compresslevel=6, mtime=0)).decode("ascii"))
    page = page.replace("__VIEWER__", "/*\n" + license_text + "\n*/\n" + script.replace("</script", "<\\/script"))
    pending = destination.with_suffix(".html.tmp")
    pending.write_text(page, encoding="utf-8")
    pending.replace(destination)
    print(f"模型 SHA-256 {scene['glbSha256']}；离线页面 {destination.stat().st_size:,} 字节")


def floor_line(frames, span, footprint):
    """用已核对的站位对齐楼栋平面；输入缺帧或没有共同观测时分段。"""
    registration = span.get("alignment")
    if not registration:
        return []
    if not registration.get("source") or len(registration["anchors"]) != 2:
        raise ValueError("楼内平面对齐需要来源及两个对应的实际站位")
    ring = np.asarray(footprint[0], dtype=float)
    center = (ring.min(axis=0) + ring.max(axis=0)) / 2
    # 与 floors.js 的坐标约定相同：x 向东，z 向南。
    scales = 6378137 * np.pi / 180 * np.array([np.cos(np.radians(center[1])), -1.0])
    positions = {f["frame"]: f["position"] for f in frames if "position" in f}
    controls = []
    for anchor in registration["anchors"]:
        ground = np.asarray(anchor["lonLat"], dtype=float)
        if ground.shape != (2,) or not np.isfinite(ground).all() or (np.abs(ground) > [180, 90]).any():
            raise ValueError("站位坐标无效")
        x, _, z = positions[anchor["frame"]]
        controls.append((complex(x, z), complex(*((ground - center) * scales))))
    (p0, q0), (p1, q1) = controls
    if abs(p1 - p0) < 1e-8 or abs(q1 - q0) < 1e-6:
        raise ValueError("两个站位重合，无法同时确定朝向和比例")
    transform = (q1 - q0) / (p1 - p0)
    lines, current = [], []
    for f in frames:
        if "position" not in f or f.get("breakBefore"):
            if len(current) >= 2:
                lines.append(current)
            current = []
        if "position" in f:
            x, _, z = f["position"]
            value = q0 + (complex(x, z) - p0) * transform
            current.append([round(value.real, 5), round(value.imag, 5)])
    if len(current) >= 2:
        lines.append(current)
    return lines


def build_floor_overview(folder):
    # 各局部场景分别打包。总览仅带封面和楼层索引，用户打开片段时才加载高斯模型。
    catalog = json.loads(FLOOR_INDEX.read_bytes())
    media_paths = {item["file"]: "教学楼素材/实拍视频/" + item["asset"]
                   for item in json.loads((HERE / "teaching_recordings.json").read_bytes())}
    features = json.loads((CAMPUS_DIR / "校园底图.geojson").read_bytes())["features"]
    building, = [f for f in features if f["id"] == catalog["buildingId"]]
    cards = []
    for scene_page in catalog["scenePages"]:
        scene = embedded_json(folder / scene_page, "route-data")
        if scene["buildingId"] != building["id"]:
            raise ValueError(f"{scene_page} 与所选楼栋不符")
        for route in scene["routes"]:
            frames = route["frames"]
            frame_index = {v["frame"]: i for i, v in enumerate(frames)}
            covered, spans = set(), []
            for span in route["floorSpans"]:
                if not 1 <= span["level"] <= catalog["floorCount"]:
                    raise ValueError(f"{scene_page} 的楼层超出已知范围")
                first, last = frame_index[span["first"]], frame_index[span["last"]]
                covered.update(range(first, last + 1))
                spans.append({**span, "lines": floor_line(frames[first:last + 1], span,
                                                          building["geometry"]["coordinates"])})
            cards.append({**{k: route[k] for k in ("id", "name", "clip")}, "floorSpans": spans,
                          "scenePage": scene_page, "originalRel": media_paths.get(route["clip"], route.get("originalRel")),
                          "fullyAssigned": len(covered) == len(frame_index),
                          "cover": frames[frame_index[route["coverFrame"]]]["photo"],
                          "duration": round(frames[-1]["time"], 1)})
    floors = {**{k: catalog[k] for k in ("building", "buildingId", "floorCount", "floorCountSource")},
              "footprint": building["geometry"]["coordinates"], "routes": cards}
    floor_page = (HERE / "floors.html").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        floor_script = bundle_view(HERE / "floors.js", Path(tmp) / "floors.js")
    license_text = (ROOT / "Scene_Capture/gpu_view/node_modules/three/LICENSE").read_text(encoding="utf-8")
    floor_data = json.dumps(floors, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    floor_page = floor_page.replace("__FLOOR_DATA__", floor_data.replace("</script", "<\\/script"))
    floor_page = floor_page.replace("__VIEWER__", "/*\n" + license_text + "\n*/\n" + floor_script.replace("</script", "<\\/script"))
    floor_path = folder / "教学C栋分层总览.html"
    pending = floor_path.with_suffix(".html.tmp")
    pending.write_text(floor_page, encoding="utf-8")
    pending.replace(floor_path)


def floor2_corridor_alignment(poses_text, plan_path, routes):
    """从疏散图约束镜头在走廊上的纵向位置，范围由现场图上三个固定消防柜核对。"""
    if hashlib.sha256(poses_text.encode()).hexdigest() != "7ceaff29af69237ec9effd4b33568ba57534a21172dc2d553062bf13f125e036":
        return None
    if not plan_path.is_file() or hashlib.sha256(plan_path.read_bytes()).hexdigest() != "03978fd52d9be61f21a17ae2d9aad6792d9b9e8d613fd6b7ccfa2288df486933":
        return None
    frames = {frame["time"]: frame["position"] for frame in routes[0]["frames"] if "position" in frame}
    direction = np.asarray(frames[150])[[0, 2]] - np.asarray(frames[44])[[0, 2]]
    direction /= np.linalg.norm(direction)
    # 使用重建中的柜体固定边。图纸横坐标取 B2 裁切缩放图，详见地图资料与现场核对。
    points = [
        (12298, (-0.762447, 3.796999), 494),
        (9060, (0.141921, 0.325254), 655),
        (4696, (1.066128, -3.160017), 813)
    ]
    limits = [float(np.dot(direction, points[i][1])) for i in (0, 2)]
    diagram_start, diagram_end = points[0][2], points[2][2]
    fraction = (float(np.dot(direction, points[1][1])) - limits[0]) / (limits[1] - limits[0])
    error = abs(diagram_start + fraction * (diagram_end - diagram_start) - points[1][2])
    if not 0 < fraction < 1 or error > 8:
        return None
    return {
        "axis": direction.tolist(), "span": limits,
        "diagramFractions": [(x - 421) / (964 - 421) for x in (diagram_start, diagram_end)],
        "checkPointId": points[1][0], "checkErrorDiagramPx": round(error, 2)
    }


def publish_splat_data(source, destination, key):
    webpage = source.read_text(encoding="utf-8")
    raw = re.search(r'<script[^>]* id="gs-gzip"[^>]*>([^<]+)</script>', webpage)
    poses = re.search(r'<script[^>]* id="route-data"[^>]*>(.*?)</script>', webpage, re.DOTALL)
    if not raw or not poses:
        raise ValueError(f"{source.name} 缺少高斯数据或拍摄位姿")
    scene = json.loads(poses[1])
    payload = {k: scene[k] for k in ("basis", "translation", "camera", "routes")}
    if key == "floor2":
        payload["corridorAlignment"] = floor2_corridor_alignment(
            poses[1], source.parent / "教学楼素材/平面图/B2.jpg", scene["routes"])
    payload["splats"] = raw[1].strip()
    packed = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    destination.parent.mkdir(exist_ok=True)
    publish_text(destination, f'window.CampusSceneData=window.CampusSceneData||{{}};window.CampusSceneData.{key}={packed};')


def publish_route_preview(layer, clips):
    source = (HERE / "teaching_routes.js").as_uri()
    export = "const m=await import(process.argv[1]);process.stdout.write(JSON.stringify(m.routePreviewData()));"
    data = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", export, source]))
    used = {node["observation"]["clip"] for node in data["nodes"].values()}
    used.update(entry["evidence"]["file"] for entry in data["entrances"])
    used.update(step["observation"]["clip"] for route in data["routes"] for step in route["steps"]
                if step.get("observation"))
    data["media"] = {c["file"]: {"title": c["title"], "relative_path": "../教学楼素材/实拍视频/" + c["asset"]}
                     for c in clips if c["file"] in used}
    if used != set(data["media"]):
        raise ValueError("部分路线地标缺少对应原片")
    publish_text(layer / "教学楼室内路网.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def build_teaching_view(folder):
    layer = folder / "教学楼图层"
    layer.mkdir(exist_ok=True)
    assets = folder / "教学楼素材"
    clips = json.loads((HERE / "teaching_recordings.json").read_bytes())
    for clip in clips:
        if not (assets / "实拍视频" / clip["asset"]).is_file():
            raise FileNotFoundError(clip["asset"])
    publish_route_preview(layer, clips)
    # 网页直接从本地目录打开。按需装载高斯数据，校园首屏只读轻量楼层几何和索引。
    with tempfile.TemporaryDirectory() as tmp:
        publish_text(layer / "楼层.js", bundle_view(HERE / "teaching.js", Path(tmp) / "teaching.js"))
        engine = bundle_view(HERE / "campus_engine.js", Path(tmp) / "engine.js")
        libraries = ROOT / "Scene_Capture/gpu_view/node_modules"
        licenses = [(libraries / name / "LICENSE").read_text(encoding="utf-8")
                    for name in ("three", "@mkkellogg/gaussian-splats-3d")]
        publish_text(layer / "引擎.js", "/*\n" + "\n".join(licenses) + "\n*/\n" + engine)
    publish_text(layer / "界面.css", (HERE / "teaching.css").read_text(encoding="utf-8"))
    for key, source, output in [
        ("floor5", "教学C栋五楼走廊实景.html", "五楼实景.js"),
        ("old", "教学C栋室内路线.html", "早期实景.js"),
        ("floor2", "教学C栋二楼走廊实景.html", "二楼实景.js"),
    ]:
        publish_splat_data(folder / source, layer / output, key)
    path = folder / "教学楼分层模型.html"
    # 历史书签和已分享链接进入同一个校园页面，保留原来选中的分部、楼栋和楼层。
    publish_text(path, """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>厦软教学楼分层模型</title>
<a href="打开校园地图.html?section=B">进入校园三维底图</a><script>
const current=new URL(location.href), next=new URL('打开校园地图.html',current);
next.search=current.search;if(!next.searchParams.has('section'))next.searchParams.set('section','B');
next.hash=current.hash;location.replace(next.href);
</script></html>""")


def publish_text(path, text):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def build_corridor_view(work, folder, key):
    config = CORRIDORS[key]
    level = config["level"]
    title = f"C 栋{level}楼走廊 · 高斯实景"
    info = json.loads((work / "poses.json").read_bytes())
    known = {view["name"]: view for view in info["views"]}
    rotations = np.asarray([v["rotation"] for v in info["views"]])
    centers = np.asarray([v["center"] for v in info["views"]])
    up = np.median(-rotations[:, 1], axis=0)
    up /= np.linalg.norm(up)
    back = -rotations[0, 2]
    back -= up * np.dot(back, up)
    back /= np.linalg.norm(back)
    basis = np.array([np.cross(up, back), up, back])
    shift = -(basis @ np.median(centers, axis=0))
    tracks = point_tracks(work / "brush_data/sparse/0/images.bin")
    routes, source_stats, observations = [], [], []
    for prefix, clip, label, landmarks in config["tracks"]:
        frames = []
        for name, timestamp in sorted(info["frames"].items()):
            if not name.startswith(prefix + "_"):
                continue
            frame = dict(frame=name, time=timestamp, photo=thumbnail(work / "images" / name))
            if name in known:
                view = known[name]
                rotation = np.asarray(view["rotation"])
                frame.update(position=vector(basis @ view["center"] + shift),
                             forward=vector(basis @ rotation[2]), up=vector(-basis @ rotation[1]))
                if frames and frames[-1]["frame"] in known and tracks[frames[-1]["frame"]].isdisjoint(tracks[name]):
                    frame["breakBefore"] = "no_shared_points"
            frames.append(frame)
        observed = [f for f in frames if "position" in f]
        if not observed:
            raise ValueError(f"{clip} 在当前模型内没有恢复机位")
        marks = [dict(frame=min(frames, key=lambda f: abs(f["time"] - t))["frame"], name=name, source_time_s=t)
                 for t, name in landmarks]
        route = dict(id=key if len(config["tracks"])==1 else prefix, name=label, clip=clip, frames=frames,
                     marks=marks, floorSpans=[])
        if prefix in config.get("preview_times", {}):
            route["preview_time_s"] = config["preview_times"][prefix]
        routes.append(route)
        source_stats.append(dict(
            source=clip, start_s=frames[0]["time"], end_s=frames[-1]["time"],
            sampled=len(frames), registered=len(observed), last_pose_s=observed[-1]["time"],
            door_samples=[dict(**mark, registered=mark["frame"] in known) for mark in marks]))
        observations.append(set().union(*(tracks[f["frame"]] for f in observed)))
    camera = {**dict(zip(("fx", "fy", "cx", "cy"), info["camera"]["params"])),
              "width": info["camera"]["width"], "height": info["camera"]["height"]}
    scene = {"buildingId": "way/613019884", "camera": camera, "basis": basis.tolist(),
             "translation": shift.tolist(), "outside": [-1, .78, .35],
             "scope": f"C 栋{level}楼 · 手机视频重建。机位缺失的区段保留断点并显示对应原帧。",
             "routes": routes}
    ply, = (work / "fit").glob("export_*.ply")
    raw = ply.read_bytes()
    count = int(raw[:2048].split(b"element vertex ", 1)[1].splitlines()[0])
    with tempfile.TemporaryDirectory() as temp:
        rendered = Path(temp) / "viewer.js"
        script = bundle_view(HERE / "viewer.js", rendered)
        packed = Path(temp) / "corridor.ksplat"
        subprocess.run(["node", str(HERE / "pack_splats.mjs"), str(ply), str(packed), str(count), "0"], check=True)
        splats = base64.b64encode(gzip.compress(packed.read_bytes(), compresslevel=6, mtime=0)).decode("ascii")
    template = (HERE / "template.html").read_text(encoding="utf-8")
    template = template.replace("教学 C 栋 · 室内路线", title)
    template = template.replace('id="overlay" type="checkbox" checked', 'id="overlay" type="checkbox"')
    template = template.replace('href="教学C栋分层总览.html">← C 栋楼层总览',
                                f'href="教学楼分层模型.html?building=C#F{key[-1]}">← C 栋{level}楼分层图')
    route_data = json.dumps(scene, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = (template.replace("__ROUTES__", route_data.replace("</script", "<\\/script"))
            .replace("__MODEL__", "").replace("__SPLATS__", splats).replace("__VIEWER__", script.replace("</script", "<\\/script")))
    output = folder / config["file"]
    publish_text(output, page)
    model_dir = ROOT / f"Moxing/gaosipomo_lab/C栋{level}楼走廊试建"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "走廊模型.ply").write_bytes(raw)
    stats = {k: info[k] for k in ("sampled", "registered", "points3d", "reprojection_px")}
    stats.update(gaussians=count, steps=int(ply.stem.split("_")[1]), sha256=hashlib.sha256(raw).hexdigest(), metric=False)
    if len(source_stats)==1:
        s = source_stats[0]
        stats.update(source=s["source"], latest_pose_s=s["last_pose_s"], door_samples=s["door_samples"])
    else:
        stats.update(sources=source_stats, shared_points3d=len(set.intersection(*observations)))
    publish_text(model_dir / "建模记录.json", json.dumps(stats, ensure_ascii=False, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, nargs="?", help="含完整 frames.json 与 images/ 的建模抽帧目录")
    parser.add_argument("--output", type=Path, default=CAMPUS_DIR / "教学C栋室内路线.html")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overview-only", action="store_true", help="从已打包的局部场景重建楼层总览")
    mode.add_argument("--teaching-only", action="store_true", help="只打包基于平面图的教学楼模型")
    mode.add_argument("--floor5-model", type=Path, help="用已有五楼走廊建模输出打包高斯实景")
    mode.add_argument("--floor2-model", type=Path, help="用已有二楼双片建模输出打包高斯实景")
    args = parser.parse_args()
    if args.floor5_model or args.floor2_model:
        key = "floor2" if args.floor2_model else "floor5"
        output = build_corridor_view(args.floor2_model or args.floor5_model, args.output.parent, key)
        level = CORRIDORS[key]["level"]
        publish_splat_data(output, output.parent / f"教学楼图层/{level}楼实景.js", key)
        print(f"{level}楼实景打包完成，浏览器页面 {output.stat().st_size:,} 字节")
    elif args.teaching_only:
        build_teaching_view(args.output.parent)
    else:
        if not args.overview_only:
            if args.samples is None:
                parser.error("请给出建模抽帧目录，或选择只打包指定页面")
            build(args.samples, args.output)
            publish_splat_data(args.output, args.output.parent / "教学楼图层/早期实景.js", "old")
        build_floor_overview(args.output.parent)
