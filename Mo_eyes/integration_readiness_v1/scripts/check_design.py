#!/usr/bin/env python3
"""离线核对眼镜设计输入、来源及有条件的质量和三点受力。"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid


PACKAGE = Path(__file__).resolve().parent.parent
PROJECT = PACKAGE.parent.parent
INPUT_SCHEMA = "glasses-design-input.v1"
OUTPUT_SCHEMA = "glasses-design-readiness.v1"
TOOL_VERSION = "1.1.0"
VIEWS = {"front", "top", "left", "right", "rear"}
BASES = {"measured", "factory_reference", "design_assumption", "unknown"}
SOURCE_KINDS = {"r1_view", "component_datasheet", "design_document", "measurement", "other"}
CHECK_STATES = {"documented", "needs_measurement", "needs_validation", "not_applicable"}


class InvalidInput(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise InvalidInput(message)


def finite_number(value, label, nonnegative=False):
    require(type(value) in (int, float) and math.isfinite(value), f"{label}: 必须是有限数字")
    require(not nonnegative or value >= 0, f"{label}: 不得为负")
    return float(value)


def vector(value, label, nonnegative=False):
    require(isinstance(value, list) and len(value) == 3, f"{label}: 必须是三维数组")
    return [finite_number(v, f"{label}[{i}]", nonnegative) for i, v in enumerate(value)]


def nullable_vector(value, label, nonnegative=False):
    return None if value is None else vector(value, label, nonnegative)


def string(value, label):
    require(isinstance(value, str) and value.strip(), f"{label}: 不能为空")
    return value


def unique_id(items, label):
    seen = set()
    for index, item in enumerate(items):
        require(isinstance(item, dict), f"{label}[{index}]: 必须为对象")
        ident = string(item.get("id"), f"{label}[{index}].id")
        require(ident not in seen, f"{label}: 重复 id {ident}")
        seen.add(ident)
    return seen


def ref_ids(item, label, source_ids):
    refs = item.get("source_ids")
    require(isinstance(refs, list) and all(isinstance(x, str) for x in refs), f"{label}.source_ids: 必须为字符串数组")
    require(len(refs) == len(set(refs)), f"{label}.source_ids: 重复引用")
    require(set(refs) <= source_ids, f"{label}.source_ids: 引用了不存在的 source")


def unknowns(item, label):
    values = item.get("unknowns")
    require(isinstance(values, list) and all(isinstance(x, str) and x.strip() for x in values), f"{label}.unknowns: 必须为非空字符串数组")
    return values


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_finite_tree(value, label):
    # Python 的浮点运算可能得到 inf/nan；报告输出前再次逐层检查。
    if type(value) is float:
        require(math.isfinite(value), f"{label}: 计算溢出或非有限结果")
    elif isinstance(value, dict):
        for key, item in value.items():
            ensure_finite_tree(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            ensure_finite_tree(item, f"{label}[{index}]")


def validate(data, input_path, source_hashes):
    require(isinstance(data, dict), "顶层必须是对象")
    require(data.get("schema") == INPUT_SCHEMA, "输入 schema 不匹配")
    version = string(data.get("version"), "version")
    require(data.get("evidence_kind") in ("actual_project_registry", "synthetic_fixture"),
            "evidence_kind 必须明确为 actual_project_registry 或 synthetic_fixture")
    root_raw = string(data.get("source_root"), "source_root")
    root = Path(root_raw)
    require(root.is_absolute() and root.is_dir(), "source_root 必须是存在的绝对目录")
    sources = data.get("sources")
    require(isinstance(sources, list) and sources, "sources 不能为空")
    source_ids = unique_id(sources, "sources")
    views = set()
    for source in sources:
        label = f"sources[{source['id']}]"
        rel = Path(string(source.get("path"), f"{label}.path"))
        require(not rel.is_absolute() and ".." not in rel.parts, f"{label}.path: 必须是项目内相对路径")
        path = (root / rel).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file(), f"{label}.path: 文件不存在或越出项目根")
        expected = string(source.get("sha256"), f"{label}.sha256").lower()
        require(len(expected) == 64 and all(c in "0123456789abcdef" for c in expected), f"{label}.sha256: 格式错误")
        actual = hash_file(path)
        source_hashes.append({"id": source["id"], "path": rel.as_posix(),
                              "declared_sha256": expected, "actual_sha256": actual,
                              "match": actual == expected})
        require(actual == expected, f"{label}.sha256: 来源文件失配 {rel.as_posix()}")
        kind = string(source.get("evidence_type"), f"{label}.evidence_type")
        require(kind in SOURCE_KINDS, f"{label}.evidence_type: 不支持的来源类型")
        scope = string(source.get("scope"), f"{label}.scope")
        if kind == "r1_view":
            require(path.suffix.lower() == ".svg", f"{label}: R1 五视图来源必须为 SVG")
            require(scope in VIEWS and scope not in views, f"{label}: R1 五视图 scope 错误或重复")
            views.add(scope)
        source_hashes[-1].update({"evidence_type": kind, "scope": scope})
    require(views == VIEWS, "R1 五视图来源缺失: " + ", ".join(sorted(VIEWS - views)))

    parts = data.get("parts")
    require(isinstance(parts, list) and parts, "parts 不能为空")
    part_ids = unique_id(parts, "parts")
    missing = []
    for part in parts:
        label = f"parts[{part['id']}]"
        string(part.get("name"), f"{label}.name")
        string(part.get("role"), f"{label}.role")
        require(type(part.get("quantity")) is int and part["quantity"] > 0, f"{label}.quantity: 必须为正整数")
        require(type(part.get("included_in_head_mass")) is bool, f"{label}.included_in_head_mass: 必须为布尔值")
        require(type(part.get("critical")) is bool, f"{label}.critical: 必须为布尔值")
        ref_ids(part, label, source_ids)
        u = unknowns(part, label)
        for field, is_dimension in (("mass", False), ("center", False), ("envelope", True)):
            value = part.get(field + ("_g" if field == "mass" else "_mm"))
            basis = part.get(field + "_basis")
            require(basis in BASES, f"{label}.{field}_basis: 无效")
            if field == "mass":
                if value is not None:
                    finite_number(value, f"{label}.mass_g", True)
                    require(not part["included_in_head_mass"] or value > 0,
                            f"{label}.mass_g: 头部部件已知质量必须大于0，未知请用 null")
            elif value is not None:
                vector(value, f"{label}.{field}_mm", is_dimension)
                if is_dimension:
                    require(all(v > 0 for v in value), f"{label}.{field}_mm: 已知尺寸必须大于0")
            require((value is None) == (basis == "unknown"), f"{label}.{field}: 值与依据等级不一致")
            if value is None:
                if part["included_in_head_mass"] or field == "envelope":
                    missing.append(f"{part['id']}.{field}")
                require(u, f"{label}.{field}: null 时 unknowns 必须说明")
            elif not part["source_ids"]:
                require(basis == "design_assumption", f"{label}.{field}: 非假设值需要来源")

    connections = data.get("connections")
    require(isinstance(connections, list), "connections 必须为数组")
    unique_id(connections, "connections")
    for connection in connections:
        label = f"connections[{connection['id']}]"
        require(connection.get("from_part") in part_ids and connection.get("to_part") in part_ids, f"{label}: 端点部件不存在")
        string(connection.get("interface_type"), f"{label}.interface_type")
        ref_ids(connection, label, source_ids)
        u = unknowns(connection, label)
        require(connection.get("verified") is False, f"{label}.verified: 本轮不得声明实物已验证")
        for key in ("connector_envelope_mm", "route_length_mm", "min_bend_radius_mm"):
            value = connection.get(key)
            if value is None:
                missing.append(f"{connection['id']}.{key}")
                require(u, f"{label}.{key}: null 时 unknowns 必须说明")
            elif key == "connector_envelope_mm":
                vector(value, f"{label}.{key}", True)
                require(all(v > 0 for v in value), f"{label}.{key}: 已知尺寸必须大于0")
            else:
                finite_number(value, f"{label}.{key}", True)
                require(value > 0, f"{label}.{key}: 已知长度必须大于0")

    supports = data.get("supports")
    require(isinstance(supports, dict), "supports 必须为对象")
    points = supports.get("points_mm")
    if points is not None:
        require(isinstance(points, list) and len(points) == 3, "supports.points_mm: 需要鼻托合点、左耳、右耳三个点")
        points = [vector(point, f"supports.points_mm[{i}]") for i, point in enumerate(points)]
        area = ((points[1][0] - points[0][0]) * (points[2][1] - points[0][1])
                - (points[2][0] - points[0][0]) * (points[1][1] - points[0][1]))
        require(abs(area) > 1e-6, "三点支撑投影退化或共线")
    else:
        missing.append("supports.points_mm")
    force = nullable_vector(supports.get("cable_force_n"), "supports.cable_force_n")
    application = nullable_vector(supports.get("cable_application_mm"), "supports.cable_application_mm")
    if force is None:
        missing.append("supports.cable_force_n")
    if application is None:
        missing.append("supports.cable_application_mm")
    require((force is None) == (application is None), "外线力与作用点必须同时给出或同时未知")
    approvals = data.get("approvals")
    require(isinstance(approvals, dict) and approvals.get("appearance_confirmed") is False
            and approvals.get("formal_cad_authorized") is False, "当前审批状态必须为 false")
    checks = data.get("design_checks")
    require(isinstance(checks, list), "design_checks 必须为数组")
    unique_id(checks, "design_checks")
    for check in checks:
        label = f"design_checks[{check['id']}]"
        string(check.get("category"), f"{label}.category")
        require(check.get("status") in CHECK_STATES, f"{label}.status: 无效")
        string(check.get("detail"), f"{label}.detail")
        ref_ids(check, label, source_ids)
        if check["status"] == "not_applicable":
            require(check["source_ids"], f"{label}: not_applicable 需要来源与理由")
        if check["status"] in ("needs_measurement", "needs_validation"):
            missing.append(f"design_check:{check['id']}:{check['status']}")
    probes = data.get("analysis_probes", [])
    require(isinstance(probes, list), "analysis_probes 必须为数组")
    unique_id(probes, "analysis_probes")
    for probe in probes:
        label = f"analysis_probes[{probe['id']}]"
        require(probe.get("part_id") in part_ids, f"{label}.part_id: 部件不存在")
        require(probe.get("axis") in ("x", "y", "z"), f"{label}.axis: 无效")
        finite_number(probe.get("coordinate_mm"), f"{label}.coordinate_mm")
        require(probe.get("coordinate_basis") in BASES - {"unknown"}, f"{label}.coordinate_basis: 无效")
        string(probe.get("description"), f"{label}.description")
        ref_ids(probe, label, source_ids)
        require(probe["source_ids"] or probe["coordinate_basis"] == "design_assumption",
                f"{label}: 非假设坐标需要来源")
    return version, source_hashes, missing, points, force, application


def solve_three_supports(points, center, mass_g, force, application):
    # 仅解竖直反力；水平线力需额外约束，不能由三个竖直接触点独立平衡。
    area = ((points[1][0] - points[0][0]) * (points[2][1] - points[0][1])
            - (points[2][0] - points[0][0]) * (points[1][1] - points[0][1]))
    require(abs(area) > 1e-6, "三点支撑投影退化或共线")
    weight = mass_g / 1000 * 9.80665
    fx, fy, fz = force
    ax, ay, az = application
    if abs(fx) > 1e-12 or abs(fy) > 1e-12:
        return {"status": "unsupported_horizontal_constraint",
                "reason": "三点仅竖直支撑模型无法平衡水平线力；需另给水平约束",
                "horizontal_force_unbalanced_n": [fx, fy],
                "yaw_moment_unbalanced_nmm": ax * fy - ay * fx,
                "reactions_n": None, "negative_reaction_points": [], "conditional": True}
    total = weight - fz
    mx = weight * center[0] + az * fx - ax * fz
    my = weight * center[1] - ay * fz + az * fy
    x0, y0 = points[0][:2]
    x1, y1 = points[1][:2]
    x2, y2 = points[2][:2]
    r1 = ((mx - total * x0) * (y2 - y0) - (my - total * y0) * (x2 - x0)) / area
    r2 = ((my - total * y0) * (x1 - x0) - (mx - total * x0) * (y1 - y0)) / area
    r0 = total - r1 - r2
    reactions = [r0, r1, r2]
    return {"model": "three_vertical_point_reactions", "point_order": ["nose", "left_ear", "right_ear"],
            "assumptions": ["刚体静力、重力沿-Z、三接触点仅提供+Z竖直反力",
                            "线力按给定矢量和作用点计入力矩；若有水平分量，另需未建模的水平约束",
                            "鼻托与双耳真实接触面积、夹持和摩擦未建模"],
            "reactions_n": reactions,
            "negative_reaction_points": [name for name, r in zip(("nose", "left_ear", "right_ear"), reactions) if r < -1e-9],
            "horizontal_force_unbalanced_n": [fx, fy],
            "conditional": True}


def analyze(data, points, force, application, missing):
    head = [p for p in data["parts"] if p["included_in_head_mass"]]
    known = [p for p in head if p["mass_g"] is not None]
    known_mass = sum(p["mass_g"] * p["quantity"] for p in known)
    center_parts = [p for p in known if p["center_mm"] is not None]
    center_mass = sum(p["mass_g"] * p["quantity"] for p in center_parts)
    center = ([sum(p["mass_g"] * p["quantity"] * p["center_mm"][i] for p in center_parts) / center_mass
               for i in range(3)] if center_mass > 0 else None)
    all_mass_known = len(known) == len(head) and bool(head)
    all_center_known = all_mass_known and all(p["center_mm"] is not None for p in known)
    coverage = any(c["id"] == "all_components_included" and c["status"] == "documented" and c["source_ids"]
                   for c in data["design_checks"])
    mass_complete = all_mass_known and coverage and known_mass > 0
    center_complete = mass_complete and all_center_known
    conditional = any(p["mass_basis"] != "measured" or p["center_basis"] != "measured" for p in known)
    mass = {"known_head_subtotal_g": known_mass, "known_head_part_ids": [p["id"] for p in known],
            "missing_head_mass_ids": [p["id"] for p in head if p["mass_g"] is None],
            "known_center_subset_g": center_mass, "known_center_subset_mm": center,
            "listed_head_masses_complete": all_mass_known,
            "listed_head_centers_complete": all_center_known,
            "all_components_included_documented": coverage,
            "assembly_mass_complete": mass_complete, "assembly_center_complete": center_complete,
            "assembly_total_g": known_mass if mass_complete else None,
            "assembly_center_mm": center if center_complete else None,
            "evidence_level": "conditional" if conditional else "measured_subset",
            "note": "小计不代表整副总重；有来源的完整清单与全部头部质量才能给总重条件估计，三维重心还需全部部件中心。"}
    support = {"status": "not_calculated", "reason": "完整质量/重心、三点或外线输入不足"}
    if center_complete and points is not None and force is not None:
        result = solve_three_supports(points, center, known_mass, force, application)
        support = {"status": "conditional_result", **result}
        if result.get("status") == "unsupported_horizontal_constraint":
            support["status"] = "unsupported_horizontal_constraint"
            missing.append("unsupported_horizontal_constraint")
        if result["negative_reaction_points"]:
            missing.append("negative_reaction:" + ",".join(result["negative_reaction_points"]))
    probes = []
    by_id = {p["id"]: p for p in data["parts"]}
    for item in data.get("analysis_probes", []):
        part = by_id[item["part_id"]]
        if part["mass_g"] is None:
            probes.append({"id": item["id"], "status": "not_calculated", "reason": "部件单件质量未知"})
            missing.append(f"analysis_probe:{item['id']}:mass")
            continue
        probes.append({"id": item["id"], "status": "conditional_probe", "part_id": part["id"],
                       "axis": item["axis"], "coordinate_mm": item["coordinate_mm"],
                       "single_part_mass_g": part["mass_g"],
                       "single_part_axis_mass_moment_gmm": part["mass_g"] * item["coordinate_mm"],
                       "mass_basis": part["mass_basis"], "coordinate_basis": item["coordinate_basis"],
                       "description": item["description"],
                       "note": "单件单轴条件质量矩，不进入真实重心或完整平衡计算。"})
    return mass, support, probes


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        stream.write(content)
        temp = Path(stream.name)
    os.replace(temp, path)


def write_results(out, report):
    # 每次运行都用本轮状态覆盖固定结果；失败不留下上一轮有效报告。
    atomic_text(out / "readiness.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    lines = ["# 眼镜设计离线检查", "", f"- 运行：{report['run_id']}",
             f"- 软件：{report['software_status']}；设计：{report['design_status']}；实机：{report['physical_status']}",
             f"- 制造放行/平衡/佩戴：false / false / false"]
    if report["failure_reasons"]:
        lines += ["", "## 失败原因", ""] + [f"- {x}" for x in report["failure_reasons"]]
    if report.get("mass"):
        m = report["mass"]
        lines += ["", "## 质量", "", f"- 已知头部小计：{m['known_head_subtotal_g']:.3f} g",
                  f"- 整副总重：{m['assembly_total_g'] if m['assembly_total_g'] is not None else '未知'}",
                  f"- 条件：{m['note']}"]
    if report.get("support"):
        s = report["support"]
        lines += ["", "## 支撑", "", f"- 状态：{s['status']}"]
        if s.get("negative_reaction_points"):
            lines += [f"- 负反力：{', '.join(s['negative_reaction_points'])}"]
        if s.get("reason"):
            lines += [f"- 原因：{s['reason']}"]
    if report.get("analysis_probes"):
        lines += ["", "## 条件参考计算", ""]
        for probe in report["analysis_probes"]:
            value = probe.get("single_part_axis_mass_moment_gmm")
            lines += [f"- {probe['id']}：{value if value is not None else '不可计算'} g·mm；{probe.get('note', probe.get('reason', ''))}"]
    if report.get("pending_approvals"):
        lines += ["", "## 待确认", ""] + [f"- {x}" for x in report["pending_approvals"]]
    if report["missing_items"]:
        shown = report["missing_items"][:20]
        lines += ["", f"## 集中缺项（共 {len(report['missing_items'])} 项）", ""]
        lines += [f"- {x}" for x in shown]
        if len(report["missing_items"]) > len(shown):
            lines += [f"- 其余 {len(report['missing_items']) - len(shown)} 项见 readiness.json 的 missing_items。"]
    atomic_text(out / "review.md", "\n".join(lines) + "\n")


def run(input_path, out):
    report = {"schema": OUTPUT_SCHEMA, "tool_version": TOOL_VERSION,
              "check_design_sha256": hash_file(Path(__file__).resolve()),
              "run_id": str(uuid.uuid4()),
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "input_path": str(input_path.resolve()), "evidence_kind": None, "run_type": None,
              "input_version": None, "input_sha256": None, "source_hashes": [], "executed_checks": [],
              "software_status": "failed", "design_status": "invalid_input", "physical_status": "not_tested",
              "manufacturing_release": False, "balance_verified": False, "wearing_verified": False,
              "failure_reasons": [], "missing_items": [], "mass": None, "support": None,
              "analysis_probes": [], "approvals": None, "pending_approvals": []}
    try:
        report["input_sha256"] = hash_file(input_path)
        data = json.loads(input_path.read_text(encoding="utf-8"))
        report["executed_checks"].append("json_parse")
        if isinstance(data, dict):
            report["input_version"] = data.get("version") if isinstance(data.get("version"), str) else None
            kind = data.get("evidence_kind")
            report["evidence_kind"] = kind if isinstance(kind, str) else None
            report["run_type"] = report["evidence_kind"]
        report["executed_checks"].append("input_validation_started")
        version, hashes, missing, points, force, application = validate(data, input_path, report["source_hashes"])
        report["executed_checks"] += ["input_schema_and_references", "source_sha256", "r1_five_views", "numeric_and_unknowns"]
        report["input_version"] = version
        report["source_hashes"] = hashes
        report["approvals"] = data["approvals"]
        report["pending_approvals"] = [key for key, approved in data["approvals"].items() if approved is False]
        mass, support, probes = analyze(data, points, force, application, missing)
        ensure_finite_tree([mass, support, probes], "analysis")
        report["executed_checks"] += ["head_mass_and_center", "three_point_vertical_support_if_complete",
                                      "conditional_axis_mass_probes", "approvals_and_missing_items"]
        report["mass"], report["support"] = mass, support
        report["analysis_probes"] = probes
        report["missing_items"] = sorted(set(missing))
        report["software_status"] = "passed"
        report["design_status"] = ("awaiting_physical_inputs" if missing or not mass["assembly_center_complete"]
                                   else "awaiting_physical_validation")
    except (OSError, UnicodeError, json.JSONDecodeError, InvalidInput, KeyError, TypeError,
            OverflowError) as exc:
        report["failure_reasons"].append(str(exc))
        report["missing_items"] = ["修正本轮输入或来源文件后重新运行"]
        report["mass"], report["support"], report["analysis_probes"] = None, None, []
    write_results(out, report)
    return 0 if report["software_status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description="离线眼镜设计输入与条件受力检查")
    parser.add_argument("--input", type=Path, default=PACKAGE / "inputs" / "design_registry.json")
    parser.add_argument("--out", type=Path, default=PACKAGE / "results" / "current")
    args = parser.parse_args()
    return run(args.input, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
