"""仅核本轮新几何、STL封闭及拆卸通道，不检查或运行任何硬件模型。"""

import hashlib
import json
from pathlib import Path
import cadquery as cq
import trimesh
from build_compute_box import build

ROOT=Path(__file__).resolve().parent


def main():
    d,parts=build()
    out=ROOT/"exports"
    shapes={p["name"]:p["shape"] for p in parts}
    geometry=[]
    for p in parts:
        name=p["name"]
        step=cq.importers.importStep(str(out/(name+".step"))).val()
        mesh=trimesh.load(str(out/(name+".stl")),force="mesh",process=True)
        geometry.append(dict(name=name,step_valid=step.isValid(),solid_count=len(step.Solids()),
            volume_mm3=step.Volume(),stl_watertight=bool(mesh.is_watertight),
            stl_positive_volume=bool(mesh.volume>0),mesh_volume_delta_ratio=abs(mesh.volume-step.Volume())/step.Volume()))
    base=shapes["B01_base_dual_chamber"]
    drawer=shapes["B04_battery_drawer"]
    lock=shapes["B05_drawer_lock_bar"]
    lid=shapes["B02_lid"]
    movements=[]
    for dx in [0,5,20,50,90,170]:
        common=drawer.translate((dx,0,0)).intersect(base).Volume()
        movements.append(dict(part="drawer",direction="+X",travel_mm=dx,
            base_overlap_mm3=common,lock_removed=True,passed=common<0.01))
    for dz in [0.2,5,50]:
        overlap=lid.translate((0,0,dz)).intersect(base).Volume()
        movements.append(dict(part="lid",direction="+Z",travel_mm=dz,
            base_overlap_mm3=overlap,passed=overlap<0.01))
    locked_overlap=drawer.translate((1,0,0)).intersect(lock).Volume()
    # 实体几何contact为零距离，不等于材料/螺钉/疲劳承载通过。
    contacts=[dict(a="base",b="drawer_support_rails",minimum_distance_mm=base.distance(drawer)),
              dict(a="base",b="belt_mount_standoff",minimum_distance_mm=base.distance(shapes["B06_belt_mount_standoff"])),
              dict(a="battery_pack",b="drawer_floor",minimum_distance_mm=shapes["U03_BATTERY_CANDIDATE_NOT_SELECTED"].distance(drawer)),
              dict(a="PCB",b="hole_mapped_cradle",minimum_distance_mm=shapes["E01_C1201_PCB_ASSUMED_thickness"].distance(shapes["B07_C1201_hole_mapped_cradle"]))]
    overlaps=[]
    for i,p in enumerate(parts):
        for q in parts[i+1:]:
            volume=p["shape"].intersect(q["shape"]).Volume()
            if volume>0.01:overlaps.append(dict(a=p["name"],b=q["name"],common_mm3=volume))
    clearances=dict(top_stack_to_lid_inside_mm=d["base_H"]-d["kit_top"],
        bottom_envelope_to_floor_mm=d["pcb_bottom"]-8-2.4,
        drawer_to_divider_mm=d["drawer_origin"][0]-d["b0"],
        battery_outer_to_hot_chamber_separator_mm=d["battery_origin"][0]-d["e1"],
        PCB_fixture_gap_mm=d["PCB_fixture_gap"],cradle_to_SSD_assumed_mm=0.8,
        nearest_post_edge_clearance_mm=1.2,
        divider_air_gap_mm=2,external_connector_service_depth_mm=d["external_cable_working_space_mm"])
    checks=[all(x["step_valid"] and x["solid_count"]==1 and x["stl_watertight"] and x["stl_positive_volume"] for x in geometry),
            all(x["passed"] for x in movements),len(overlaps)==0,locked_overlap>0.01]
    result=dict(scope="new_geometry_only_no_physical_assembly_or_thermal_claim",geometry=geometry,
        clearances=clearances,sampled_removal_paths=movements,
        drawer_lock_interference_at_1mm_mm3=locked_overlap,contacts=contacts,
        positive_volume_interferences=overlaps,all_requested_geometric_checks_passed=all(checks),
        carrier_mounting_proven=False,battery_retention_load_proven=False,
        thermal_safe=False,printable_does_not_mean_production_ready=True,
        file_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     [ROOT/"parameters.json",ROOT/"build_compute_box.py"]})
    (ROOT/"geometry_verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(all_checks=all(checks),part_count=len(parts),overlaps=overlaps,
        lock_blocks=locked_overlap,contacts=contacts),ensure_ascii=False,indent=2))
    return 0 if all(checks) else 1


if __name__=="__main__":
    raise SystemExit(main())
