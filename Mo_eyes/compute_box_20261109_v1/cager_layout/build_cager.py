"""Cager 同盒旁置占位模型；所有未知实物坐标保持 null。"""
import json
import math
from pathlib import Path

import cadquery as cq

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "parameters.json").read_text(encoding="utf-8"))
A = P["assumption"]


def box(x, y, z, sx, sy, sz):
    return cq.Workplane("XY").box(sx, sy, sz, centered=False).translate((x, y, z)).val()


def dims(battery=None):
    bx, by, bz = battery or A["battery_placeholder_xyz"]
    wall = A["wall"]
    ew = P["fact"]["carrier_xy"][0] + 2*A["electronics_side_clearance"]
    bw = bx + 2*A["battery_side_clearance"]
    board_y = wall + A["body_side_clearance"]
    battery_y = wall + A["body_side_clearance"]
    D = wall*2 + A["body_side_clearance"] + max(by, P["fact"]["carrier_xy"][1]) + A["front_service_corridor"]
    W = wall*2 + ew + A["separator"] + bw
    pcb_z = A["floor"] + A["carrier_bottom_stack"] + 2
    H = max(pcb_z + A["carrier_pcb_thickness"] + A["carrier_top_stack"] + 8,
            A["floor"] + bz + 12) + A["lid"]
    return {"W": W, "D": D, "H": H, "e0":wall, "e1":wall+ew,
            "b0":wall+ew+A["separator"], "b1":W-wall,
            "board_origin": [wall+A["electronics_side_clearance"], board_y, pcb_z],
            "battery_origin": [wall+ew+A["separator"]+A["battery_side_clearance"], battery_y, A["floor"]+3.2],
            "battery_xyz": [bx,by,bz], "corridor_y0":D-wall-A["front_service_corridor"]}


def route(d):
    """仅估算占位路线，不推定实物端口或弯曲半径。"""
    battery = d["battery_origin"]; board=d["board_origin"]
    # 工作口位全部来自参数假设；线长仅从C公头尾部到15V取电头母座入口。
    fx,fy=A["battery_C1_port_face_fraction_xy"]
    c1 = [battery[0]+fx*d["battery_xyz"][0],
          battery[1]+fy*d["battery_xyz"][1],
          battery[2]+A["battery_C1_port_height_from_battery_bottom_mm"]]
    dc = [board[i]+A["carrier_DC_work_point_offset_from_board_xyz"][i] for i in range(3)]
    tail=[c1[0],c1[1]+A["plug_usb_c_xyz"][1],c1[2]]
    female=[dc[0],dc[1]+A["adapter_head_xyz"][1],dc[2]]
    corner_y=d["corridor_y0"]+A["cable_corridor_from_start_mm"]
    pts=[tail,[tail[0],corner_y,tail[2]],[female[0],corner_y,female[2]],female]
    length=sum(math.dist(x,y) for x,y in zip(pts,pts[1:]))+A["route_service_allowance_mm"]
    return {"assumed_C1_port_uvw":c1,"assumed_DC_work_point_uvw":dc,
            "cable_start_C_plug_tail_uvw":tail,"cable_end_female_entry_uvw":female,
            "assumed_waypoints_uvw":pts,"assumed_waypoints_XYZ":[[x,z,d["D"]-y] for x,y,z in pts],
            "estimated_required_mm":round(length,1),
            "candidate_fit_by_mm":{str(x):round(length,1)<=x for x in A["candidate_cc_cable_mm"]},
            "bend_radius_verified":False,"corner_geometry_only_schematic":True,
            "actual_port_alignment_verified":False}


def build(battery=None, output_dir=None, scenario_mode=False):
    d = dims(battery); w=A["wall"]; floor=A["floor"]
    base = box(0,0,0,d["W"],d["D"],d["H"]-A["lid"]).cut(
        box(w,w,floor,d["W"]-2*w,d["D"]-2*w,d["H"]))
    # 分仓隔板到前方线束廊道止住；线路绕过端部，绝不穿越实体隔板。
    base = base.fuse(box(d["e1"],w,floor,A["separator"],d["corridor_y0"]-w,d["H"]-A["lid"]-floor))
    # 电池沿+X侧抽，前方线束先断开再抽出。
    bo=d["battery_origin"]; bx,by,bz=d["battery_xyz"]
    base = base.cut(box(d["W"]-w-0.1,bo[1]-3,floor,d["W"],by+6,bz+7))
    # 电子仓服务面开整片可替换面板；实际接口开孔坐标未定。
    base = base.cut(box(8,d["D"]-w-0.1,8,d["e1"]-16,w+0.3,25))
    # 两处侧向通风口只表示候选风道，不据此推算真实散热。
    for y in (95,125):
        base=base.cut(box(-0.1,y,28,w+0.2,18,9))
    # 电子侧六孔柱只按已知载板孔图占位，底部SSD包络另行检查。
    for hx,hy in P["fact"]["carrier_holes_xy"]:
        cx=d["board_origin"][0]+hx;cy=d["board_origin"][1]+hy
        post=cq.Solid.makeCylinder(3.1,d["board_origin"][2]-floor,cq.Vector(cx,cy,floor))
        base=base.fuse(post).cut(cq.Solid.makeCylinder(1.35,d["board_origin"][2]+0.2,cq.Vector(cx,cy,-0.1)))
    # 上盖本壳螺钉座与载板六孔是两套独立孔位。
    # 圆座半径3.5，中心距外壁5.4：与2.4mm侧壁搭接0.5mm；中列接到隔板。
    lid_centers=[(5.4,5.4),(d["e1"]-1.0,5.4),(5.4,d["D"]-5.4),(d["e1"]-1.0,d["D"]-5.4),
                 (d["W"]-5.4,5.4),(d["W"]-5.4,d["D"]-5.4)]
    for cx,cy in lid_centers:
        base=base.fuse(cq.Solid.makeCylinder(3.5,7,cq.Vector(cx,cy,d["H"]-A["lid"]-7)))
        base=base.cut(cq.Solid.makeCylinder(1.4,7.2,cq.Vector(cx,cy,d["H"]-A["lid"]-7)))
    # 头腰线束从左侧候选过线口出壳，外侧止拉环可拆；软线廊道不是零件。
    base=base.cut(box(-0.1,88,15,w+0.2,12,15))
    for yy in (84,104):
        base=base.cut(cq.Solid.makeCylinder(1.4,w+0.2,cq.Vector(-0.1,yy,23),cq.Vector(1,0,0)))
    tray=box(bo[0]-3,bo[1]-3,floor+1,bx+6,by+6,2).fuse(
        box(bo[0]-3,bo[1]-3,floor+1,2,by+6,7)).fuse(
        box(bo[0]+bx+1,bo[1]-3,floor+1,2,by+6,7))
    lid=box(0,0,d["H"]-A["lid"],d["W"],d["D"],A["lid"])
    for cx,cy in lid_centers:
        lid=lid.cut(cq.Solid.makeCylinder(1.7,A["lid"]+0.2,cq.Vector(cx,cy,d["H"]-A["lid"]-0.1)))
    board=box(*d["board_origin"],*P["fact"]["carrier_xy"],A["carrier_pcb_thickness"])
    for hx,hy in P["fact"]["carrier_holes_xy"]:
        board=board.cut(cq.Solid.makeCylinder(1.35,A["carrier_pcb_thickness"]+0.2,
                   cq.Vector(d["board_origin"][0]+hx,d["board_origin"][1]+hy,d["board_origin"][2]-0.1)))
    top=box(d["board_origin"][0],d["board_origin"][1],
            d["board_origin"][2]+A["carrier_pcb_thickness"],*A["top_stack_xy"],A["carrier_top_stack"])
    ssd=box(d["board_origin"][0]+(100-A["bottom_ssd_envelope_xy"][0])/2,
            d["board_origin"][1]+(79-A["bottom_ssd_envelope_xy"][1])/2,
            d["board_origin"][2]-A["carrier_bottom_stack"],
            *A["bottom_ssd_envelope_xy"],A["carrier_bottom_stack"])
    pack=box(*bo,*d["battery_xyz"])
    r=route(d)
    p1,p2,p3,p4=r["assumed_waypoints_uvw"]
    c1=r["assumed_C1_port_uvw"];dc=r["assumed_DC_work_point_uvw"]
    plug_c=box(c1[0]-A["plug_usb_c_xyz"][0]/2,c1[1],c1[2]-A["plug_usb_c_xyz"][2]/2,*A["plug_usb_c_xyz"])
    adapter=box(dc[0]-A["adapter_head_xyz"][0]/2,dc[1],dc[2]-A["adapter_head_xyz"][2]/2,*A["adapter_head_xyz"])
    plug_dc=box(dc[0]-A["plug_dc_xyz"][0]/2,dc[1]-A["plug_dc_xyz"][1],dc[2]-A["plug_dc_xyz"][2]/2,*A["plug_dc_xyz"])
    # 线缆仅为中心线路径的圆柱占位，实际接头方向与最小弯曲半径仍待实测。
    cable=[]
    for a,b in zip((p1,p2,p3),(p2,p3,p4)):
        v=cq.Vector(*(b[i]-a[i] for i in range(3)))
        cable.append(cq.Solid.makeCylinder(A["cable_radius"],v.Length,cq.Vector(*a),v.normalized()))
    cable_shape=cq.Compound.makeCompound(cable)
    head_corridor=box(-A["head_waist_corridor_width"],24,15,A["head_waist_corridor_width"],80,15)
    strain_relief=box(-12,86,15,12,16,16).cut(box(-12.1,91,20,12.2,6,6))
    for yy in (84,104):
        strain_relief=strain_relief.fuse(box(-4,yy-3,19,4,6,8))
        strain_relief=strain_relief.cut(cq.Solid.makeCylinder(1.4,4.2,cq.Vector(-4.1,yy,23),cq.Vector(1,0,0)))
    old_parts={"base":base,"removable_lid":lid,"battery_tray":tray,
           "C1201_PCB_placeholder":board,"NX_top_stack_placeholder":top,"SSD_bottom_envelope_ASSUMED":ssd,
           "Cager_UNKNOWN_xyz_placeholder":pack,
           "USB_C1_plug_ASSUMED":plug_c,"CC_cable_path_ASSUMED":cable_shape,
           "15V_female_adapter_ASSUMED":adapter,"DC5521_plug_ASSUMED":plug_dc,
           "strain_relief_candidate":strain_relief}
    # 旧构造(u,v,w)旋转成腰部装配坐标(X,Y,Z)=(u,w,D-v)，电池长边竖直。
    def orient(shape):
        return shape.rotate((0,0,0),(1,0,0),-90).translate((0,0,d["D"]))
    parts={k:orient(v) for k,v in old_parts.items()}
    corridor_envelope=orient(head_corridor)  # 仅用于占位干涉，不导出为制造零件。
    # 贴身侧Y=0外加穿带槽板和四处穿壳紧固候选。
    belt=box(16,-8,45,d["W"]-32,5,d["D"]-90)
    for x in (31,d["W"]-39):
        belt=belt.cut(box(x,-8.1,d["D"]/2-A["belt_width_placeholder"]/2,8,5.2,A["belt_width_placeholder"]))
    for x in (46,d["W"]-54):
        for z in (65,d["D"]-65):
            belt=belt.fuse(box(x,-3,z,8,3,8))
            fastener=cq.Solid.makeCylinder(1.6,11,cq.Vector(x+4,-8.1,z+4),cq.Vector(0,1,0))
            belt=belt.cut(fastener);parts["base"]=parts["base"].cut(fastener)
    parts["belt_mount_candidate"]=belt
    out=Path(output_dir) if output_dir else ROOT/"exports"
    out.mkdir(parents=True,exist_ok=True)
    assembly=cq.Assembly(name="Cager_layout_PLACEHOLDER_not_manufacturing")
    for name,shape in parts.items():
        assembly.add(shape,name=name,color=cq.Color(0.85,0.67,0.25) if "placeholder" in name.lower() or "ASSUMED" in name else cq.Color(0.52,0.63,0.72))
        if name in ("base","removable_lid","battery_tray","belt_mount_candidate","strain_relief_candidate"):
            cq.exporters.export(shape,str(out/(name+".stl")))
    assembly.save(str(out/"Cager_layout_PLACEHOLDER.step"))
    r["assumed_waypoints_XYZ"]=[[x,z,d["D"]-y] for x,y,z in r["assumed_waypoints_uvw"]]
    # 每一对实体均列入矩阵。线廊只作为不可制造的空间检查，不算零件。
    permitted={frozenset(x) for x in (("CC_cable_path_ASSUMED","USB_C1_plug_ASSUMED"),
                                      ("CC_cable_path_ASSUMED","15V_female_adapter_ASSUMED"))}
    physical_names=("base","removable_lid","battery_tray","belt_mount_candidate","strain_relief_candidate")
    part_solid_counts={k:len(v.Solids()) for k,v in parts.items()}
    names=list(parts);pairwise=[]
    for i,a_name in enumerate(names):
        for b_name in names[i+1:]:
            vol=parts[a_name].intersect(parts[b_name]).Volume()
            pairwise.append({"a":a_name,"b":b_name,"overlap_mm3":round(vol,6),
                             "kind":"allowed_connector_mating" if vol>1e-5 and frozenset((a_name,b_name)) in permitted else
                                    ("interference" if vol>1e-5 else "clear")})
    # 断开软线后在离散位置检查托盘+电池相对整个固定组件，不能代表连续扫掠。
    extraction=[]
    fixed={k:v for k,v in parts.items() if k in ("base","removable_lid","belt_mount_candidate",
                                                     "C1201_PCB_placeholder","NX_top_stack_placeholder","SSD_bottom_envelope_ASSUMED")}
    for dx in (0,20,50,bx+20):
        moved={k:parts[k].translate(cq.Vector(dx,0,0)) for k in ("battery_tray","Cager_UNKNOWN_xyz_placeholder")}
        hits=[{"moving":mk,"fixed":fk,"overlap_mm3":round(ms.intersect(fs).Volume(),6)}
              for mk,ms in moved.items() for fk,fs in fixed.items() if ms.intersect(fs).Volume()>1e-5]
        extraction.append({"travel_mm":dx,"collisions":hits,"sample_clear":not hits})
    import vtk
    stl_checks={}
    for name in ("base","removable_lid","battery_tray","belt_mount_candidate","strain_relief_candidate"):
        reader=vtk.vtkSTLReader();reader.SetFileName(str(out/(name+".stl")));reader.Update()
        poly=reader.GetOutput();edge=vtk.vtkFeatureEdges();edge.SetInputData(poly)
        edge.BoundaryEdgesOn();edge.FeatureEdgesOff();edge.NonManifoldEdgesOff();edge.ManifoldEdgesOff();edge.Update()
        conn=vtk.vtkPolyDataConnectivityFilter();conn.SetInputData(poly);conn.SetExtractionModeToAllRegions();conn.Update()
        mass=vtk.vtkMassProperties();mass.SetInputData(poly);mass.Update()
        stl_checks[name]={"triangles":poly.GetNumberOfCells(),"boundary_edges":edge.GetOutput().GetNumberOfCells(),
                          "connected_regions":conn.GetNumberOfExtractedRegions(),"volume_mm3":round(mass.GetVolume(),4),
                          "watertight_positive_single_component":edge.GetOutput().GetNumberOfCells()==0 and mass.GetVolume()>0 and conn.GetNumberOfExtractedRegions()==1}
    imported=cq.importers.importStep(str(out/"Cager_layout_PLACEHOLDER.step"))
    step_solids=imported.val().Solids()
    step_check={"valid":imported.val().isValid() and all(s.isValid() and s.Volume()>0 for s in step_solids),
                "solid_count":len(step_solids),"volume_mm3":round(imported.val().Volume(),4)}
    scenario={}
    if not scenario_mode:
        for label,b in (("small",A["battery_small_xyz"]),("large",A["battery_large_xyz"])):
            sd,sc,_=build(battery=b,output_dir=ROOT/"scenarios"/label,scenario_mode=True)
            scenario[label]={"X_width_mm":sd["W"],"Y_outward_mm":sd["H"],"Z_height_mm":sd["D"],
                             "route_required_mm":sc["assumed_route"]["estimated_required_mm"],
                             "candidate_fit_by_mm":sc["assumed_route"]["candidate_fit_by_mm"],
                             "geometry_status":sc["validation_status"],
                             "interference_count":sum(x["kind"]=="interference" for x in sc["pairwise_matrix"]),
                             "extraction_samples_clear":all(x["sample_clear"] for x in sc["extraction_samples"])}
    connector_names=("USB_C1_plug_ASSUMED","15V_female_adapter_ASSUMED","DC5521_plug_ASSUMED","CC_cable_path_ASSUMED")
    def within_case(bb):
        return (bb.xmin>=-1e-5 and bb.xmax<=d["W"]+1e-5 and
                bb.ymin>=-1e-5 and bb.ymax<=d["H"]+1e-5 and
                bb.zmin>=-1e-5 and bb.zmax<=d["D"]+1e-5)
    connector_bounds={}
    for name in connector_names:
        bb=parts[name].BoundingBox()
        connector_bounds[name]=within_case(bb)
    c1=r["assumed_C1_port_uvw"]
    c1_on_face=0<=A["battery_C1_port_face_fraction_xy"][0]<=1 and A["battery_C1_port_face_fraction_xy"][1]==1 and bo[2]<=c1[2]<=bo[2]+bz
    # 负例直接调用同一边界规则，防止未来改参后把穿壳工作口当成可用。
    negative_checks={"200mm_cable_rejected_when_short":not r["candidate_fit_by_mm"].get("200",True),
                     "out_of_case_work_point_rejected":not within_case(box(d["W"]+10,10,10,12,12,12).BoundingBox())}
    # 负例：在电子仓空腔悬放一个盖座，布尔并集仍是两个实体，验收必须拒绝。
    floating_probe=parts["base"].fuse(cq.Solid.makeCylinder(3.5,7,cq.Vector(50,d["H"]/2,d["D"]/2)))
    negative_checks["floating_lid_boss_rejected"]=len(floating_probe.Solids())>1
    checks={"schema":"cager-layout-geometry/2","source_revision":P["revision"],
            "coordinate_transform":"(u,v,w)->(X,Y,Z)=(u,w,D-v); Y=0贴身背板，Z=0下缘，+X侧抽",
            "geometry_valid":{k:v.isValid() and v.Volume()>0 for k,v in parts.items()},
            "part_solid_counts":part_solid_counts,"physical_single_solid":{k:part_solid_counts[k]==1 for k in physical_names},
            "assumed_route":r,"dimensions_mm":{"X_width":d["W"],"Y_outward_from_back_panel":d["H"],
                                                "Y_total_including_belt_mount":d["H"]+A["belt_standoff"],"Z_height":d["D"]},
            "scenario_dimensions_mm":scenario,"pairwise_matrix":pairwise,"extraction_samples":extraction,
            "stl_checks":stl_checks,"step_roundtrip":step_check,
            "connector_bounds_inside_case":connector_bounds,"C1_assumed_on_battery_face":c1_on_face,
            "negative_checks":negative_checks,
            "carrier_hole_post_note":"孔距6mm的一对半径3.1mm柱相互融合为连体加强座；螺头与工具空间未验证",
            "corridor_envelope_vs_base_mm3":round(corridor_envelope.intersect(parts["base"]).Volume(),6),
            "physical_fit":"PENDING","bend_radius":"UNKNOWN","manufacturing_release":False}
    rigid_ok=all(checks["geometry_valid"].values()) and all(checks["physical_single_solid"].values()) and all(v["watertight_positive_single_component"] for v in stl_checks.values()) and step_check["valid"] and step_check["volume_mm3"]>0 and not any(p["kind"]=="interference" for p in pairwise) and all(e["sample_clear"] for e in extraction) and checks["corridor_envelope_vs_base_mm3"]<1e-5 and all(connector_bounds.values()) and c1_on_face and negative_checks["floating_lid_boss_rejected"] and negative_checks["out_of_case_work_point_rejected"]
    checks["validation_status"]="GEOMETRY_RIGID_PASS_ROUTE_PENDING" if rigid_ok else "GEOMETRY_FAIL"
    report=(ROOT/"geometry_check.json") if not scenario_mode else out/"geometry_check.json"
    report.write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    return d,checks,parts


if __name__ == "__main__":
    print(json.dumps(build()[1],ensure_ascii=False,indent=2))
