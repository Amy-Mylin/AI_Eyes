"""计算盒布局样件：尺寸有来源或明确假设；不生成载板的虚构安装孔。"""

import json
from pathlib import Path
import cadquery as cq

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "parameters.json").read_text(encoding="utf-8"))


def derive(p, height=None, battery=None):
    a = p["ASSUMPTION"]
    bx, by = p["known_components"]["carrier_xy"]
    pack = battery or a["battery_pack_xyz"]
    wall = a["shell_wall"]
    e_width = bx + 2 * a["electronics_x_side_clearance"]
    e_depth = by + a["electronics_y_body_side_clearance"] + a["connector_unknown_zone_from_pcb_outer_y_edge"]
    b_width = pack[0] + a["battery_cavity_x_extra"]
    depth = max(e_depth, pack[1] + a["battery_cavity_y_extra"]) + 2 * wall
    width = 2 * wall + e_width + a["separator_total"] + b_width
    pcb_bottom = a["shell_floor"] + a["bottom_component_to_floor_clearance"] + a["bottom_components_from_pcb_bottom_including_ssd"]
    pcb_top = pcb_bottom + a["carrier_pcb_thickness"]
    top = height if height is not None else a["complete_top_stack_from_pcb_top_including_NX_connector_heatsink_fan"]
    kit_top = pcb_top + top
    battery_top = a["shell_floor"] + a["drawer_fit_gap"] + a["drawer_floor"] + pack[2]
    inner_top = max(kit_top + a["top_air_clearance"], battery_top + 18)
    return dict(W=width, D=depth, H=inner_top + a["lid_thickness"], base_H=inner_top,
                e0=wall, e1=wall+e_width, b0=wall+e_width+a["separator_total"],
                b1=width-wall, pcb_bottom=pcb_bottom, pcb_top=pcb_top,
                kit_top=kit_top, pack_xyz=pack, top_stack=top,
                frame_outer_xyz=[width+7.2, depth+12, inner_top+a["lid_thickness"]])


def block(x, y, z, dx, dy, dz):
    return cq.Workplane("XY").box(dx, dy, dz, centered=False).translate((x, y, z)).val()


def cylinder_z(x, y, z, radius, length):
    return cq.Solid.makeCylinder(radius, length, cq.Vector(x, y, z))


def bbox(shape):
    b = shape.BoundingBox()
    return {"min": [b.xmin,b.ymin,b.zmin], "max": [b.xmax,b.ymax,b.zmax],
            "size": [b.xlen,b.ylen,b.zlen]}


def build():
    a, d = P["ASSUMPTION"], derive(P)
    W,D,H,baseh = (d[k] for k in ["W","D","H","base_H"])
    wall, floor, lid = a["shell_wall"],a["shell_floor"],a["lid_thickness"]
    parts=[]

    def add(name, shape, rgb, status, printable=False, explosion=(0,0,0), note=""):
        parts.append(dict(name=name,shape=shape,color=rgb,status=status,printable=printable,
                          explosion=list(explosion),note=note))
        return shape

    base=block(0,0,0,W,D,baseh).cut(block(wall,wall,floor,W-2*wall,D-2*wall,baseh))
    # 两层隔板之间留2mm空气；它们只阻隔流道，热效能仍须实测。
    for x in [d["e1"], d["b0"]-2]:
        base=base.fuse(block(x,wall,floor,2,D-2*wall,baseh-floor))
    base=base.cut(block(d["e1"]-0.1,D-28,baseh-16,a["separator_total"]+0.2,14,8))
    # 电子仓外向服务开口；孔位不追随未经核实的板上连接器。
    base=base.cut(block(4.4,D-wall-0.1,6,d["e1"]-6.4,wall+0.2,baseh-10))
    # 电池侧抽孔与上盖分开，保留底托和上部锁止筋。
    tray_length=d["pack_xyz"][1]+a["drawer_y_extra_over_pack"]
    tray_y=(D-tray_length)/2
    mid=tray_y+tray_length/2
    tray_top=floor+a["drawer_fit_gap"]+a["drawer_floor"]+d["pack_xyz"][2]+1.6
    base=base.cut(block(W-wall-0.1,tray_y-0.6,floor,d["W"],tray_length+1.2,tray_top-floor+0.8))
    for y in [tray_y+8,tray_y+tray_length-11]:
        base=base.fuse(block(d["b0"],y,floor,d["b1"]-d["b0"],3,0.8))
    # 抽盒锁条的本壳导孔，从侧面拧入；坐标与主板无关。
    for y in [mid-19,mid+19]:
        base=base.cut(cq.Solid.makeCylinder(1.2,wall+0.2,cq.Vector(W-wall-0.1,y,tray_top+7),cq.Vector(1,0,0)))
    # 风道仅通电子仓：下前进风、上左排风，贴身背板封闭。
    for y in [20,34,48,62,76]:
        base=base.cut(block(-0.1,y,baseh-14,wall+0.2,9,7))
    for x in [14,32,50,68,86]:
        base=base.cut(block(x,D-wall-0.1,2.8,12,wall+0.2,2.4))
    # 壳体自己的上盖固定座，与载板安装孔没有关系。
    centers=[(5.4,5.4),(d["e1"]-3,5.4),(5.4,D-5.4),(d["e1"]-3,D-5.4),
             (W-5.4,5.4),(W-5.4,D-5.4)]
    for x,y in centers:
        base=base.fuse(cylinder_z(x,y,baseh-8,3.4,8))
        base=base.cut(cylinder_z(x,y,baseh-7.5,1.2,8))
    px=d["e0"]+6;py=wall+6
    holes=[(px+x,py+y) for x,y in P["known_components"]["carrier_mount_hole_xy"]]
    for x,y in holes:
        base=base.cut(cylinder_z(x,y,-0.1,1.35,floor+0.2))
    for x in [26,78]:
        for z in [15,H-15]:
            base=base.cut(cq.Solid.makeCylinder(1.7,wall+0.2,cq.Vector(x,-0.1,z),cq.Vector(0,1,0)))
    add("B01_base_dual_chamber",base,(0.53,0.62,0.70),"DESIGN_FIT_SAMPLE",True,note="C1201六孔按原厂坐标映射；上盖另有本壳设计孔。底部螺钉/螺母实配待核")
    lidshape=block(0,0,baseh,W,D,lid)
    for x,y in centers:
        lidshape=lidshape.cut(cylinder_z(x,y,baseh-0.1,1.6,lid+0.2))
    # 上盖不在电池上开热排风孔；电子侧仅留观察/通风开口。
    for x in [20,35,50,65,80]:
        lidshape=lidshape.cut(block(x,24,baseh-0.1,7,48,lid+0.2))
    add("B02_lid",lidshape,(0.77,0.83,0.88),"DESIGN_FIT_SAMPLE",True,(0,0,50))
    panel=block(4.8,D+0.2,6.4,d["e1"]-7.2,2.4,baseh-10.8)
    panel=panel.cut(block(8.8,D,10.4,d["e1"]-15.2,3,baseh-18.8))
    add("B03_replaceable_open_service_frame",panel,(0.18,0.35,0.47),"DESIGN_FIT_SAMPLE",True,(0,35,0),"这是大开口框，不是已定位的生产连接器面板")
    # 侧抽盒：承托电池、侧限位，外端挡板和拉手构成实体连接。
    tx=d["b0"]+0.8
    tw=d["b1"]-d["b0"]-1.6
    tz=floor+0.8
    drawer=block(tx,tray_y,tz,tw,tray_length,1.6)
    for y in [tray_y,tray_y+tray_length-1.2]:
        drawer=drawer.fuse(block(tx,y,tz,tw,1.2,tray_top-tz))
    drawer=drawer.fuse(block(tx,tray_y,tz,1.2,tray_length,tray_top-tz))
    drawer=drawer.fuse(block(tx+tw-1.2,tray_y,tz,W+2.4-(tx+tw-1.2),tray_length,tray_top-tz))
    drawer=drawer.fuse(block(W+2.4,mid-15,tz+8,4.8,30,5))
    add("B04_battery_drawer",drawer,(0.25,0.45,0.58),"DESIGN_FIT_SAMPLE",True,(90,0,0))
    # 单独锁止条压住抽盒外端，拆两颗壳体螺钉后才能侧抽；孔为本壳设计值。
    bar=block(W,mid-23,tray_top+5,5.6,46,5)
    bar=bar.fuse(block(W+2.6,mid-23,tray_top-9,3,46,16))
    for y in [mid-19,mid+19]:
        bar=bar.cut(cq.Solid.makeCylinder(1.7,6,cq.Vector(W-0.1,y,tray_top+7),cq.Vector(1,0,0)))
    add("B05_drawer_lock_bar",bar,(0.15,0.29,0.39),"DESIGN_FIT_SAMPLE",True,(105,0,18),"两个本壳螺钉位；下舌位于抽盒外挡板前0.2mm，必须卸锁条再侧抽。未实配/抗拉验证")
    # 腰带承载采用实体支座/带槽，贴身保留8mm衣物间距。
    mount=block(22,-12,10,60,4,H-20)
    for x in [22,74]:
        mount=mount.fuse(block(x,-8,10,8,8,H-20))
    mount=mount.cut(block(30,-12.1,17,44,4.2,5))
    mount=mount.cut(block(30,-12.1,H-22,44,4.2,5))
    for x in [26,78]:
        for z in [15,H-15]:
            mount=mount.cut(cq.Solid.makeCylinder(1.7,12.2,cq.Vector(x,-12.1,z),cq.Vector(0,1,0)))
    add("B06_belt_mount_standoff",mount,(0.25,0.31,0.37),"DESIGN_FIT_SAMPLE",True,(0,-30,0),"背板/垫高实体相接；实际织带、抗拉和跌落未验证")
    # 已知平面与未知立体分色；黄色不表示实物器件外观。
    pcb=block(px,py,d["pcb_bottom"],100,79,a["carrier_pcb_thickness"])
    for x,y in holes:
        pcb=pcb.cut(cylinder_z(x,y,d["pcb_bottom"]-0.1,1.35,a["carrier_pcb_thickness"]+0.2))
    add("E01_C1201_PCB_ASSUMED_thickness",pcb,(0.10,0.48,0.37),"KNOWN_XY_AND_HOLES_ASSUMED_Z",False,(0,0,18),"原厂六孔已映射；实际厚度/底部元件/紧固与工具仍未验证")
    add("U01_NX_cooler_fan_complete_top_envelope",block(px,py,d["pcb_top"],100,79,d["top_stack"]),(1.0,0.73,0.12),"ASSUMPTION_UNKNOWN",False,(0,0,35),"包括NX/连接座/散热/风扇的合并最高包络；不可另加一次风扇高")
    add("U02_bottom_SSD_wireless_envelope",block(px+10,py+28.5,d["pcb_bottom"]-a["bottom_components_from_pcb_bottom_including_ssd"],80,22,a["bottom_components_from_pcb_bottom_including_ssd"]),(1.0,0.73,0.12),"ASSUMPTION_UNKNOWN",False,(0,0,12),"2280代表包络；实发SSD长度及接口位置未定")
    packx=tx+2.2;packy=tray_y+5;packz=tz+1.6
    add("U03_BATTERY_CANDIDATE_NOT_SELECTED",block(packx,packy,packz,*d["pack_xyz"]),(1.0,0.73,0.12),"ASSUMPTION_UNKNOWN",False,(90,0,14),"候选VB155 3581B的73×107×71包络；非已选购，插头与固定另计")
    add("U04_power_protection_reserved",block(d["b0"]+5,12,packz+d["pack_xyz"][2]+2,*a["power_protection_envelope_xyz"]),(1.0,0.73,0.12),"ASSUMPTION_UNKNOWN",False,(0,0,20),"电源保护/开关/保险/BMS输出对接仍未定型")
    add("U06_battery_disconnect_and_strain_relief",block(d["b0"]+18,D-31,tray_top+2,20,18,12),(1.0,0.73,0.12),"ASSUMPTION_UNKNOWN",False,(90,0,28),"电池断开/线夹占位；开盖断电拔连接器后抽盒，禁止带线强拉")
    # 可拆底托与六根细柱使用已核原厂孔位；右侧6mm孔距不使用大圆柱。
    carrier_tray=block(px,py,floor,100,79,1.2)
    for x,y in holes:
        carrier_tray=carrier_tray.fuse(cylinder_z(x,y,floor,2.4,d["pcb_bottom"]-floor))
        carrier_tray=carrier_tray.cut(cylinder_z(x,y,floor-0.1,1.35,d["pcb_bottom"]-floor+0.2))
    add("B07_C1201_hole_mapped_cradle",carrier_tray,(0.38,0.51,0.59),"DESIGN_FIT_SAMPLE",True,(0,0,12),"六柱外径4.8mm/孔2.7mm，最近孔距6mm，柱间1.2mm；承托接触几何成立，实物元件/螺钉/材料待核")
    d.update(pcb_origin=[px,py,d["pcb_bottom"]],battery_origin=[packx,packy,packz],
             drawer_origin=[tx,tray_y,tz],drawer_size=[tw,tray_length,tray_top-tz],
             drawer_side_clearance=0.8,drawer_upper_opening_clearance=0.8,
             PCB_fixture_gap=0,carrier_cradle_floor_clearance_to_SSD=0.8,
             carrier_support_post_diameter=4.8,nearest_post_pitch=6.0,
             external_cable_working_space_mm=a["service_front_free_working_space"],
             carrier_mounting_passed=False,battery_retention_passed=False,
             thermal_passed=False,production_release=False)
    boxes=[bbox(p["shape"]) for p in parts]
    overall_min=[min(b["min"][i] for b in boxes) for i in range(3)]
    overall_max=[max(b["max"][i] for b in boxes) for i in range(3)]
    d["assembled_max_envelope_xyz"]=[overall_max[i]-overall_min[i] for i in range(3)]
    d["frame_outer_xyz"]=d["assembled_max_envelope_xyz"]
    return d,parts


def main():
    d,parts=build()
    out=ROOT/"exports";out.mkdir(exist_ok=True)
    assembly=cq.Assembly(name="compute_box_LAYOUT_FIT_SAMPLE")
    shell=cq.Assembly(name="case_parts_FIT_SAMPLE")
    records=[]
    for p in parts:
        name,shape=p["name"],p["shape"]
        cq.exporters.export(shape,str(out/(name+".step")))
        cq.exporters.export(shape,str(out/(name+".stl")),tolerance=0.12,angularTolerance=0.15)
        assembly.add(shape,name=name,color=cq.Color(*p["color"]))
        if p["status"]=="DESIGN_FIT_SAMPLE":
            shell.add(shape,name=name,color=cq.Color(*p["color"]))
        record={k:v for k,v in p.items() if k!="shape"}
        record.update(bbox_mm=bbox(shape),volume_mm3=shape.Volume(),valid=shape.isValid(),
                      solid_count=len(shape.Solids()))
        records.append(record)
        print("EXPORTED",name,flush=True)
    assembly.save(str(out/"compute_box_assembly_LAYOUT.step"))
    shell.save(str(out/"case_parts_FIT_SAMPLE.step"))
    (ROOT/"derived_layout.json").write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"parts_manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    scenarios=[]
    for top in P["sweeps"]["top_stack_heights"]:
        q=derive(P,height=top)
        scenarios.append(dict(variable="top_stack",input_mm=top,outer_xyz_mm=[q[k] for k in ["W","D","H"]],battery_Wh=None))
    for pack in P["sweeps"]["battery_scenarios_xyz"]:
        q=derive(P,battery=pack)
        scenarios.append(dict(variable="battery_volume",input_xyz_mm=pack,input_cm3=pack[0]*pack[1]*pack[2]/1000,
                              outer_xyz_mm=[q[k] for k in ["W","D","H"]],battery_Wh=None,
                              note="包络依赖计算；更大电池需按新尺寸重建抽盒/锁条，不能沿用本基准STL"))
    energy=P["energy_scenarios"]
    denominator=energy["conversion_efficiency"]*energy["usable_fraction"]*energy["retained_fraction_factor"]
    (ROOT/"sensitivity_energy.json").write_text(json.dumps(dict(
        geometry_scenarios=scenarios,energy_scenarios=[dict(whole_system_W=w,hours=2,
        required_nameplate_Wh=round(w*2/denominator,2)) for w in energy["whole_system_average_W"]],
        capacity_of_placeholder_battery_Wh=None,whole_system_mass_g=None),ensure_ascii=False,indent=2),encoding="utf-8")
    print("BODY_MM",d["W"],d["D"],d["H"],flush=True)


if __name__=="__main__":
    main()
