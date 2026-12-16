"""根据已实际查看的6张冻结原帧手工录入polygon；不读模型，不授予人工批准。"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/campus_annotation_batch2_v1"


def norm(points):
    # 构图采用540×960预览边界坐标，转成既有0..1000规范化约定。
    return [[round(x / 540 * 1000, 4), round(y / 960 * 1000, 4)] for x, y in points]


def region(key, cls, points, note="", reason=None):
    value = {"id": key, "class_id": cls, "shape_type": "polygon", "points": norm(points),
             "note": note, "review_status": "pending"}
    if reason:
        value["ignore_reason"] = reason
    return value


def strip(key, a, b, width, note="可见杆件外轮廓近似；孔洞保留下层"):
    a, b = np.array(a, float), np.array(b, float)
    direction = b - a
    offset = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction) * width / 2
    points = np.array([a + offset, b + offset, b - offset, a - offset])
    points[:, 0] = np.clip(points[:, 0], 0, 540)
    points[:, 1] = np.clip(points[:, 1], 0, 960)
    return region(key, 5, points.tolist(), note)


def risk(key, kind, points, ids, classes=(5,), note="", probes=()):
    return {"id": key, "risk_type": kind, "shape_type": "polygon", "points": norm(points),
            "region_ids": ids, "expected_class_ids": list(classes), "width_probes": [norm(p) for p in probes],
            "note": note, "review_status": "pending", "metric_status": "not_scored_requires_human_review_and_prediction",
            "height_or_distance_validated": False}


def box(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def base():
    return [region("untraced_default", 255, box(0, 0, 540, 960),
                   "未被后续可见表面覆盖的像素保持排除；不把所有未勾画都称作不可见", "untraced_not_assigned")]


def c05():
    r = base()
    r += [region("floor", 0, [(0, 668), (185, 352), (236, 255), (274, 255), (281, 274), (319, 306),
                                  (335, 339), (381, 396), (540, 601), (540, 960), (0, 960)], "砖缝/阴影仍属可见地面，不赋边缘4"),
          region("ceiling", 5, [(116, 0), (377, 0), (280, 204), (249, 204), (225, 171), (199, 145)]),
          region("right_wall", 5, [(280, 204), (379, 0), (540, 0), (540, 601), (334, 339), (319, 305), (280, 261)]),
          region("near_left_column", 5, [(0, 0), (9, 0), (26, 329), (27, 453), (43, 585), (0, 668)]),
          region("middle_column", 5, [(188, 97), (200, 116), (201, 340), (186, 340)]),
          region("window_untraced", 255, [(425, 72), (506, 0), (485, 354), (411, 316)],
                 "格栅/窗内混合区未逐根精修，不能整体填实体", "fine_window_grid_untraced"),
          region("far_corridor_unresolved", 255, box(242, 203, 279, 257), "远处细节不补画", "distant_small_detail_unresolved"),
          region("rail_base", 5, [(28, 497), (183, 336), (187, 343), (45, 568), (0, 674), (0, 659)])]
    for k, (a, b, width) in enumerate([((20,304),(184,255),4),((24,341),(183,267),5),((26,371),(183,285),3),
        ((28,409),(184,301),3),((30,449),(184,317),3),((34,486),(183,333),3),
        ((53,327),(58,479),5),((96,309),(100,435),5),((131,287),(134,393),4),((159,269),(162,361),4),((179,261),(182,343),4)]):
        r.append(strip(f"rail_{k+1}", a, b, width))
    chair = [region("chair_back",5,[(381,396),(458,396),(465,399),(470,447),(466,456),(456,458),(382,457),(376,452),(379,403)]),
             region("chair_seat",5,[(381,477),(435,476),(461,480),(472,488),(473,501),(466,509),(451,515),(402,515),(378,507),(371,499),(372,488)]),
             strip("chair_left_front_leg",(366,505),(364,599),4), strip("chair_right_front_leg",(474,505),(472,604),4),
             strip("chair_left_rear_leg",(362,449),(361,554),3),strip("chair_right_rear_leg",(478,450),(477,553),3),
             region("chair_left_arm",5,[(359,439),(367,439),(369,444),(366,449),(356,448),(356,444)]),
             region("chair_right_arm",5,[(479,443),(487,443),(490,446),(488,450),(477,449)]),
             strip("chair_left_arm_support",(365,449),(366,483),3),strip("chair_right_arm_support",(478,450),(478,485),3)]
    r += chair
    q = [risk("chair_front", "static_entity", box(349,389,496,614), [p["id"] for p in chair], note="只按可见部件；背与座之间、腿间地面不填实体"),
         risk("chair_thin_legs", "thin_support", box(350,512,488,614),[p["id"] for p in chair if "leg" in p["id"]], probes=[[(362,578),(366,578)]]),
         risk("visible_ground_under_chair", "visible_ground", box(388,532,450,582),["floor"], (0,),"仅语义地面，不推断可通过宽度"),
         risk("near_railing", "railing", box(25,300,144,492),[f"rail_{i}" for i in range(1,12)], probes=[[(94,377),(100,377)]])]
    return r, q, ["椅背/座面、四条可见腿和扶手边缘是否贴合？", "椅下空区及栏杆孔洞是否保持地面/原背景，未被实体包围框填满？"]


def c06():
    r = base()
    r += [region("floor",0,[(0,790),(108,604),(174,491),(223,462),(259,402),(280,398),(311,428),(345,472),(401,534),(540,658),(540,960),(0,960)],"砖缝不赋4；保留椅腿间可见地面"),
          region("ceiling",5,[(48,0),(462,0),(312,316),(281,338),(262,332),(228,291),(190,219)]),
          region("right_wall",5,[(310,316),(463,0),(540,0),(540,658),(347,474),(312,430),(281,398),(285,340)]),
          region("column",5,[(222,232),(236,250),(237,470),(224,475)]),
          region("window_untraced",255,[(478,191),(540,153),(540,492),(474,454)],"未逐根描窗格及玻璃", "fine_window_grid_untraced"),
          region("far_unresolved",255,box(266,337,300,400),"远端细小物未可靠描绘", "distant_small_detail_unresolved"),
          region("rail_base",5,[(0,766),(220,468),(220,480),(0,789)])]
    for k,(a,b,width) in enumerate([((0,446),(218,385),4),((0,503),(217,400),5),((0,556),(218,421),3),((0,608),(218,438),3),
        ((0,660),(217,453),3),((0,714),(218,468),3),((48,489),(53,687),5),((101,459),(106,621),5),
        ((147,432),(151,561),4),((183,409),(185,517),4),((207,395),(209,486),3)]):
        r.append(strip(f"rail_{k+1}",a,b,width))
    chair = [region("chair_back",5,[(76,570),(83,566),(92,568),(111,592),(126,615),(149,637),(139,653),(124,652),(108,638),(89,609),(75,584)]),
        region("chair_lower_back",5,[(104,638),(121,651),(117,677),(107,686),(98,680),(94,669)]),
        region("chair_seat",5,[(124,657),(154,652),(203,653),(224,660),(232,672),(233,687),(227,698),(211,705),(126,715),(112,708),(104,696),(105,680)]),
        region("chair_high_arm",5,[(156,601),(195,599),(197,603),(161,608)]),
        strip("chair_arm_support",(156,607),(151,645),4),
        region("chair_low_arm",5,[(128,644),(190,644),(193,649),(188,652),(128,652)]),
        strip("chair_left_front_leg",(119,709),(72,835),6), strip("chair_right_front_leg",(179,707),(234,823),7),
        strip("chair_left_rear_leg",(116,711),(94,765),5),strip("chair_right_rear_leg",(199,706),(231,759),5)]
    r += chair
    q = [risk("chair_side", "static_entity",box(65,561,244,845),[p["id"] for p in chair],note="后写同类部件仍按最终owner计；不填腿间孔洞"),
         risk("chair_legs", "thin_support",box(65,711,242,845),[p["id"] for p in chair if "leg" in p["id"]],probes=[[(83,797),(90,800)]]),
         risk("ground_between_legs","visible_ground",[(136,747),(164,747),(181,786),(118,786)],["floor"],(0,),"不构成人体通过判断"),
         risk("near_railing","railing",box(0,447,142,557),[f"rail_{i}" for i in range(1,12)])]
    return r,q,["侧向椅背、座面和扶手是否越过真实轮廓？", "前后腿交叠及椅下可见地面是否正确，阴影是否被误标实体？"]


def c07():
    r = base()
    r += [region("floor",0,[(0,598),(62,513),(126,400),(179,319),(219,252),(249,226),(296,226),(315,258),
        (339,295),(366,340),(397,394),(437,451),(479,499),(540,540),(540,960),(0,960)],"本帧真实运动模糊；仅可确认的大面地面，砖缝/亮斑不赋4"),
        region("left_wall",5,[(0,0),(171,0),(253,140),(250,221),(218,252),(178,317),(126,399),(62,513),(0,598)]),
        region("ceiling",5,[(172,0),(391,0),(299,139),(252,141)]),
        region("near_column",5,[(415,0),(480,0),(456,393),(411,391)]),
        region("middle_column",5,[(322,107),(338,98),(333,270),(319,266)]),
        region("near_window_untraced",255,[(0,122),(21,135),(27,309),(0,332)],"模糊玻璃/格栅边界未逐根确认", "motion_blurred_window_detail"),
        region("middle_window_untraced",255,[(147,63),(174,86),(180,232),(154,251)],"窗格细边模糊不补线", "motion_blurred_window_detail"),
        region("far_chairs_unresolved",255,box(247,149,309,227),"远处多实体轮廓模糊，不以包围框填椅子/腿/人", "motion_blurred_distant_objects")]
    for k,(a,b,width) in enumerate([((457,282),(540,307),6),((455,327),(540,369),4),((454,369),(540,420),4),
        ((496,294),(496,455),5),((527,304),(527,480),5)]):
        r.append(strip(f"blur_visible_rail_{k+1}",a,b,width,"仅本帧仍可辨认的粗杆段；模糊小杆未补画"))
    q=[risk("motion_floor","motion_challenge",box(168,450,405,760),["floor"],(0,),"真实转头模糊，不是人工模糊；砖缝不得自动标4"),
       risk("visible_rail_under_motion","motion_challenge",box(455,278,540,484),[f"blur_visible_rail_{i}" for i in range(1,6)],note="细节已不足时本图仍允许ignore，不推模型准确性")]
    return r,q,["可确认地面边界是否保守？", "远处多椅/细腿已ignore，是否应继续缩小模糊杆件的有效标注？砖缝不是路沿。"]


def c08():
    r=base()
    r += [region("visible_floor",0,[(233,426),(340,426),(346,501),(359,580),(379,659),(399,751),(415,870),(130,870),(160,727),(197,606),(222,520)],"仅本暗帧可辨认的中央地面；黑边不外推"),
          region("left_visible_wall",5,[(0,153),(14,210),(20,399),(54,539),(0,582)]),
          region("right_visible_wall",5,[(521,201),(540,173),(540,573),(509,556)]),
          region("window_dark_details",255,box(224,252,347,408),"窗内暗植被/孔洞未逐像素描绘，亮叶由后写局部覆盖", "low_light_fine_foliage_untraced"),
          region("near_black_right",255,[(360,200),(507,211),(508,556),(480,667),(392,611),(356,502)],"黑暗区域边界和物体不确认", "low_light_unresolved_structure"),
          region("black_foreground",255,box(0,907,540,960),"前景接近全黑，不能由地砖走向补画", "low_light_unresolved_floor_boundary"),
          region("green_glow_unresolved",255,box(424,154,465,194),"发光/反射可见，载体轮廓和语义范围不能可靠描绘", "emitter_or_reflection_without_visible_carrier")]
    for key,a,b,w in [("window_left",(223,256),(224,411),3),("window_right",(347,257),(348,410),3),
                      ("window_bottom",(223,411),(350,411),4),("window_top",(225,253),(345,254),3)]:
        r.append(strip(key,a,b,w,"本帧可见的亮框，不补黑暗内部结构"))
    r += [region("bright_leaf_left",8,[(278,370),(285,371),(290,379),(288,386),(280,384),(276,378)],"只选可辨认亮叶，周围暗孔洞仍ignore"),
          region("bright_leaf_right",8,[(299,364),(306,365),(307,373),(315,376),(313,381),(308,380),(308,391),(301,391),(299,383),(294,379)],"叶形为助手近似，待用户确认")]
    q=[risk("low_light_floor","low_light",box(222,450,340,704),["visible_floor"],(0,),"有效范围可进一步缩小，不能按亮图补画"),
       risk("visible_window_frame","low_light",box(216,247,354,417),["window_left","window_right","window_bottom","window_top"])]
    return r,q,["暗处中央地面目前仅选部分，哪些边界仍应收回ignore？", "亮窗框及少量亮叶是否可确认？不借V010亮图迁移像素。"]


def c09():
    r=base()
    r += [region("visible_floor",0,[(234,442),(305,442),(327,508),(338,565),(320,654),(266,728),(177,741),(171,672),(198,563),(226,475)],"绿色/暖色反光仍按可见地面；边界无法确认处保持ignore"),
          region("visible_left_wall",5,[(0,56),(24,88),(76,192),(143,218),(235,270),(234,447),(0,737)],"墙上反射不另造物体；黑暗边界只按本帧"),
          region("near_window_untraced",255,[(0,98),(35,171),(35,495),(0,535)],"黑色窗格/内部无法可靠逐根描绘", "low_light_window_unresolved"),
          region("middle_dark_window",255,[(150,231),(187,255),(194,419),(151,450)],"窗内/门洞暗区未确认", "low_light_opening_unresolved"),
          region("visible_right_column",5,[(366,200),(399,189),(402,447),(368,438)],"仅可见结构面"),
          region("far_dark_silhouette",255,[(285,275),(362,275),(360,440),(296,440),(287,386)],"暗轮廓不猜成人或具体物体", "low_light_silhouette_identity_unresolved"),
          region("green_emitter_unknown",255,box(249,255,276,278),"绿色发光载体轮廓不明确，不能按光斑填实体", "emitter_without_confirmed_outline"),
          region("foreground_black",255,box(0,798,540,960),"近处暗地面边界/材质无法确认，不外推", "low_light_foreground_unresolved")]
    r.append(strip("visible_rail_segment",(465,418),(465,526),4,"只选本帧可见亮杆段，不补黑色栏杆"))
    q=[risk("reflected_floor","low_light_reflection",box(231,470,309,630),["visible_floor"],(0,),"有反射不推摩擦/高差"),
       risk("limited_visible_rail","low_light",box(459,414,471,533),["visible_rail_segment"])]
    return r,q,["末端暗轮廓已ignore，不能判人为真值；可见地面范围是否还需缩小？", "绿色反光没有新增物体；亮暗两帧未证明同机位/方向或对齐。"]


def c10():
    r=base()
    r += [region("floor",0,[(15,581),(122,494),(189,426),(234,404),(322,403),(339,430),(389,437),(401,505),(509,585),(531,661),(531,800),(14,800)],"地砖缝和高光不自动标3/4；暗前景仍ignore"),
          region("left_wall",5,[(0,0),(142,0),(260,271),(252,399),(128,473),(0,570)]),
          region("ceiling",5,[(143,0),(540,0),(393,231),(350,267),(260,271)]),
          region("right_column",5,[(353,264),(393,232),(394,434),(352,434)]),
          region("visible_stair_side",5,[(408,286),(492,109),(515,102),(435,302),(407,327)],"仅可见侧/底结构面，不表示可见踏面或台阶类别"),
          region("far_dark_corridor",255,box(258,299,337,400),"照明图远端仍暗，不从前景推结构", "low_light_distant_corridor"),
          region("near_black_bottom",255,box(0,850,540,960),"开灯图前景仍黑暗，不能因照明状态补地面", "low_light_foreground_unresolved")]
    for k,(a,b,w) in enumerate([((412,380),(540,403),5),((411,401),(540,439),4),((411,429),(540,475),4),
                              ((412,459),(540,511),4),((424,382),(424,489),4),((477,394),(477,559),6),((519,404),(519,588),6),
                              ((381,385),(397,391),3),((381,386),(381,458),3),((396,392),(397,470),3)]):
        r.append(strip(f"railing_{k+1}",a,b,w))
    q=[risk("right_railing","railing",box(407,375,540,598),[f"railing_{i}" for i in range(1,11)],probes=[[(473,520),(480,520)]]),
       risk("floor_highlight","surface_reflection",box(251,565,307,646),["floor"],(0,),"白高光不作台阶/路沿；无法确认表面时允许收回ignore"),
       risk("tile_seams","ground_texture",box(160,699,351,785),["floor"],(0,),"砖缝不自动成为地面突变边缘4")]
    return r,q,["右侧细杆和空隙是否贴合，是否把楼梯下暗背景误填实体？", "高光/砖缝仍为地面候选，暗前景是否应继续ignore？"]


def main():
    factories = {"C05": c05, "C06": c06, "C07": c07, "C08": c08, "C09": c09, "C10": c10}
    for sid, factory in factories.items():
        path = DATA / "annotations" / (sid + ".json")
        if path.exists():
            raise FileExistsError("已有canonical草稿，不直接覆盖：" + sid)
        regions, risks, questions = factory()
        value = {"sample_id": sid, "schema_version": "pilot-v0.2", "status": "assistant_draft",
            "annotation_origin": "助手实际查看本帧未增强原PNG及540x960坐标网格后手工勾画；未读模型预测，未从其他帧迁移标签",
            "coordinate_system": "normalized_xy_0_1000_on_oriented_working_image", "drafting_preview_wh": [540,960],
            "human_review": {"status": "pending", "reviewer": None, "reviewed_at": None}, "is_human_ground_truth": False,
            "training_allowed": False, "region_order": "later visible foreground overrides earlier regions; holes preserve lower layer",
            "regions": regions, "risk_regions": risks, "review_questions": questions,
            "known_limits": ["助手多边形近似，待人工复核；255不是真值类别或模型未知输出", "仅语义像素，不推距离、净宽、摩擦或可通过结论",
                "未勾画与不可辨认分别记录；不因凑覆盖率填黑暗/模糊细节", "V007/V008和V010未证同机位/方向/逐像素对齐，不作对齐亮暗对"]}
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    print("6份手工助手草稿已保存；人审0/6，不训练")


if __name__ == "__main__":
    main()
