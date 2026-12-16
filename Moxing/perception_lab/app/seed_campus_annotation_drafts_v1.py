"""校园首四张助手草稿，坐标来自实际原片审阅；不读模型预测。"""

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/campus_annotation_pilot_v1/annotations"
CANVAS = (540, 960)


def poly(ident, cls, points, note="", **attributes):
    return {"id":ident,"class_id":cls,"shape_type":"polygon","points":points,
            "note":note,"review_status":"pending_human",**attributes}


def rod(ident, start, end, width, cls=5):
    dx,dy=end[0]-start[0],end[1]-start[1]
    length=math.hypot(dx,dy)
    ox,oy=-dy*width/(2*length),dx*width/(2*length)
    return poly(ident,cls,[(start[0]+ox,start[1]+oy),(end[0]+ox,end[1]+oy),
                           (end[0]-ox,end[1]-oy),(start[0]-ox,start[1]-oy)],
                "可见杆件轮廓估计；不为网络输入额外加粗")


def risk(ident,kind,points,classes,regions,probes=None,note="",**attributes):
    return {"id":ident,"risk_type":kind,"shape_type":"polygon","points":points,
            "expected_class_ids":classes,"region_ids":regions,"width_probes":probes or [],
            "note":note,"review_status":"pending_human","metric_status":"not_scored_pending_human",
            "height_or_distance_validated":False,**attributes}


def draft(ident,regions,risks,questions,limits):
    def normalized(points):
        return [[round(min(1000,max(0,x/CANVAS[0]*1000)),4),
                 round(min(1000,max(0,y/CANVAS[1]*1000)),4)] for x,y in points]
    for item in regions+risks:
        item["points"]=normalized(item["points"])
        for field in ("holes","width_probes","edge_lines"):
            if field in item:item[field]=[normalized(part) for part in item[field]]
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/f"{ident}.json"
    if path.exists():
        previous=path.read_bytes();old=json.loads(previous)
        if "--refresh-assistant-drafts" not in sys.argv or old["human_review"]["status"]!="pending":
            raise FileExistsError("不覆盖已有或已人工复核标注")
        revision=DEST/"revisions"/f"{ident}_{hashlib.sha256(previous).hexdigest()[:12]}.json"
        revision.parent.mkdir(parents=True,exist_ok=True)
        if not revision.exists():revision.write_bytes(previous)
    value={"sample_id":ident,"schema_version":"pilot-v0.2","status":"assistant_draft",
           "annotation_origin":"Codex inspected full original frame and 540x960 drafting preview, including coordinate-grid references; no model prediction labels used",
           "coordinate_system":"normalized_xy_0_1000_on_oriented_working_image","drafting_preview_wh":list(CANVAS),
           "human_review":{"status":"pending","reviewer":None,"reviewed_at":None},"is_human_ground_truth":False,
           "region_order":"later visible foreground overrides earlier regions; holes preserve lower layer",
           "regions":regions,"risk_regions":risks,"review_questions":questions,"known_limits":limits,
           "scope":"像素语义草稿，不含真实距离、净宽、通行或行走指令；255为标签忽略，不是模型未知输出类"}
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def c01():
    p=poly
    regions=[
        p("building_ceiling_walls",5,[(0,0),(540,0),(540,960),(0,960)],"可见建筑与廊顶底层，前景和地面随后覆盖"),
        p("outdoor_untraced",255,[(0,0),(42,0),(214,255),(216,477),(0,778)],"室外叶间孔洞和远景混合，未逐像素精修；不能全填作植被",ignore_reason="outdoor_background_fine_boundaries_untraced"),
        p("walk_surface",0,[(0,794),(87,666),(158,567),(212,486),(236,446),(257,414),(274,389),(279,379),(307,382),(333,419),(360,459),(397,510),(438,571),(478,626),(516,677),(540,713),(540,960),(0,960)],"地砖缝、反光与阴影不改类别；这是表面候选，不是通行证明"),
        p("rail_base",5,[(0,749),(207,479),(215,468),(219,474),(211,492),(0,796)],"护栏底座实体；不推断实际高度或落差"),
        p("far_rail_mix",255,[(231,377),(260,366),(262,399),(233,434)],"远处杆件与背景未精分，保留待复核",ignore_reason="distant_railing_background_mix"),
        p("roof_outside",5,[(0,100),(105,101),(129,141),(129,154),(0,153)]),
        p("sky_triangle",9,[(46,46),(102,99),(47,99)],"只标明确天空，叶间未精修区域仍忽略"),
        p("sky_left_patch",9,[(0,154),(30,152),(32,180),(0,183)]),
        p("red_wall_outside",5,[(0,250),(99,251),(99,263),(0,263)]),
        p("red_pier_outside",5,[(101,251),(138,250),(143,429),(105,437)]),
        p("outside_facade",5,[(0,264),(99,264),(100,320),(0,321)],"远处建筑及窗格合并实体，不输出门窗状态"),
        p("shrubs_left",8,[(0,325),(28,326),(56,322),(92,325),(102,344),(98,375),(103,399),(92,423),(72,437),(53,447),(33,463),(18,483),(0,492)],"可见较密灌木外缘，细叶仍粗略"),
        p("banana_plants",8,[(124,275),(145,256),(158,267),(163,289),(182,293),(186,322),(179,346),(168,374),(153,370),(143,336),(124,327),(113,306)]),
        p("garden_grass",2,[(0,574),(44,542),(74,517),(108,495),(143,477),(175,466),(185,484),(145,506),(96,543),(43,598),(0,623)],"栏杆后可见低草地，非当前通道地面，不构成可走区域"),
        p("garden_ground",2,[(0,522),(49,496),(79,484),(106,476),(103,491),(55,539),(0,587)],"可见土面/低草地草稿，与灌木边界需复核"),
        p("palm_trunk",8,[(24,0),(42,0),(42,172),(49,292),(54,431),(44,437),(36,277)],"树干归植被物体"),
        p("palm_crown_mix",255,[(75,157),(113,143),(147,166),(174,201),(185,230),(177,260),(112,247),(74,217)],"叶片和天空孔洞未精修，不用整团植被吞掉天空",ignore_reason="fine_palm_sky_mix_untraced"),
    ]
    rail_ids=[]
    # 近处杆件为条带；孔洞保留室外地面、实体、植被或有原因的忽略背景。
    bands=[("top_rail",[(0,462),(211,385),(214,388),(0,466)]),
           ("handrail",[(0,490),(211,399),(214,402),(0,500)]),
           ("cross_1",[(0,536),(212,414),(214,417),(0,542)]),
           ("cross_2",[(0,582),(212,430),(214,433),(0,588)]),
           ("cross_3",[(0,636),(212,447),(214,450),(0,643)]),
           ("cross_4",[(0,695),(212,464),(214,467),(0,703)]),
           ("post_near",[(39,454),(47,451),(54,660),(46,669)]),
           ("post_2",[(88,438),(95,435),(101,596),(93,607)]),
           ("post_3",[(128,422),(134,420),(139,544),(133,553)]),
           ("post_4",[(162,409),(168,406),(171,503),(165,513)]),
           ("post_5",[(189,398),(194,395),(198,474),(192,481)]),
           ("post_6",[(208,390),(212,387),(215,454),(211,462)])]
    for ident,points in bands:
        regions.append(p(ident,5,points,"护栏可见杆件，待人工确认宽度与位置"));rail_ids.append(ident)
    risks=[risk("near_railing","railing",[(0,380),(220,380),(220,801),(0,801)],[5],rail_ids,
                [[(164,461),(169,461)]],"ROI内只统计关联杆件，孔洞后景不算栏杆目标"),
           risk("walkway_surface","ground_candidate",[(220,475),(368,480),(536,730),(536,955),(5,955)],[0],["walk_surface"],note="表面覆盖，不输出净宽或可通行结论")]
    draft("C01",regions,risks,["护栏横杆和立杆是否逐根对应？底座与步行面的分界是否贴合？", "栏杆孔洞后方可见背景与远景ignore范围是否需要修订？"],
          ["室外细碎植被和远景非重点区域未精修，显式保留ignore", "杆件宽度是助手估计，待用户复核；像素保留不等于模型能检出"])


def c02():
    p=poly
    regions=[
        p("walk_surface",0,[(0,0),(540,0),(540,960),(0,960)],"只保留可见铺装，所有前景实体随后覆盖；阴影与砖缝不改类"),
        p("right_wall",5,[(420,0),(540,0),(540,223),(507,164),(465,84)],"可见墙面及踢脚线实体"),
        p("outside_untraced",255,[(0,0),(194,0),(0,287)],"栏杆后部分背景未精分，不能把整个三角区当通道地面",ignore_reason="outside_background_untraced"),
        p("outside_grass",2,[(0,63),(67,0),(96,0),(0,145)],"仅栏杆后可见低草地，不用于通行结论"),
        p("rail_base",5,[(0,327),(0,286),(194,0),(216,0),(62,261),(50,297)],"护栏基础实体，和通道地面分开"),
    ]
    for ident,a,b,width in [("rail_top",(0,62),(63,0),5),("rail_mid_1",(0,105),(116,0),5),
                            ("rail_mid_2",(0,148),(155,0),5),("rail_low",(0,193),(192,0),4),
                            ("rail_post_near",(0,108),(14,245),7),("rail_post_2",(53,0),(72,172),6),
                            ("rail_post_3",(98,0),(117,115),5),("rail_post_4",(138,0),(155,65),4),
                            ("rail_post_far",(175,0),(185,23),3)]:
        regions.append(rod(ident,a,b,width))
    # 支撑管先画，座面/靠背/扶手随后按可见遮挡覆盖；绝不填满椅子之间的孔洞。
    regions += [
        p("central_left_rear_support",5,[(190,345),(198,344),(194,426),(179,573),(173,578),(168,574),(173,526),(181,437),(184,366)]),
        p("central_left_front_leg",5,[(218,486),(228,484),(239,545),(254,626),(274,716),(272,724),(265,727),(259,721),(245,653),(230,581)],"细长前腿沿真实可见轮廓，不向阴影扩张"),
        p("central_right_front_leg",5,[(432,507),(441,505),(454,583),(464,650),(461,656),(454,658),(448,651),(442,607)]),
        p("central_right_rear_curve",5,[(375,313),(387,320),(397,336),(405,361),(431,447),(425,452),(397,376),(390,352),(382,340),(376,337)]),
        p("central_right_arm_support",5,[(430,353),(437,356),(418,407),(409,421),(404,416)]),
        rod("central_left_brace",(185,472),(225,459),5),
        rod("central_lower_brace",(232,533),(256,522),6),
        p("central_backrest",5,[(183,257),(189,251),(322,232),(341,232),(349,237),(356,257),(378,325),(378,342),(373,350),(361,354),(207,391),(196,392),(193,381)],"网布靠背作为可确认表面；纹理中的微小透光不当成可穿孔洞"),
        p("central_seat",5,[(214,438),(237,431),(283,418),(323,407),(337,403),(353,407),(380,421),(414,443),(443,463),(458,478),(460,488),(453,502),(441,509),(405,524),(364,538),(334,546),(303,551),(278,554),(258,554),(245,548),(236,533),(225,504)]),
        p("central_left_arm_pad",5,[(169,391),(177,385),(188,386),(227,410),(236,418),(239,426),(228,435),(218,436),(202,425),(185,410),(173,401)]),
        p("central_right_arm_pad",5,[(412,339),(418,334),(427,333),(436,337),(474,359),(477,366),(470,372),(462,373),(441,363)]),
        p("left_chair_frame",5,[(51,280),(62,286),(73,300),(86,327),(104,366),(99,371),(90,357),(73,322),(61,301),(54,299)]),
        rod("left_chair_arm_post",(105,307),(105,344),6),
        p("left_chair_front_leg",5,[(130,447),(137,445),(158,503),(176,557),(173,566),(168,567),(165,561)]),
        p("left_chair_edge_leg",5,[(0,611),(8,646),(7,652),(0,654)],"画幅边缘只保留可见部分"),
        rod("left_chair_short_leg",(96,459),(94,475),5),
        p("left_chair_backrest",5,[(0,210),(7,207),(16,214),(28,240),(44,283),(61,312),(59,324),(50,330),(0,342)]),
        p("left_chair_seat",5,[(0,360),(29,354),(62,360),(94,375),(120,393),(139,414),(145,431),(142,445),(131,454),(108,467),(72,479),(27,490),(0,489)]),
        p("left_chair_arm_pad",5,[(89,294),(94,288),(100,287),(117,295),(139,308),(137,314),(125,318),(97,305)]),
        p("right_chair_backrest",5,[(536,239),(540,223),(540,341),(532,339),(523,331),(522,316)]),
        p("right_chair_front_leg",5,[(490,464),(498,464),(487,553),(480,648),(476,654),(470,653),(471,643)]),
        p("right_chair_rear_leg",5,[(482,336),(488,337),(476,422),(471,501),(468,508),(464,509),(465,494)]),
        rod("right_chair_brace",(502,353),(495,408),5),
        p("right_chair_seat",5,[(540,389),(540,505),(521,498),(509,490),(504,480),(504,454),(509,421),(515,406)]),
        p("right_chair_arm_pad",5,[(481,325),(497,326),(510,330),(514,336),(514,346),(506,348),(482,343),(476,339)]),
    ]
    central=[r["id"] for r in regions if r["id"].startswith("central_")]
    risks=[
        risk("front_left_leg","thin_pole",[(212,474),(245,474),(282,735),(253,735)],[5],["central_left_front_leg"],
             [[(256,680),(268,680)]],"评测属性thin_pole在此表示细腿；模型输出仍是静态实体5，不新增椅子类"),
        risk("front_right_leg","thin_pole",[(425,492),(449,492),(471,668),(444,668)],[5],["central_right_front_leg"],
             [[(449,611),(459,611)]],"腿部和阴影分开；不能用整个ROI作实体分母"),
        risk("central_entity_union","static_obstacle",[(165,225),(482,225),(482,735),(165,735)],[5],central,
             note="单个可见实体部件并集覆盖，不据静态实体类别输出椅子名称或人体通过宽度"),
        risk("visible_ground_in_openings","ground_candidate",[(198,366),(409,366),(434,462),(207,462)],[0],["walk_surface"],
             note="靠背、座面与支撑之间真实可见的地面应保留，看到地面不等于能穿过实体")]
    draft("C02",regions,risks,["中央细腿和阴影是否分开？座面与扶手之间的地面孔洞是否保留？", "左右裁切椅子的可见轮廓及网布表面处理是否需要修订？"],
          ["本图能确认可见实体部件，但边缘仍为助手多边形近似，待人工复核", "视野外/遮挡后的腿不补画；阴影不算实体", "模型只输出静态实体5，不能据此细分椅子或给出可通行宽度"])


def c03():
    p=poly
    regions=[
        p("building_wall",5,[(0,0),(540,0),(540,960),(0,960)],"可见室内建筑表面，地面与台阶随后覆盖"),
        p("window_glazing_uncertain",255,[(0,0),(359,0),(357,158),(0,165)],"窗格透视、玻璃开闭及远处草地不作为眼前通道标签",ignore_reason="window_glass_or_opening_and_distant_background"),
        p("window_bottom_frame",5,[(0,150),(357,147),(358,169),(0,177)]),
        rod("window_left_frame",(13,0),(20,153),8),
        rod("window_vertical_1",(75,0),(87,153),9),
        rod("window_vertical_2",(169,0),(178,152),10),
        rod("window_vertical_3",(266,0),(272,152),9),
        rod("window_right_frame",(352,0),(352,157),10),
        p("landing_visible",0,[(0,383),(479,403),(493,416),(540,418),(540,595),(104,567),(0,575)],"落地平台与台阶分开；阴影、绿色灯光映射仍按表面标"),
        p("stair_flight",3,[(0,574),(102,565),(540,594),(540,960),(0,960)],"整段真实可见踏面和立面为台阶3，不把踏面填为平地，也不把内部边线改成4"),
    ]
    rail=[]
    for ident,a,b,width in [("rail_top",(0,435),(101,428),8),("rail_post_right",(100,432),(109,570),7),
                            ("rail_post_left",(5,440),(10,579),6),("rail_cross_1",(0,472),(102,459),4),
                            ("rail_cross_2",(0,503),(104,489),4),("rail_cross_3",(0,534),(106,520),4),
                            ("rail_cross_4",(0,565),(108,549),4),("rail_inner_post",(59,434),(63,568),5),
                            ("rail_diagonal",(47,437),(3,571),5)]:
        regions.append(rod(ident,a,b,width));rail.append(ident)
    risks=[
        risk("stair_structure","stair_flight",[(0,557),(540,557),(540,960),(0,960)],[3],["stair_flight"],
             note="可见整段台阶覆盖；边线只用于局部复核，未测高度/距离",edge_lines=[[(8,592),(532,622)],[(8,634),(532,669)],[(8,689),(532,731)],[(8,752),(532,802)],[(8,832),(532,890)]]),
        risk("landing_before_stairs","ground_candidate",[(112,414),(532,429),(532,588),(116,561)],[0],["landing_visible"],
             note="平台像素单独统计，不能把平台与台阶合成一片平地"),
        risk("stair_railing","railing",[(0,419),(118,419),(118,585),(0,585)],[5],rail,
             [[(60,504),(66,504)]],"杆件外的孔洞保留平台或台阶，不填成整块实体")]
    draft("C03",regions,risks,["最上一级台阶与平台的分界是否贴合？内部踏面统一为台阶3是否清楚？", "左侧扶栏杆件、孔洞后平台/台阶以及窗区ignore是否需要修订？"],
          ["台阶整体区域已勾画，辅助边线为选取的可见边缘草稿，非完整台阶级数或几何测量", "窗格内玻璃/外景歧义保留ignore，后续可按用户确认的结构精修", "扶栏细边需要人工复核"])


def c04():
    p=poly
    regions=[
        p("unresolved_room_background",255,[(0,0),(540,0),(540,960),(0,960)],"弱光区域先保留不确定/未完成状态，只用后续能确认的表面覆盖；不是把全部黑暗默认当实体",ignore_reason="low_light_unresolved_or_untraced_background"),
        p("visible_ceiling",5,[(0,0),(540,0),(540,98),(475,185),(400,246),(353,193),(351,146),(222,151),(222,174),(54,186),(0,188)],"可辨认的天花板和顶部结构"),
        p("rear_wall_and_window_frame",5,[(54,163),(221,162),(222,176),(68,183),(74,483),(224,470),(225,533),(246,533),(245,598),(186,612),(193,562),(128,551),(88,542),(56,532)],"可辨认后墙与窗框，窗格透视歧义随后忽略"),
        p("right_wall_and_board",5,[(351,0),(540,0),(540,960),(522,960),(478,833),(437,707),(425,615),(384,610),(386,394),(399,391),(400,248),(351,214)],"可辨认右侧墙面/黑板平面；边界仍待人工复核"),
        p("window_upper_uncertain",255,[(67,184),(223,177),(224,276),(74,280)],"窗区透视与玻璃边界未确认，不能把室外当室内地面",ignore_reason="window_surface_and_outside_view_uncertain"),
        p("window_lower_left_uncertain",255,[(76,303),(168,302),(168,469),(75,477)],"窗区遮挡及透视不明",ignore_reason="window_surface_occlusion_uncertain"),
        p("window_lower_right_uncertain",255,[(182,302),(225,301),(229,465),(184,469)],"窗区透视不明",ignore_reason="window_surface_occlusion_uncertain"),
        p("deep_left_mix",255,[(0,190),(52,187),(58,331),(59,526),(35,537),(0,535)],"左侧边界深暗，不能可靠区分遮挡表面",ignore_reason="deep_shadow_object_boundary_unresolved"),
        p("curtain_visible",5,[(222,153),(342,145),(353,171),(351,204),(343,238),(342,385),(316,409),(310,481),(289,510),(252,519),(223,513)],"可辨认的褶皱布面归合并实体，不补造具体物体播报名"),
        p("under_curtain_mix",255,[(244,502),(313,483),(323,503),(320,594),(246,598)],"布面/家具/墙面交界很暗，先保留未确定边界",ignore_reason="occluded_dark_surface_mix"),
        p("floor_upper_visible",0,[(188,611),(425,614),(440,672),(447,730),(478,831),(167,832),(171,780),(177,735),(184,695),(188,662)],"只标真实可见的室内表面，不按通道延伸补出黑暗地面"),
        p("floor_foreground_visible",0,[(167,855),(484,854),(522,960),(0,960),(0,947),(135,911),(143,884)],"前景可见表面，未由平面推断高差"),
        p("lectern_visible_surface",5,[(0,540),(37,539),(54,547),(161,563),(194,562),(194,611),(183,645),(177,681),(173,737),(166,797),(157,831),(137,865),(140,890),(129,914),(90,923),(0,920)],"可辨认家具/器材可见表面归静态实体，黑色不直接等于无障碍"),
        p("right_column_visible",5,[(323,357),(354,350),(379,357),(385,396),(383,581),(379,612),(341,616),(322,606),(318,584),(319,393)],"可见立式实体轮廓；不从合并类别推断设备名称"),
        p("floor_clutter_uncertain",255,[(176,669),(209,676),(219,727),(213,749),(189,755),(171,737)],"器材底座/线缆与暗部交叠，不能猜成平地或填满实体",ignore_reason="small_floor_clutter_dark_overlap"),
        p("metal_strip_structure_uncertain",255,[(151,828),(478,828),(486,854),(163,857)],"看得见金属条，但不能由照片确认是接缝、门槛还是一级踏步；暂不标3或4",ignore_reason="visible_strip_height_and_structure_unresolved"),
        p("lower_left_shadow_uncertain",255,[(0,920),(90,922),(137,907),(145,914),(134,941),(0,960)],"前景深暗及家具遮挡，保留不可确认区",ignore_reason="foreground_dark_occlusion_unresolved"),
    ]
    risks=[
        risk("low_light_visible_floor","ground_candidate",[(188,607),(424,607),(477,824),(171,824)],[0],["floor_upper_visible"],
             note="仅核可见地面覆盖；忽略区不得当作已确认空旷，标签255也不代表模型支持未知检测"),
        risk("visible_static_column","static_obstacle",[(314,345),(391,345),(391,624),(314,624)],[5],["right_column_visible"],
             note="仅实体轮廓，未验证高度、距离或是否进入人体占用空间")]
    draft("C04",regions,risks,["可见地面的范围是否可以确认？深暗交界是否应扩大或缩小ignore？", "前方金属条现场是什么结构：普通接缝、门槛，还是一级踏步？当前保留255，请依据现场确认。", "窗区、线缆/底座及左下遮挡区域哪些可以可靠补标？"],
          ["仅凭当前弱光画面无法确认的地方显式忽略，不使用增强画面或场景记忆补标签", "墙面、黑板和器材边缘仍为多边形近似，待人工复核", "金属条高差不明，不能据此输出台阶高度或行走判断"])


if __name__=="__main__":
    c01()
    c02()
    c03()
    c04()
