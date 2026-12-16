"""校验已下载原始字节与真实像素，生成分层清单、署名来源和离线预览。"""
import csv
import datetime
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from dateutil import parser as date_parser

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT.parents[1]/"results/xiamen_screening_v1"
REPORT.mkdir(parents=True,exist_ok=True)
catalog=json.loads((ROOT/"metadata/catalog.json").read_text(encoding="utf-8"))
curation=json.loads((ROOT/"curation.json").read_text(encoding="utf-8"))
variants={r["catalog_id"]:r for r in json.loads((ROOT/"primary_variants.json").read_text())}
ledger=[json.loads(line) for line in (ROOT/"metadata/downloads.jsonl").read_text(encoding="utf-8").splitlines()]
download_by_path={r["path"]:r for r in ledger}
metadata_sources={}
for path in [ROOT/"metadata/files_01.json",ROOT/"metadata/files_02.json",ROOT/"metadata/focused_10.json"]:
    snapshot=json.loads(path.read_text(encoding="utf-8"))
    for page in snapshot["response"]["query"]["pages"].values():
        metadata_sources[page["title"]]={"file":str(path.relative_to(ROOT)),"api_url":snapshot["request_url"],
                                         "retrieved_at":snapshot["retrieved_at"]}


def save(path,value):
    (ROOT/path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def actual(path):
    blob=path.read_bytes()
    with Image.open(path) as image:
        image.load()
        width,height=image.size
        fmt=image.format
    return {"bytes":len(blob),"width":width,"height":height,"format":fmt,
            "sha256":hashlib.sha256(blob).hexdigest(),"sha1":hashlib.sha1(blob).hexdigest(),
            "readable_full_decode":True}


items=[]
excluded=[]
renames=[]
for source in catalog:
    identifier=source["catalog_id"]
    review=curation[identifier]
    if review["status"]=="excluded":
        excluded.append({"id":identifier,"title":source["title"],"date_raw":source["date"],
                         "file_page":source["info"].get("descriptionurl"),
                         "visual_reviewed":review.get("visually_seen",True),"review_basis":"官方预览联系表" if review.get("visually_seen",True) else "仅文件元数据",
                         "reason":review["reason"]})
        continue
    if review["status"]=="primary":
        variant=variants[identifier]
        old=ROOT/variant["path"]
        new=ROOT/f"images/{identifier}.jpg"
        if old!=new and old.exists():
            assert old.resolve().parent==(ROOT/"images").resolve()
            assert new.resolve().parent==(ROOT/"images").resolve()
            if new.exists():
                raise RuntimeError("拒绝覆盖已存在的规范命名文件")
            old.rename(new)
            renames.append({"from":variant["path"],"to":str(new.relative_to(ROOT)),"reason":"文件名不以请求宽度冒充真实像素"})
        path=new
        record=download_by_path[variant["path"]]
        suggestion=[variant["width"],variant["height"]]
        requested_width=variant["requested_width"]
        snapshot=variant["metadata_snapshot"]
    else:
        path=ROOT/f"previews/{identifier}.jpg"
        record=download_by_path[str(path.relative_to(ROOT))]
        suggestion=[source["info"].get("thumbwidth"),source["info"].get("thumbheight")]
        requested_width=800
        snapshot=metadata_sources[source["title"]]["file"]
    checked=actual(path)
    assert checked["sha256"]==record["sha256"],identifier
    original=source["info"]
    original_match=checked["sha1"]==original["sha1"] and checked["bytes"]==original["size"]
    kind="original" if original_match else "official_thumbnail"
    fields=source["fields"]
    license_id=fields.get("License","")
    assert license_id in {"cc-by-sa-4.0","cc-by-sa-3.0","cc-by-sa-2.0","cc-by-3.0"},identifier
    assert source["license_url"].startswith("https://creativecommons.org/licenses/"),identifier
    capture_date=date_parser.parse(source["date"],fuzzy=True).date().isoformat()
    item={"id":identifier,"role":review["status"],"title":source["title"],
          "file_page":original["descriptionurl"],"original_url":original["url"],
          "download_url":record["url"],"http_final_url":record["final_url"],
          "download_kind":kind,"local_path":str(path.relative_to(ROOT)),
          "downloaded_at":record["time"],"file":checked,
          "original":{"width":original["width"],"height":original["height"],
                      "bytes":original["size"],"commons_sha1":original["sha1"]},
          "original_download_status":"downloaded_verified_sha1" if original_match else "pending_rate_limit",
          "direct_original_request_attempted":identifier in {"C002","C007"},
          "official_variant":{"requested_width":requested_width,"api_suggested_dimensions":suggestion,
                              "actual_decoded_dimensions":[checked["width"],checked["height"]],"metadata_snapshot":snapshot},
          "author":source["author"],"author_html_as_provided":fields.get("Artist"),
          "capture_date_raw":source["date"],"capture_date":capture_date,"capture_timezone":"未知，不推测本地时刻",
          "license":{"name":source["license"],"url":source["license_url"],"id":license_id,
                     "copyrighted":fields.get("Copyrighted"),"attribution_required":True,
                     "share_alike":license_id.startswith("cc-by-sa"),
                     "permission_scope_reviewed":"本步按署名/许可链接/相同方式共享条件保存、展示及准备标注；未执行训练或发布",
                     "file_license_verified":True,"evidence":metadata_sources[source["title"]]},
          "location":{"label":review["place"],"description_as_provided":source["description"],
                      "coordinates_as_provided":source["coordinates"],"category_evidence":source["categories"],
                      "all_file_categories_as_provided":fields.get("Categories"),
                      "evidence_scope":"公开文件文字/坐标/分类语境；非实地核验，未根据画面猜街名"},
          "visual_review":{"actually_viewed":True,"basis":"官方预览/编号联系表，非逐像素人工标注",
                           "reason":review["reason"],"tags":review["tags"],"limitations":review["limitation"],
                           "controller_review":review.get("controller_review","主控后续逐图复核")},
          "annotation_status":"unannotated_no_semantic_ground_truth","split":None,
          "worn_camera_viewpoint_verified":False,"pixel_modification":"下载字节未编辑；官方缩略图已由Commons缩放，原图保持原样",
          "capture_group_hint":source["author"]+" | "+capture_date,
          "capture_group_hint_scope":"仅同作者同日期线索，不证明独立走行场次，也不作训练/测试划分"}
    items.append(item)

if renames:
    save("metadata/local_renames.json",renames)
manifest={"schema_version":1,"created_at":datetime.datetime.now().astimezone().isoformat(),
          "purpose":"厦门静态候选素材初筛，待主控逐图选择，不含模型结果",
          "primary_count":sum(r["role"]=="primary" for r in items),
          "conditional_count":sum(r["role"]=="conditional" for r in items),"items":items,
          "excluded":excluded,"no_semantic_ground_truth":True,"train_test_split_assigned":False,
          "scope":{"model_inference":False,"new_model_download":False,"training":False,"user_upload":False}}
save("manifest.json",manifest)
columns=["id","role","title","local_path","download_kind","download_width","download_height","download_bytes","sha256",
         "original_width","original_height","original_bytes","original_url","original_download_status",
         "file_page","author","capture_date","capture_date_raw","license","license_url","location","coordinates",
         "visual_reviewed","visual_reason","limitations","annotation_status"]
with (ROOT/"sources.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.DictWriter(f,fieldnames=columns)
    writer.writeheader()
    for r in items:
        writer.writerow({"id":r["id"],"role":r["role"],"title":r["title"],"local_path":r["local_path"],
                         "download_kind":r["download_kind"],"download_width":r["file"]["width"],"download_height":r["file"]["height"],
                         "download_bytes":r["file"]["bytes"],"sha256":r["file"]["sha256"],
                         "original_width":r["original"]["width"],"original_height":r["original"]["height"],"original_bytes":r["original"]["bytes"],
                         "original_url":r["original_url"],"original_download_status":r["original_download_status"],"file_page":r["file_page"],
                         "author":r["author"],"capture_date":r["capture_date"],"capture_date_raw":r["capture_date_raw"],
                         "license":r["license"]["name"],"license_url":r["license"]["url"],"location":r["location"]["label"],
                         "coordinates":json.dumps(r["location"]["coordinates_as_provided"]),"visual_reviewed":True,
                         "visual_reason":r["visual_review"]["reason"],"limitations":r["visual_review"]["limitations"],
                         "annotation_status":r["annotation_status"]})

esc=lambda value:html.escape(str(value),quote=True)
cards=[]
for r in items:
    role="主候选" if r["role"]=="primary" else "条件参考"
    credits=f"{r['title'][5:]} — {r['author']} — {r['license']['name']}"
    cards.append(f'''<article data-role="{r['role']}"><h2>{r['id']} · {role}</h2>
<a href="{esc(r['local_path'])}"><img loading="lazy" src="{esc(r['local_path'])}" alt="{esc(r['id'])}"></a>
<p class="credits">{esc(credits)} <a href="{esc(r['license']['url'])}">许可</a> · <a href="{esc(r['file_page'])}">独立文件页</a></p>
<p>{esc(r['location']['label'])} · 拍摄 {esc(r['capture_date'])}</p>
<p>{esc(r['download_kind'])} · 实际 {r['file']['width']}×{r['file']['height']} · {r['file']['bytes']/1e6:.2f} MB</p>
<p>{esc(r['visual_review']['reason'])}</p><p class="limit">{esc(r['visual_review']['limitations'])}</p>
<details><summary>原图与校验</summary><a href="{esc(r['original_url'])}">精确原始链接</a><p>原始{r['original']['width']}×{r['original']['height']}；状态 {esc(r['original_download_status'])}</p><p class="hash">SHA256 {r['file']['sha256']}</p></details></article>''')
excluded_html="".join(f"<li>{r['id']} {esc(r['title'][5:])}：{esc(r['reason'])}（{'已看官方预览' if r['visual_reviewed'] else '仅元数据，未看图'}）</li>" for r in excluded)
document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>厦门候选素材初筛</title>
<style>body{font-family:Microsoft YaHei,system-ui;margin:24px;background:#111827;color:#e5e7eb}p{line-height:1.7}a{color:#93c5fd}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:20px}article{background:#1f2937;padding:16px;border-radius:10px}img{width:100%;height:360px;object-fit:contain;background:#0b1220}.limit{color:#fcd34d}.credits{font-size:13px}.hash{overflow-wrap:anywhere;font-size:12px}button{padding:10px;margin:4px;background:#374151;color:white;border:1px solid #6b7280;border-radius:6px}</style>
<h1>厦门静态候选素材 · 未运行模型</h1><p>9张主候选，8张条件参考。已实际看过官方预览；下载文件已完整解码并核SHA256。主候选不是标注测试集，全部无语义真值、非已核实的佩戴连续视频，尚未分训练/最终测试。颜色、边框和联系表只是预览，无模型输出。</p>
<p>官方API可能按尺寸档返回3840等像素，实际读取尺寸优先于请求宽度。两张文件经SHA1确认与原图一致，其余明确标为official_thumbnail。原图直链限流的缺口逐图记录。全部本地图片可离线查看，外部来源/许可链接联网时打开。</p>
<p><a href="manifest.json">manifest.json</a> · <a href="sources.csv">来源CSV</a> · <a href="来源与使用说明.md">来源与使用说明</a> · <a href="previews/contact_04.jpg">初筛C026–C030联系表</a></p>
<button onclick="filter('all')">全部17</button><button onclick="filter('primary')">主候选9</button><button onclick="filter('conditional')">条件参考8</button><div class="grid">'''+"".join(cards)+"</div><h2>排除记录（不计入17张）</h2><ul>"+excluded_html+'''</ul>
<script>function filter(role){document.querySelectorAll('article').forEach(a=>a.hidden=role!=='all'&&a.dataset.role!==role)}</script></html>'''
(ROOT/"preview.html").write_text(document,encoding="utf-8")

font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
small=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",14)
for role,label in [("primary","主候选"),("conditional","条件参考")]:
    subset=[r for r in items if r["role"]==role]
    height=48+((len(subset)+2)//3)*430
    canvas=Image.new("RGB",(1500,height),"#111827")
    draw=ImageDraw.Draw(canvas)
    draw.text((14,10),f"厦门{label} · 编号联系表 · 仅缩放排版，非模型结果",font=font,fill="white")
    for index,r in enumerate(subset):
        x=(index%3)*500
        y=48+(index//3)*430
        with Image.open(ROOT/r["local_path"]) as image:
            thumb=ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"),(480,350))
        canvas.paste(thumb,(x+10+(480-thumb.width)//2,y+(350-thumb.height)//2))
        draw.text((x+10,y+354),r["id"]+" | "+r["location"]["label"][:25],font=small,fill="white")
        draw.text((x+10,y+377),r["author"][:30]+" | "+r["license"]["name"],font=small,fill="#d1d5db")
        draw.text((x+10,y+400),r["capture_date"]+" | "+r["download_kind"],font=small,fill="#d1d5db")
    canvas.save(ROOT/f"contact_{role}.jpg",quality=94)

downloaded=sum(r["bytes"] for r in ledger)
selected_bytes=sum(r["file"]["bytes"] for r in items)
original_count=sum(r["download_kind"]=="original" for r in items)
summary={"retained":len(items),"primary":9,"conditional":8,"excluded":len(excluded),
         "raw_file_metadata":len(catalog),"viewed_official_previews":29,
         "downloaded_originals_verified":original_count,"official_thumbnails":len(items)-original_count,
         "candidate_file_bytes":selected_bytes,"successful_image_network_bytes":downloaded,
         "all_decodable":True,"all_sha256_match_download_ledger":True,
         "all_file_licenses_verified":True,"license_counts":dict(Counter(r["license"]["name"] for r in items)),
         "date_range_all":[min(r["capture_date"] for r in items),max(r["capture_date"] for r in items)],
         "date_range_primary":[min(r["capture_date"] for r in items if r["role"]=="primary"),max(r["capture_date"] for r in items if r["role"]=="primary")],
         "primary_ids":[r["id"] for r in items if r["role"]=="primary"],
         "conditional_ids":[r["id"] for r in items if r["role"]=="conditional"],
         "no_model_inference":True,"no_semantic_ground_truth":True,"no_split_assigned":True}
assert downloaded<200_000_000
save("verification.json",summary)

instructions=f'''# 厦门候选素材来源与使用说明

本包保留17张：主候选9张、条件参考8张；已实际看过29张官方预览，另有13条排除记录，其中C020仅核元数据、未下载/看图。全部是公开静态照片，没有语义真值、非已核实的佩戴连续视频，尚不能报告准确率，也未预分训练和最终测试。

每图的独立文件页、精确原始链接、作者、拍摄日期原文/规范日期、许可与许可链接、坐标或文字/分类地点证据、原始尺寸、实际下载尺寸和SHA256均在`manifest.json`与`sources.csv`。作者和拍摄日期来自文件元数据；时区未知，不把上传日期替代拍摄日期。精确路名不明时保留未知；C011标题的鹭江道与中山路分类语境均保留，不擅自消除不确定性。

## 文件种类与像素

实际取得{original_count}张与Commons原图SHA1一致的原文件（C022、C028），另{len(items)-original_count}张为官方缩略图。9张主候选实际长边2560–4016像素，参考图实际尺寸逐图记录。官方API按档位返回缩略图，`iiurlwidth=2560`不代表实际2560像素；有些返回3840档或未缩放原图。以完整解码读取的宽高和SHA256为准。

下载图像字节未进行裁剪、重压缩、补图或生成式修改。联系表仅作缩放排版预览，不是新场景、不是模型结果；HTML直接引用本地下载文件，浏览器显示缩放不改变文件。源文件的原图像素只有original条目实际取得，其他条目不冒称原图。

## 逐图许可

保留图逐条核对了独立文件的MediaWiki `imageinfo.extmetadata`，没有使用分类页页脚许可代替图片许可。许可分布：{dict(Counter(r['license']['name'] for r in items))}。CC BY条目须署名、附许可链接并标明修改；CC BY-SA还须在分发改作时遵守相同/兼容许可条件。原图、官方缩略图及联系表应保留本包作者/文件页/许可清单一起使用。本次只保存、展示和准备标注，未开展训练或发布，未替未来模型权重许可作结论。

官方条款：[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)、[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)、[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。每张的具体版本以清单为准，不能把旧版本统改为4.0。

## 覆盖与缺口

主候选覆盖中山路步行街、鼓浪屿龙头路相关街巷/入口、铁路文化公园、金榜公园古道，以及未确定具体路名的厦门街道/自行车道。含近地面、正面/连续台阶、路沿、栏杆阻挡、树荫、行人/车辆遮挡及玻璃店面。条件参考另含海后路、环岛路车道正前方、重遮挡人群、仰拍岩石局部窄阶梯、横向路口和侧视桥梯；不得当作同样合格的主佩戴视角。

主候选拍摄年代为{summary['date_range_primary']}；全部条目为{summary['date_range_all']}。历史街景不代表2026年现状。同作者同日期只作相关组线索，不证明独立走行；没有连续帧、同步深度、真实碰撞/距离标签、完整室内或经测低照度条件。尚需主控逐图选择及后续人工参考标注。

## 限流与复现

初次元数据扫描在取得20份后遇429；随后完全复用分类/文件缓存，只补10个目标元数据，未继续全分类扫描。原图直链先后对C002和C007遇429；后续按`Retry-After:10`停止/退避，不并发重试，改一次官方高分辨率缩略图查询；其中两张API返回未缩放原图并核实SHA1。其他原图状态为pending_rate_limit，不表示每张都已做过原图失败请求。响应头、错误和精确URL在`metadata/failures.jsonl`及`next_request_after.json`，重命名历史在`local_renames.json`。

本批成功图像下载约{downloaded/1e6:.2f}MB，保留条目实际文件约{selected_bytes/1e6:.2f}MB，低于200MB预算。缓存元数据与已下载文件应保留，不清缓存重扫。复现检查命令（工程独立Python）：

```powershell
cd E:\\AI_Eyes\\Moxing\\perception_lab
.\\.venv\\Scripts\\python.exe data\\xiamen_screening_v1\\scripts\\build_bundle.py
```

`focused_metadata.py`只复用既有缓存并补固定10个目标；`primary_thumbnails.py`用于固定9张目标。已经保存的元数据不重复请求。请勿重新进行全分类扫描；服务器429时遵守Retry-After，原图缺口可保留，不持续重试。
'''
(ROOT/"来源与使用说明.md").write_text(instructions,encoding="utf-8")
table=["|编号|角色|地点|拍摄日期|实际下载像素|文件种类|初筛结论|","|---|---|---|---|---|---|---|"]
for r in items:
    table.append(f"|{r['id']}|{'主候选' if r['role']=='primary' else '条件参考'}|{r['location']['label']}|{r['capture_date']}|{r['file']['width']}×{r['file']['height']}|{r['download_kind']}|{r['visual_review']['reason']}|")
report=f'''# 厦门小批候选素材收集报告

日期：{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}。本次只做素材收集、来源许可核验与视觉初筛，未运行模型、未下载新模型、未训练、未改已有推理代码或旧验收结果。

## 当前交付

17张保留条目：**9张主候选、8张条件参考**；13条排除。独立文件元数据30份，其中29张已实际看过官方预览/编号联系表，低清C020仅元数据排除。保留17个文件全部完整解码可读、SHA256与下载账本一致。实际{original_count}个原文件经官方SHA1核对一致，{len(items)-original_count}个官方缩略图，均明确标类型与真实像素。

9张主候选：{', '.join(summary['primary_ids'])}。

8张条件参考：{', '.join(summary['conditional_ids'])}。不把条件参考凑成主测试集；C009仅道路负例/条件参考，C011不能评通路边界，C018不能作主地面测试，C030不能代表沿步行方向观察。C023/C024按横向街边用途降为参考。

主候选以鼓浪屿龙头路相关街巷/入口、中山路、铁路文化公园、金榜公园为已命名地点组；两张仅能确认厦门街道/自行车道，具体路名未定。来自多个作者和拍摄日期，不是同一街道单一摄影序列。地点来自文件文字、坐标与分类语境，未实地核验。

{chr(10).join(table)}

## 来源、许可与下载边界

每图独立元数据保留作者、拍摄日期原文、许可及版本链接、原图URL/尺寸/字节、下载URL/实际尺寸/字节/SHA256、地点证据与审阅理由。许可分布{summary['license_counts']}，均按文件元数据核实CC条件，不使用分类页许可。主控关于C007/C008/C009/C011/C012/C018及最后5张的视觉意见已纳入。

初次API扫描遇429后已停止全面扫描并复用缓存；只补10份目标文件元数据。原图直链429后遵守Retry-After:10，不无限重试；官方较高分辨率缩略图已取得，API按尺寸档位返回的实际像素可能不同于请求宽度，清单采用解码实测。C022/C028是API给出的未缩放原图，SHA1一致；其余原图状态pending_rate_limit，精确原链接保留，不冒称已下载。

成功图像网络下载共约{downloaded/1e6:.2f}MB（含29张初筛预览），保留17个候选文件约{selected_bytes/1e6:.2f}MB。整个本包占用以`verification.json`最终统计为准，远低于200MB。错误、响应头、退避时间、下载SHA256与本地规范重命名记录保留。

## 文件入口

- `data/xiamen_screening_v1/manifest.json`：完整逐图清单，主候选/参考/排除及无标注状态。
- `sources.csv`：便于筛选的来源表；`来源与使用说明.md`：逐图许可条件、年代与使用边界。
- `preview.html`：完全本地图片预览，可切换主候选9张/参考8张，链接每图独立文件页及原图。
- `contact_primary.jpg`、`contact_conditional.jpg`：分层编号联系表；`previews/contact_04.jpg`包含C026–C030，非模型结果。
- `metadata/`：缓存独立API元数据、限流/失败/下载账本；`scripts/`：可复现收集与校验脚本。

## 不具备的证据

没有语义真值、不是佩戴连续视频，也没有同步深度、通行净宽或距离；不能报告准确率、模型优劣或导航路径。主候选年代{summary['date_range_primary']}，不能代表当前厦门路况；全部条目{summary['date_range_all']}。无充分室内或经测弱光素材，树荫不冒充低照度实验。尚未预分训练和最终测试，后续只应在主控逐图筛选后再推进标注与模型对照。
'''
(REPORT/"素材收集报告.md").write_text(report,encoding="utf-8")
summary["package_disk_bytes"]=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
save("verification.json",summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
