"""从保存的同一帧类别图生成可本地打开的对照；无需再次推理。"""
import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np

from runtime import ROOT, CITY_COLORS, CITY_NAMES, imread, imwrite, overlay
from video import annotate

selection = json.loads((ROOT/"results/selection.json").read_text())
entries = json.loads((ROOT/"data/manifest.json").read_text())
output = ROOT/"results/comparison"
output.mkdir(exist_ok=True)
items = []
for entry in entries:
    if entry["split"] != selection["split"]:
        continue
    image = imread(ROOT/entry["image"])
    panels = [annotate(image,["原图",f"{entry['session'][:12]} | 帧{entry['frame']}"])]
    links = []
    for tag in selection["tags"]:
        directory = ROOT/"results"/tag
        mask_path = directory/"masks"/(entry["id"]+".png")
        mask = cv2.imdecode(np.fromfile(mask_path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        metrics = json.loads((directory/"summary.json").read_text())
        cfg = metrics["config"]
        label="YOLO26n-sem u8.4.194" if cfg["model"]=="yolo" else "PIDNet-S 4c158cf"
        panels.append(annotate(overlay(image,mask),[f"{label} | {cfg['backend']} {cfg['precision']} | {cfg['size']}",
                                                   "距离/人体通行/规划：未验证"]))
        links.append(tag)
    montage = np.concatenate(panels,axis=1)
    filename = entry["id"]+".jpg"
    imwrite(output/filename,montage)
    items.append(f'<figure data-session="{html.escape(entry["session"])}"><img loading="lazy" src="comparison/{filename}"><figcaption>{html.escape(entry["id"])}</figcaption></figure>')
legend = "".join(f'<span><i style="background:rgb{tuple(map(int,color))}"></i>{name}</span>'
                 for color,name in zip(CITY_COLORS,CITY_NAMES))
document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>轻量语义感知真实对照</title>
<style>body{font-family:Microsoft YaHei,system-ui;background:#111827;color:#e5e7eb;margin:28px}h1{font-size:28px}p{line-height:1.8}figure{margin:24px 0;border:1px solid #374151;border-radius:8px;overflow:hidden}img{width:100%;display:block}figcaption{padding:10px;font-size:13px}select{padding:8px;background:#1f2937;color:white}.legend{display:flex;flex-wrap:wrap;gap:12px}.legend span{font-size:13px}.legend i{display:inline-block;width:16px;height:12px;margin-right:5px}</style>
<h1>轻量语义感知 · 同帧对照</h1><p>左：原图；中/右：真实模型逐像素输出。颜色固定为Cityscapes原始19类。候选地面仅供分割评测；距离、人体通行与规划均未验证。未知类别不代表空旷。这里展示保存结果，不代表实时帧率。</p>"""
document += '<div class="legend">'+legend+'</div><p>按场次筛选：<select id="session"><option value="all">全部</option>'
document += "".join(f'<option>{s}</option>' for s in sorted({e["session"] for e in entries if e["split"]==selection["split"]}))+'</select></p>'
document += "".join(items)
document += """<script>document.querySelector('#session').onchange=e=>document.querySelectorAll('figure').forEach(f=>f.hidden=e.target.value!=='all'&&f.dataset.session!==e.target.value)</script></html>"""
(ROOT/"results/对照.html").write_text(document,encoding="utf-8")
print(ROOT/"results/对照.html")
