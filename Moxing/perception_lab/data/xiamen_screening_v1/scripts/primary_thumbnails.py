"""原图入口限流后，单次查询9张主候选的官方较高分辨率缩略图。"""
import json
from pathlib import Path

from collect import ROOT, query, download, dump

selected=json.loads((ROOT/"selection.json").read_text())
catalog={r["catalog_id"]:r for r in json.loads((ROOT/"metadata/catalog.json").read_text(encoding="utf-8"))}
result=query({"prop":"imageinfo","titles":"|".join(catalog[key]["title"] for key in selected),
              "iiprop":"url|size|sha1","iiurlwidth":2560},"primary_2560.json")
pages={p["title"]:p["imageinfo"][0] for p in result["query"]["pages"].values()}
variants=[]
for identifier in selected:
    info=pages[catalog[identifier]["title"]]
    if info["sha1"]!=catalog[identifier]["info"]["sha1"]:
        raise RuntimeError("源文件版本变化，需要重新核对许可和画面")
    relative=f"images/{identifier}_official2560.jpg"
    download(info["thumburl"],relative)
    variants.append({"catalog_id":identifier,"path":relative,"kind":"official_thumbnail",
                     "url":info["thumburl"],"width":info["thumbwidth"],"height":info["thumbheight"],
                     "requested_width":2560,"metadata_snapshot":"metadata/primary_2560.json"})
    dump("primary_variants.json",variants)
print("official high-resolution thumbnails",len(variants),flush=True)
