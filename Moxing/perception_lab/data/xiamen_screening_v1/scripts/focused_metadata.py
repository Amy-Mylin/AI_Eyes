"""复用20份已取得文件元数据，只补10个多地点目标，不重扫分类。"""
import json
from pathlib import Path

from collect import ROOT, dump, plain, query

cached={}
memberships={}
for path in sorted((ROOT/"metadata").glob("category_*.json")):
    obj=json.loads(path.read_text(encoding="utf-8"))
    category=obj["request_url"].split("cmtitle=")[-1].split("&")[0]
    from urllib.parse import unquote_plus
    category=unquote_plus(category).replace("Category:","")
    for page in obj["response"]["query"]["categorymembers"]:
        memberships.setdefault(page["title"],[]).append(category)
for path in sorted((ROOT/"metadata").glob("files_*.json")):
    for page in json.loads(path.read_text(encoding="utf-8"))["response"]["query"]["pages"].values():
        cached[page["title"]]=page
new=["File:Xiamen Zhongshan Road Pedestrian Street.jpg",
     "File:Longtou Rd in Kulangsu (20170120161108).jpg",
     "File:Gulangyu Market-20191215.jpg",
     "File:Minzu Rd Level Crossing (20170121092632).jpg",
     "File:Xiamen Railway Culture Park 20131231.jpg",
     "File:厦门铁路文化公园.jpg",
     "File:明清古道182102.jpg",
     "File:金榜公园170149.jpg",
     "File:Xiamen-cycle lane.jpg",
     "File:Streets of Xiamen, Peoples Republic of China, East Asia-2.jpg"]
result=query({"prop":"imageinfo|coordinates","titles":"|".join(new),
              "iiprop":"url|size|sha1|timestamp|user|extmetadata","iiurlwidth":800,
              "colimit":"max"},"focused_10.json")
for page in result["query"]["pages"].values():
    cached[page["title"]]=page
rows=[]
for index,(title,page) in enumerate(sorted(cached.items()),1):
    info=page.get("imageinfo",[{}])[0]
    fields={key:value.get("value","") for key,value in info.get("extmetadata",{}).items()}
    rows.append({"catalog_id":f"C{index:03}","pageid":page.get("pageid"),"title":title,
                 "categories":memberships.get(title,[]),"info":info,
                 "coordinates":page.get("coordinates",[]),"fields":fields,
                 "author":plain(fields.get("Artist")),
                 "date":plain(fields.get("DateTimeOriginal")) or "未知",
                 "description":plain(fields.get("ImageDescription")),
                 "license":fields.get("LicenseShortName",""),"license_url":fields.get("LicenseUrl","")})
dump("metadata/catalog.json",rows)
dump("preview_selection.json",[r["catalog_id"] for r in rows if min(r["info"].get("width",0),r["info"].get("height",0))>=800])
print("\n".join(f"{r['catalog_id']} | {r['title']} | {r['date']} | {r['license']} | {r['author']}" for r in rows))
