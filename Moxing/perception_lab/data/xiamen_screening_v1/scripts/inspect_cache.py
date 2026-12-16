"""仅查看已有缓存，不向Commons请求。"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
cached={}
for path in (ROOT/"metadata").glob("files_*.json"):
    for page in json.loads(path.read_text(encoding="utf-8"))["response"]["query"]["pages"].values():
        cached[page["title"]]=page
print("CACHED FILES")
for title,page in cached.items():
    info=page.get("imageinfo",[{}])[0]
    ext=info.get("extmetadata",{})
    print(title,"|",info.get("width"),info.get("height"),"|",ext.get("LicenseShortName",{}).get("value"))
for path in sorted((ROOT/"metadata").glob("category_*.json")):
    obj=json.loads(path.read_text(encoding="utf-8"))
    print("\n",path.name)
    for page in obj["response"]["query"]["categorymembers"]:
        print(("CACHED " if page["title"] in cached else ""),page["title"])
