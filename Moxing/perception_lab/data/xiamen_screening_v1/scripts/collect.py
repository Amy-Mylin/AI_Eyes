"""小批Commons素材收集：逐文件元数据、下载预算与原始字节校验。"""
import argparse
import hashlib
import html
import json
import re
import time
import email.utils
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://commons.wikimedia.org/w/api.php"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "AI-Eyes-local-screening/1.0 (small-batch source review)"
CATEGORIES = [
    "Streets of Xiamen", "Zhongshan Road (Xiamen)", "Longtou Road", "Haihou Road",
    "Shentian Road", "Xiamen Railway Culture Park", "Jinbang Park", "Huandao Road, Xiamen",
]


def dump(path, value):
    (ROOT/path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def plain(value):
    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def query(params, filename):
    cached=ROOT/"metadata"/filename
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))["response"]
    cooldown=ROOT/"metadata/next_request_after.json"
    if cooldown.exists() and time.time()<json.loads(cooldown.read_text())["epoch"]:
        raise RuntimeError("仍在服务器退避窗口，保留缓存并稍后继续")
    for attempt in range(3):
        try:
            response = SESSION.get(API, params={"action":"query", "format":"json", **params}, timeout=35)
            if response.status_code==429:
                defer(response)
            response.raise_for_status()
            result = response.json()
            if "error" in result:
                raise RuntimeError(result["error"])
            dump("metadata/"+filename, {"request_url":response.url, "retrieved_at":time.strftime("%Y-%m-%dT%H:%M:%S%z"), "response":result})
            time.sleep(3)
            return result
        except Exception as error:
            with (ROOT/"metadata/failures.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"stage":"metadata", "params":params, "attempt":attempt+1, "error":str(error)}, ensure_ascii=False)+"\n")
            if attempt == 2 or "HTTP 429" in str(error):
                raise
            time.sleep(2+attempt)


def metadata():
    memberships = {}
    for index, category in enumerate(CATEGORIES):
        result = query({"list":"categorymembers", "cmtitle":"Category:"+category,
                        "cmtype":"file", "cmlimit":100}, f"category_{index+1:02}.json")
        if "continue" in result:
            raise RuntimeError("分类超过本次小批上限，需明确分页后再选择")
        for item in result["query"]["categorymembers"]:
            memberships.setdefault(item["title"], []).append(category)
        print(category, len(result["query"]["categorymembers"]), flush=True)
    rows=[]
    titles=sorted(memberships)
    for index in range(0,len(titles),10):
        result=query({"prop":"imageinfo|coordinates", "titles":"|".join(titles[index:index+10]),
                      "iiprop":"url|size|sha1|timestamp|user|extmetadata", "iiurlwidth":800,
                      "colimit":"max"}, f"files_{index//10+1:02}.json")
        for page in result["query"]["pages"].values():
            info=page.get("imageinfo",[{}])[0]
            ext=info.get("extmetadata",{})
            fields={key:value.get("value","") for key,value in ext.items()}
            rows.append({"pageid":page.get("pageid"),"title":page["title"],
                         "categories":memberships[page["title"]],"info":info,
                         "coordinates":page.get("coordinates",[]),"fields":fields,
                         "author":plain(fields.get("Artist")),
                         "date":plain(fields.get("DateTimeOriginal")) or "未知",
                         "description":plain(fields.get("ImageDescription")),
                         "license":fields.get("LicenseShortName",""),
                         "license_url":fields.get("LicenseUrl","")})
    rows.sort(key=lambda r:r["title"])
    for index,row in enumerate(rows,1):
        row["catalog_id"]=f"C{index:03}"
    dump("metadata/catalog.json",rows)
    print("unique file metadata",len(rows),flush=True)


def defer(response):
    raw=response.headers.get("Retry-After","")
    try:
        seconds=float(raw)
    except ValueError:
        try:
            seconds=email.utils.parsedate_to_datetime(raw).timestamp()-time.time()
        except (ValueError,TypeError):
            seconds=120
    until=time.time()+max(1,seconds)
    dump("metadata/next_request_after.json",{"epoch":until,"retry_after":raw,"status":429,
                                           "source":response.url,"headers":dict(response.headers)})
    raise RuntimeError(f"HTTP 429，遵守Retry-After={raw or 'missing; conservative 120s'}；停止本次请求，不并发重试")


def download(url, relative, expected_bytes=None):
    path=ROOT/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and (expected_bytes is None or path.stat().st_size==expected_bytes):
        return
    cooldown=ROOT/"metadata/next_request_after.json"
    if cooldown.exists() and time.time()<json.loads(cooldown.read_text())["epoch"]:
        raise RuntimeError("仍在服务器退避窗口，不开始新的下载")
    # 所有网络下载累计计账，含初筛预览；不以解压后大小代替下载量。
    ledger_path=ROOT/"metadata/downloads.jsonl"
    downloaded=sum(json.loads(line).get("bytes",0) for line in ledger_path.read_text().splitlines()) if ledger_path.exists() else 0
    for attempt in range(3):
        try:
            with SESSION.get(url,stream=True,timeout=(15,45)) as response:
                if response.status_code==429:
                    defer(response)
                response.raise_for_status()
                header_size=int(response.headers.get("Content-Length",0))
                if downloaded+max(header_size,expected_bytes or 0)>200_000_000:
                    raise RuntimeError("下载预算将超过200MB")
                total=0
                with path.open("wb") as f:
                    for chunk in response.iter_content(256*1024):
                        if chunk:
                            total+=len(chunk)
                            if downloaded+total>200_000_000:
                                raise RuntimeError("下载达到200MB预算")
                            f.write(chunk)
                if expected_bytes is not None and total!=expected_bytes:
                    raise RuntimeError(f"原图字节数不符: {total} != {expected_bytes}")
                record={"url":url,"final_url":response.url,"path":relative,"bytes":total,
                        "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                        "time":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"content_type":response.headers.get("Content-Type")}
                with ledger_path.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(record,ensure_ascii=False)+"\n")
                print(relative,total,flush=True)
                time.sleep(10)
                return
        except Exception as error:
            with (ROOT/"metadata/failures.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps({"stage":"download","url":url,"path":relative,"attempt":attempt+1,"error":str(error)},ensure_ascii=False)+"\n")
            if attempt==2 or "HTTP 429" in str(error):
                raise
            time.sleep(3+attempt)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["metadata","previews","originals"])
    args=parser.parse_args()
    if args.action=="metadata":
        metadata()
    else:
        catalog={r["catalog_id"]:r for r in json.loads((ROOT/"metadata/catalog.json").read_text(encoding="utf-8"))}
        selection=json.loads((ROOT/("preview_selection.json" if args.action=="previews" else "selection.json")).read_text())
        for identifier in selection:
            row=catalog[identifier]
            info=row["info"]
            if not row["license_url"] or not row["license"].startswith(("CC BY", "CC0")):
                raise RuntimeError(f"该图许可需单独处理，停止自动下载: {identifier}")
            if args.action=="previews":
                download(info["thumburl"],f"previews/{identifier}.jpg")
            else:
                download(info["url"],f"images/{identifier}.jpg",info["size"])
