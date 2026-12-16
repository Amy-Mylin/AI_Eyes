"""仅缩放排版为检查联系表；不补图、不生成新场景、不作为推理结果。"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/"metadata/catalog.json").read_text(encoding="utf-8"))
font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
small=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",14)
ledger=ROOT/"metadata/downloads.jsonl"
verified={json.loads(line)["path"] for line in ledger.read_text(encoding="utf-8").splitlines() if line.endswith("}")} if ledger.exists() else set()
rows=[r for r in rows if f"previews/{r['catalog_id']}.jpg" in verified]
for start in range(0,len(rows),8):
    canvas=Image.new("RGB",(1440,1960),"#111827")
    draw=ImageDraw.Draw(canvas)
    draw.text((18,10),"厦门候选初筛联系表 · 官方800px预览 · 非模型结果",font=font,fill="white")
    for offset,row in enumerate(rows[start:start+8]):
        x=(offset%2)*720
        y=48+(offset//2)*478
        image=Image.open(ROOT/f"previews/{row['catalog_id']}.jpg").convert("RGB")
        thumb=ImageOps.contain(image,(700,398))
        canvas.paste(thumb,(x+10+(700-thumb.width)//2,y+(398-thumb.height)//2))
        draw.text((x+12,y+402),row["catalog_id"]+"  "+row["title"][5:][:46],font=small,fill="white")
        draw.text((x+12,y+424),row["date"][:35]+" | "+row["license"],font=small,fill="#d1d5db")
        draw.text((x+12,y+446)," / ".join(row["categories"])[:76],font=small,fill="#d1d5db")
    path=ROOT/f"previews/contact_{start//8+1:02}.jpg"
    canvas.save(path,quality=93)
    print(path,flush=True)
