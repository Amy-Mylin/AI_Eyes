"""制作无个人信息的几何场景图；这不是实拍验收样本。"""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent

def main():
    data = ROOT / '数据'
    data.mkdir(exist_ok=True)
    image = Image.new('RGB', (640, 480), '#e8edf2')
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 300), (640, 300), (640, 480), (0, 480)], fill='#b8b3aa')
    # 中央纸箱、左侧椅子、右侧门；不给模型文字标签。
    draw.polygon([(248, 259), (362, 259), (390, 283), (275, 283)], fill='#d8b779', outline='#795831', width=3)
    draw.polygon([(248, 259), (275, 283), (275, 389), (248, 364)], fill='#96703f', outline='#795831', width=3)
    draw.rectangle((275, 283, 390, 389), fill='#bc9259', outline='#795831', width=3)
    draw.line((332, 284, 332, 388), fill='#ead7ad', width=10)
    draw.rectangle((84, 211, 162, 286), fill='#397cc4', outline='#214a75', width=4)
    draw.polygon([(82, 289), (165, 289), (185, 313), (99, 313)], fill='#397cc4', outline='#214a75', width=4)
    for x, y in [(100, 312), (179, 312), (86, 286), (161, 286)]:
        draw.line((x, y, x, 388), fill='#30363c', width=6)
    draw.rectangle((474, 92, 574, 300), fill='#8d5738', outline='#503420', width=7)
    draw.ellipse((550, 198, 560, 208), fill='#e0be58')
    path = data / '自制场景.png'
    image.save(path)
    Image.new('RGB', (640, 480), 'white').save(data / '空白对照.png')
    manifest = dict(source_kind='fixture', is_historical=True, cloud_upload_authorized=True,
        authorization='本轮明确授权的自制图，无实拍、人物或个人数据', question='前方有什么？',
        samples=[dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                      expected=('纸箱、椅子、门；几何示意允许模型表示不确定' if p==path else '空白，不应编造物体'))
                 for p in [path, data/'空白对照.png']])
    (data/'样本清单.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
