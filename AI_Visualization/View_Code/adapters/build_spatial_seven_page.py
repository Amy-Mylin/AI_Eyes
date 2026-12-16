"""从冻结七帧原件生成同页离线入口与压缩只读包。"""

import base64
import gzip
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / 'AI_Visualization/View_Code'
SOURCE = ROOT / 'Main_Control/integration/results/spatial_closed_boundary_final_20261110/history_v2.jsonl'
TARGET = ROOT / 'AI_Visualization/素材/records'
EXPECTED_SHA256 = '07a6b82d63503ea86002cb3d0877a7107496b888ef4f8994316079a540aaea39'


def main():
    raw = SOURCE.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError('冻结七帧原件哈希已变化，拒绝生成页面')
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    html = (CODE / 'spatial-check.html').read_text(encoding='utf-8')
    js = (CODE / 'src/spatial-check.js').read_text(encoding='utf-8')
    marker = '<script id="sample" type="application/json">null</script>'
    script = '<script type="module" src="./src/spatial-check.js"></script>'
    if html.count(marker) != 1 or html.count(script) != 1:
        raise ValueError('源空间页结构已变化，请核内嵌位置')
    html = html.replace(marker, '<script id="sample" type="application/json">'
                        + base64.b64encode(compressed).decode('ascii') + '</script>')
    html = html.replace(script, '<script>' + js + '</script>')
    html = html.replace(
        '<a href="./depth-observation.html">查看已有两帧真实深度记录 ↗</a>',
        '<span>两帧真实深度记录请从主大屏另开。</span>',
    )
    html = html.replace(
        '<a href="./records/spatial-seven-review.html" download="七帧空间离线回看.html">下载七帧离线回看页 ↧</a>',
        '',
    )
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / 'spatial-seven.jsonl.gz').write_bytes(compressed)
    (TARGET / 'spatial-seven-review.html').write_text(html, encoding='utf-8')
    print('原件', len(raw), actual)
    print('压缩只读包', len(compressed))
    print('离线页面', TARGET / 'spatial-seven-review.html')


if __name__ == '__main__':
    main()
