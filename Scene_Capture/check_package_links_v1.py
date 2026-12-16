"""检查可复制包内 HTML/Markdown 显式本地链接，避免声明可看的资源缺失。"""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
import json
import hashlib
import posixpath
import re
from zipfile import ZipFile


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for key, value in attrs if key in ('href', 'src'))


base = Path(__file__).resolve().parent
archive = base / 'evidence/surface_v1/surface_v1-demo.zip'
missing = []
with ZipFile(archive) as z:
    names = set(z.namelist())
    build=json.loads(z.read('Scene_Capture/package_build_manifest_v1.json').decode('utf8'))
    hash_mismatch=[item['path'] for item in build['files'] if
                   hashlib.sha256(z.read(item['path'])).hexdigest()!=item['sha256']]
    for name in names:
        if not name.endswith(('.html', '.md')):
            continue
        content = z.read(name).decode('utf8')
        if name.endswith('.html'):
            parser = Links()
            parser.feed(content)
            links = parser.links
        else:
            links = re.findall(r'!?\[[^]]+\]\(([^)]+)\)', content)
        for link in links:
            if link.startswith(('http:', 'https:', 'mailto:', '#', 'data:')):
                continue
            local = unquote(link.split('#', 1)[0].split('?', 1)[0]).strip('<>')
            if not local:
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), local))
            if target not in names:
                missing.append({'from': name, 'link': link, 'target': target})
    corrupt = z.testzip()
report = {'archive': str(archive), 'files': len(names), 'broken_local_links': missing,
          'zip_corrupt_member': corrupt,'build_manifest_hash_mismatch':hash_mismatch}
(base / 'evidence/package_links_v1.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
print(json.dumps(report, ensure_ascii=False))
if missing or corrupt or hash_mismatch:
    raise SystemExit(1)
