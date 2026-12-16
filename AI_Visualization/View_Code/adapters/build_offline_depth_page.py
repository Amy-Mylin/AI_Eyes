"""把已保存的真实深度记录内嵌到现有观察页，供离线直接打开。"""

from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    project = root.parents[1]
    record = project / 'Big_idea/验证记录/20261109-深度区域观察/深度观察.json'
    output = project / 'AI_Visualization/方案讨论/验证样本/两帧真实深度回看.html'
    html = (root / 'depth-observation.html').read_text(encoding='utf-8')
    code = (root / 'src/depth-observation.js').read_text(encoding='utf-8')
    data = record.read_text(encoding='utf-8')
    if '</script' in data.lower():
        raise ValueError('记录包含 HTML 脚本结束标记，不可直接内嵌')
    html = html.replace(
        '<script id="sample" type="application/json">\n        null\n      </script>',
        '<script id="sample" type="application/json">' + data + '</script>',
    )
    html = html.replace(
        '<script type="module" src="./src/depth-observation.js"></script>',
        '<script>' + code + '</script>',
    )
    if 'src="./src/depth-observation.js"' in html or '>\n        null\n      </script>' in html:
        raise ValueError('源页面结构已变化，离线页未生成')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
