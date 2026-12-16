"""调用现有空间源码回放其合成真值样例，与真实采集审计分开保存。"""

import argparse
import importlib.util
import json
from pathlib import Path


def run(input_path, source_path):
    input_path = Path(input_path).resolve()
    source_path = Path(source_path).resolve()
    module_spec = importlib.util.spec_from_file_location('project_spatial_check', source_path)
    if module_spec is None or module_spec.loader is None:
        raise ValueError('空间源码无法导入')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    source = json.loads(input_path.read_text(encoding='utf-8'))
    result = module.inspect(source, input_path.parent)
    if result.get('schema') != 'spatial-check-result.v2':
        raise ValueError('空间结果合同不匹配')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.input, args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f"调用 {args.source}: {result['verdict']}；{result['reason']}")


if __name__ == '__main__':
    main()
