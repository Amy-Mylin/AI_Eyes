#!/usr/bin/env python3
"""显式把人工审阅的设计事实展开为带来源哈希的固定检查清单。"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import os


PACKAGE = Path(__file__).resolve().parent.parent
SOURCE_KINDS = {"r1_view", "component_datasheet", "design_document", "measurement", "other"}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="人工审阅后显式刷新设计登记与来源哈希")
    parser.add_argument("--facts", type=Path, default=PACKAGE / "inputs" / "设计事实.json")
    parser.add_argument("--out", type=Path, default=PACKAGE / "inputs" / "design_registry.json")
    args = parser.parse_args()
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    if not isinstance(facts, dict) or facts.get("evidence_kind") != "actual_project_registry":
        raise ValueError("设计事实必须明确为 actual_project_registry")
    root = Path(facts["source_root"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("source_root 必须为已存在的绝对项目根")
    registry = dict(facts)
    registry["schema"] = "glasses-design-input.v1"
    registry["sources"] = []
    for source in facts["sources"]:
        if source["evidence_type"] not in SOURCE_KINDS:
            raise ValueError(f"不支持的来源类型: {source['id']}")
        rel = Path(source["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"来源路径必须在项目内: {source['id']}")
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"来源文件不存在或越界: {source['id']}")
        registry["sources"].append({**source, "sha256": hash_file(path)})
    registry["parts"] = [{**facts["part_defaults"], **part} for part in facts["parts"]]
    registry["connections"] = [{**facts["connection_defaults"], **connection}
                               for connection in facts["connections"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(registry, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=args.out.parent,
                                     delete=False) as stream:
        stream.write(payload)
        temp = Path(stream.name)
    os.replace(temp, args.out)
    print(f"sources={len(registry['sources'])} parts={len(registry['parts'])} connections={len(registry['connections'])}")
    print(args.out)


if __name__ == "__main__":
    main()
