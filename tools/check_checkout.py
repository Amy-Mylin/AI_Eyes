"""离线核对整机仓库、子模块、联网运行资源与首轮 P0 源码。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ONLINE = ROOT / "A_Eyes_Online"
SUBMODULES = (
    "A_Eyes_Online",
    "Moxing/body_measurement_lab/github/ai-eyes-body-model",
    "Moxing/perception_lab/third_party/PIDNet",
)
# 指纹来自此次发布所用的历史安装清单。它不代表当前开发代码已经部署。
INSTALLED_MANIFEST_SHA = "f3051d21eccc24de62c398c564dbc127ae7313b9c050b604c28604f1a65b58ab"


def git(folder: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(folder), *args], encoding="utf-8", errors="replace"
    ).strip()


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(base: Path, name: str) -> Path:
    path = (base / name).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"文件缺失或路径越界 {name}")
    return path


def main() -> int:
    problems = []
    for name in SUBMODULES:
        folder = ROOT / name
        if not (folder / ".git").exists():
            problems.append(f"未检出 {name}，请运行 git submodule update --init --recursive")
            continue
        expected = git(ROOT, "rev-parse", f"HEAD:{name}")
        if git(folder, "rev-parse", "HEAD") != expected:
            problems.append(f"子模块提交与总仓库不一致 {name}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1

    assets = ONLINE / "runtime-assets"
    manifest = json.loads((assets / "sha256.json").read_bytes())
    manifest.pop("installed-source.json")
    for name, record in manifest.items():
        path = checked_path(assets, name)
        if path.stat().st_size != record["bytes"] or checksum(path) != record["sha256"]:
            problems.append(f"运行资产不匹配 {name}，请检查 LFS 下载")
    if checksum(assets / "installed-source.json") != INSTALLED_MANIFEST_SHA:
        problems.append("历史安装清单版本变化，需要重新核实基线")

    evidence = ROOT / "Big_idea/验证记录/整机联调/B②/小鹿整合/源码指纹.json"
    sources = json.loads(evidence.read_bytes())
    for item in sources:
        if checksum(checked_path(ROOT, item["path"])) != item["sha256"]:
            problems.append(f"与整合验证时的文件不同 {item['path']}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"核对通过。{len(SUBMODULES)} 个子模块、{len(manifest)} 项运行资产、"
          f"1 份历史安装清单、{len(sources)} 份 P0 源文件。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"无法完成核对。{exc}")
