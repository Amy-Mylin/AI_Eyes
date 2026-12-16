"""只取得本批指定YOLOE/文本编码器和许可快照；不构造或运行图像模型。"""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models/yoloe_object_frontend_v1"
CLIP_COMMIT = "7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
APPLE_COMMIT = "48faa0fea4b08d74188b3841771aca6ff2c92852"
ASSETS = {
    "yoloe-26n-seg.pt": (11710443, "1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b"),
    "mobileclip2_b.ts": (253794476, "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire(url, path, expected_size=None, expected_sha=None):
    if path.exists():
        if expected_size is not None: assert path.stat().st_size == expected_size
        if expected_sha is not None: assert sha(path) == expected_sha
    else:
        part = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "AI-Eyes-local-research"})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as target:
            final_url = response.url
            while block := response.read(4 * 1024 * 1024):
                target.write(block)
        if expected_size is not None: assert part.stat().st_size == expected_size
        if expected_sha is not None: assert sha(part) == expected_sha
        part.rename(path)
        print(f"downloaded {path.name}: {path.stat().st_size} bytes", flush=True)
    return {"url": url, "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = "https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0"
    release = json.load(urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "AI-Eyes-local-research"}), timeout=30))
    sources = []
    for name, (size, digest) in ASSETS.items():
        asset = next(r for r in release["assets"] if r["name"] == name)
        assert asset["digest"] == "sha256:" + digest and asset["size"] == size
        sources.append({**acquire(asset["browser_download_url"], OUT / name, size, digest),
                        "release": "v8.4.0", "asset_id": asset["id"], "asset_updated_at": asset["updated_at"]})
    sources.append(acquire(f"https://github.com/ultralytics/CLIP/archive/{CLIP_COMMIT}.zip", OUT / f"CLIP-{CLIP_COMMIT}.zip"))
    for name, url in {
        "CLIP_LICENSE.txt": f"https://raw.githubusercontent.com/ultralytics/CLIP/{CLIP_COMMIT}/LICENSE",
        "CLIP_pyproject.toml": f"https://raw.githubusercontent.com/ultralytics/CLIP/{CLIP_COMMIT}/pyproject.toml",
        "MOBILECLIP_LICENSE_MODELS.txt": f"https://raw.githubusercontent.com/apple/ml-mobileclip/{APPLE_COMMIT}/LICENSE_MODELS",
        "MOBILECLIP_LICENSE_CODE.txt": f"https://raw.githubusercontent.com/apple/ml-mobileclip/{APPLE_COMMIT}/LICENSE",
        "ULTRALYTICS_LICENSE.txt": "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.194/LICENSE",
    }.items():
        sources.append(acquire(url, OUT / name))
    receipt = {"release_API": api, "release": "v8.4.0", "assets": sources,
               "tokenizer_commit": CLIP_COMMIT, "mobileclip_upstream_license_commit": APPLE_COMMIT,
               "use_scope": "MobileCLIP模型Research定义排除product development，本项目不得仅改称PC研究而使用；只下载归档，未加载或编码。PF另行核查。",
               "MobileCLIP_usage_allowed_for_this_project": False,
               "MobileCLIP_loaded_or_encoded": False,
               "new_image_forwards": 0, "training_steps": 0}
    (OUT / "sources.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
