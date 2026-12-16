"""仅下载明确的公开资源，保存来源与校验；不拉取整套数据。"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/evidence"


def fetch(url, relative, limit_mb=256):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # curl 使用系统证书与显式超时，失败文件不进入模型清单。
    proc = subprocess.run([
        "curl.exe", "-L", "--fail", "--retry", "2", "--connect-timeout", "15",
        "--max-time", "180", "--max-filesize", str(limit_mb * 1024**2),
        "-o", str(path), url,
    ], capture_output=True, text=True)
    record = {"url": url, "path": relative, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "seconds": time.time() - started, "returncode": proc.returncode,
              "stderr": proc.stderr[-3000:]}
    if proc.returncode == 0:
        record.update(bytes=path.stat().st_size,
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with (EVIDENCE / "downloads.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(relative, proc.returncode, record.get("bytes"), flush=True)
    if proc.returncode:
        raise RuntimeError(record)
    return path


def listing(prefix, delimiter="/"):
    from urllib.parse import urlencode
    url = "https://storage.googleapis.com/storage/v1/b/gresearch/o?" + urlencode({
        "prefix": prefix, "delimiter": delimiter, "maxResults": 1000})
    name = prefix.replace("/", "_")
    path = fetch(url, f"results/evidence/gcs_{name}.json", 10)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    fetch("https://raw.githubusercontent.com/google-research-datasets/sanpo_dataset/main/README.md",
          "results/evidence/SANPO_README.md", 1)
    fetch("https://raw.githubusercontent.com/google-research-datasets/sanpo_dataset/main/sanpo_dataset/segmentation.py",
          "results/evidence/SANPO_segmentation.py", 1)
