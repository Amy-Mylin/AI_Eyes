"""通过已授权的USB连接复制指定日期相机视频；不删除或修改手机原件。"""

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADB = Path("D:/IDE/adb/platform-tools/adb.exe")
DEST = ROOT / "data/xiamen_capture_incoming/phone_originals_20261101"
OUT = ROOT / "results/phone_import_20261101"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    args = parser.parse_args()

    def shell(command, timeout=90):
        proc = subprocess.run([str(ADB), "-s", args.serial, "shell", command],
                              capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        if proc.returncode:
            raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
        return proc.stdout.strip()

    market = shell("getprop ro.product.marketname")
    if market != "Redmi Note 12T Pro":
        raise ValueError("设备身份与本次用户手机不一致")
    records = []
    for line in shell("stat -c '%n|%s|%Y' /sdcard/DCIM/Camera/VID_20261101_*.mp4").splitlines():
        source, size, modified = line.split("|")
        name = source.rsplit("/", 1)[-1]
        if not re.fullmatch(r"VID_20261101_\d{6}\.mp4", name) or not source.startswith("/sdcard/DCIM/Camera/"):
            raise ValueError("非本次相机视频，停止导入")
        records.append({"source_path": source, "name": name, "source_bytes": int(size), "source_mtime_unix": int(modified)})
    if not records or len(records) > 30:
        raise ValueError("当日文件数量不符合本次已查看范围")
    target_root = DEST.resolve()
    if not target_root.is_relative_to((ROOT / "data/xiamen_capture_incoming").resolve()):
        raise ValueError("目标目录不在接收目录内")
    required = sum(r["source_bytes"] for r in records)
    if shutil.disk_usage(ROOT).free < required * 1.1 + 100 * 1024**2:
        raise RuntimeError("接收盘可用空间不足")
    DEST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = {"started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
              "device_market_name": market, "source_folder": "/sdcard/DCIM/Camera",
              "scope": "用户要求传入项目的当日10段录像，含前批原片和新拍视频；只复制，不删除手机原件",
              "destination": str(DEST), "source_file_count": len(records), "source_total_bytes": required,
              "source_date_note": "文件名日期及文件时间来自手机记录，不作为已核验场地/批次划分",
              "records": [], "complete": False}
    save(OUT / "transfer_manifest.json", ledger)
    print(json.dumps({"stage": "copy_start", "files": len(records), "total_bytes": required}), flush=True)
    for record in sorted(records, key=lambda x: x["name"]):
        source = record["source_path"]
        destination = DEST / record["name"]
        temp = destination.with_suffix(".mp4.part")
        expected_hash = shell("sha256sum " + shlex.quote(source)).split()[0]
        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError("手机摘要格式不正确")
        if destination.exists():
            if sha256(destination) != expected_hash:
                raise FileExistsError(f"目标已有不同文件，不覆盖：{destination}")
            status = "already_present_identical"
        else:
            if temp.exists():
                raise FileExistsError(f"已有未完成副本，请检查：{temp}")
            proc = subprocess.run([str(ADB), "-s", args.serial, "pull", "-a", source, str(temp)],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            (OUT / f"{destination.stem}_copy.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            if proc.returncode:
                raise RuntimeError(f"传输失败：{record['name']}")
            if temp.stat().st_size != record["source_bytes"] or sha256(temp) != expected_hash:
                raise RuntimeError(f"副本长度或SHA256不一致：{record['name']}")
            temp.rename(destination)
            status = "copied_and_sha256_verified"
        source_after = shell("stat -c '%s|%Y' " + shlex.quote(source)).split("|")
        if [int(x) for x in source_after] != [record["source_bytes"], record["source_mtime_unix"]]:
            raise RuntimeError("源文件在复制期间发生变化")
        record.update(destination=destination.relative_to(ROOT).as_posix(), sha256=expected_hash,
                      local_bytes=destination.stat().st_size, status=status, source_stat_unchanged=True)
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            probe = subprocess.run([ffprobe, "-v", "error", "-show_entries",
                "format=duration,size:stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames:stream_tags=creation_time:format_tags=creation_time",
                "-of", "json", str(destination)], capture_output=True, text=True, encoding="utf-8", timeout=40)
            record["container_probe_returncode"] = probe.returncode
            record["container_metadata"] = json.loads(probe.stdout) if probe.returncode == 0 else {"error": probe.stderr}
        ledger["records"].append(record)
        save(OUT / "transfer_manifest.json", ledger)
        print(json.dumps({"copied": len(ledger["records"]), "of": len(records), "file": record["name"],
                          "bytes": record["source_bytes"], "phone_and_pc_sha256_match": True}), flush=True)
    ledger["complete"] = len(ledger["records"]) == len(records)
    ledger["finished_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    save(OUT / "transfer_manifest.json", ledger)
    print(json.dumps({"complete": ledger["complete"], "files": len(records), "total_bytes": required,
                      "originals_deleted": 0, "destination": str(DEST)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
