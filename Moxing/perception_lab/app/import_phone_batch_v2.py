"""复制明确选定的手机相机原片，并核对手机/电脑摘要；手机文件只读。"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from import_phone_originals_v1 import sha256

ROOT = Path(__file__).resolve().parents[1]
ADB = Path("D:/IDE/adb/platform-tools/adb.exe")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--destination", type=Path, help="可选接收子目录，仍限定在本工程incoming内")
    parser.add_argument("--batch-fact", default="拍摄场地与完整批次待用户确认；文件日期不能证明分组")
    args = parser.parse_args()
    datetime.strptime(args.date, "%Y%m%d")
    if not re.fullmatch(r"\d{8}", args.date) or len(set(args.files)) != len(args.files):
        raise ValueError("日期或文件集合不符")
    if not all(re.fullmatch(r"VID_" + args.date + r"_\d{6}\.mp4", name) for name in args.files):
        raise ValueError("只能复制明确选定日期的相机视频")

    def shell(command):
        p = subprocess.run([str(ADB), "-s", args.serial, "shell", command],
                           capture_output=True, text=True, encoding="utf-8", timeout=180)
        if p.returncode:
            raise RuntimeError(p.stderr.strip() or p.stdout.strip())
        return p.stdout.strip()

    market = shell("getprop ro.product.marketname")
    if market != "Redmi Note 12T Pro":
        raise ValueError("手机身份与本次设备不一致")
    dest = (ROOT / args.destination).resolve() if args.destination else (ROOT / "data/xiamen_capture_incoming" / f"phone_originals_{args.date}").resolve()
    assert dest.is_relative_to((ROOT / "data/xiamen_capture_incoming").resolve())
    out = ROOT / "results" / f"phone_import_{args.date}"
    records = []
    for name in sorted(args.files):
        path = "/sdcard/DCIM/Camera/" + name
        size, modified = map(int, shell("stat -c '%s|%Y' " + shlex.quote(path)).split("|"))
        records.append({"name": name, "source_path": path, "source_bytes": size, "source_mtime_unix": modified})
    total = sum(r["source_bytes"] for r in records)
    if shutil.disk_usage(ROOT).free < total * 1.1 + 200 * 1024**2:
        raise RuntimeError("接收盘空间不足")
    dest.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "transfer_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("requested_files") != sorted(args.files):
            raise FileExistsError("已有不同传输集合，不覆盖")
    ledger = {"started_at_UTC": datetime.now(timezone.utc).isoformat(), "device_market_name": market,
              "source_date": args.date, "requested_files": sorted(args.files),
              "destination": dest.relative_to(ROOT).as_posix(), "source_file_count": len(records),
              "source_total_bytes": total, "complete": False, "records": [],
              "user_batch_fact": args.batch_fact,
              "split": "intake_only_unassigned", "phone_files_deleted": 0}
    save(manifest_path, ledger)
    print(json.dumps({"stage": "copy_start", "files": len(records), "bytes": total}), flush=True)
    for i, record in enumerate(records, 1):
        target = dest / record["name"]
        temporary = target.with_suffix(".mp4.part")
        expected = shell("sha256sum " + shlex.quote(record["source_path"])).split()[0]
        assert re.fullmatch(r"[0-9a-f]{64}", expected)
        if target.exists():
            if target.stat().st_size != record["source_bytes"] or sha256(target) != expected:
                raise FileExistsError("已有不同原片副本，不覆盖")
            status = "already_present_identical"
        else:
            if temporary.exists():
                raise FileExistsError("存在未完成副本，须核查后恢复")
            p = subprocess.run([str(ADB), "-s", args.serial, "pull", "-a", record["source_path"], str(temporary)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            (out / f"{target.stem}_copy.log").write_text(p.stdout + p.stderr, encoding="utf-8")
            if p.returncode or temporary.stat().st_size != record["source_bytes"] or sha256(temporary) != expected:
                raise RuntimeError("复制失败或手机/电脑摘要不一致：" + record["name"])
            temporary.rename(target)
            status = "copied_and_sha256_verified"
        after = list(map(int, shell("stat -c '%s|%Y' " + shlex.quote(record["source_path"])).split("|")))
        if after != [record["source_bytes"], record["source_mtime_unix"]]:
            raise RuntimeError("复制期间手机源文件变化")
        record.update(destination=target.relative_to(ROOT).as_posix(), sha256=expected,
                      local_bytes=target.stat().st_size, source_stat_unchanged=True, status=status)
        probe = subprocess.run([shutil.which("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(target)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        record["container_probe_returncode"] = probe.returncode
        record["container_metadata"] = json.loads(probe.stdout) if probe.returncode == 0 else {"error": probe.stderr}
        ledger["records"].append(record)
        save(manifest_path, ledger)
        print(json.dumps({"copied": i, "of": len(records), "file": record["name"], "phone_pc_sha256_match": True}), flush=True)
    ledger.update(complete=True, finished_at_UTC=datetime.now(timezone.utc).isoformat())
    save(manifest_path, ledger)
    print(json.dumps({"complete": True, "files": len(records), "bytes": total, "originals_deleted": 0}), flush=True)


if __name__ == "__main__":
    main()
