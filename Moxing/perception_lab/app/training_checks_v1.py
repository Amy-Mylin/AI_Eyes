"""安全复现准入或合成损失合同；仅向新结果文件写入，不启动真实训练。"""
import argparse
import json
from pathlib import Path

from training_gate_v1 import ROOT, CONFIG, read, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["gate", "loss"])
    parser.add_argument("--purpose", choices=["smoke_debug", "formal_train"], default="smoke_debug")
    parser.add_argument("--out", required=True, help="results下尚不存在的JSON文件")
    args = parser.parse_args()
    target = (ROOT / args.out).resolve()
    if not target.is_relative_to((ROOT / "results").resolve()) or target.suffix != ".json" or target.exists():
        raise ValueError("输出必须是results内尚不存在的JSON，避免覆盖历史证据")
    if args.check == "gate":
        value = audit(ROOT, read(CONFIG), args.purpose)
        code = 2 if value["blocked"] else 0
    else:
        from semantic10_probe_v1 import loss_contract
        value = loss_contract()
        code = 0 if value["all_pass"] else 1
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"check": args.check, "output": str(target), "real_training_started": False,
                      "optimizer_steps": 0, "exit_code": code}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
