"""仅派生已完成六进程结果与结论；保留原执行源码快照，不重新推理。"""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ort_startup_probe_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    path = OUT / "comparison.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    a, b = result["summary"]["EXHAUSTIVE"], result["summary"]["HEURISTIC"]
    model_a, model_b = statistics.median(a["first_model_ms"]), statistics.median(b["first_model_ms"])
    saved_a, saved_b = statistics.median(a["first_saved_mask_parent_ms"]), statistics.median(b["first_saved_mask_parent_ms"])
    decision = {"decision": "keep_default", "legacy_root_cause": "unresolved",
                "reason": ["旧76秒级异常未复现，不能宣称根治", "仅3+3进程且首进程导入/session更慢，存在顺序与缓存混杂",
                           "第二交替对HEURISTIC首model反而更慢，无稳定明显策略收益", "单图数值一致不代替完整FP16质量回归"],
                "first_model_median_ms": {"EXHAUSTIVE": model_a, "HEURISTIC": model_b},
                "first_model_median_improvement_fraction": 1 - model_b / model_a,
                "first_saved_mask_parent_median_ms": {"EXHAUSTIVE": saved_a, "HEURISTIC": saved_b},
                "first_saved_mask_parent_median_improvement_fraction": 1 - saved_b / saved_a,
                "legacy_630ms_copy_anomaly": "unresolved", "cpu_partitions_profiled": False,
                "new_runs_or_profiles": 0, "default_changed": False}
    snapshot = OUT / "sources" / (Path(__file__).stem + "_" + sha(Path(__file__))[:16] + ".py")
    snapshot.write_bytes(Path(__file__).read_bytes())
    result.update(decision=decision["decision"], legacy_root_cause=decision["legacy_root_cause"], reason=decision["reason"],
                  derived_decision_details=decision,
                  report_postprocessing={"path": str(Path(__file__)), "sha256": sha(Path(__file__)), "snapshot": str(snapshot),
                     "scope": "六进程完成后的纯派生报告；不是当时执行脚本，不更改原source快照或子进程结果"})
    save(path, result)
    save(OUT / "decision.json", decision)
    report_path = OUT / "ORT启动分段对照报告.md"
    text = report_path.read_text(encoding="utf-8")
    old = "旧76秒级首model异常本批复现=False。若未复现，只能记“旧异常未复现，未证根治”；若策略表现稳定不同，也只能归当前硬件、版本、模型、首图和执行计划策略，不把单因果扩大到其他情况。torch.cudnn.benchmark不直接控制ORT。"
    new = (f"结论为keep_default，legacy_root_cause=unresolved：旧76秒级异常未复现，未证明根治。"
           f"EXHAUSTIVE/HEURISTIC首model中位分别{model_a:.3f}/{model_b:.3f}ms，差约{(1-model_b/model_a)*100:.2f}%；"
           f"父进程至首保存mask中位分别{saved_a:.3f}/{saved_b:.3f}ms，差约{(1-saved_b/saved_a)*100:.2f}%。"
           "第二对HEURISTIC反而更慢；首个EXHAUSTIVE的Torch导入与session更长，存在顺序/缓存混杂。"
           "3+3没有形成稳定明显收益，停止追加run/profile，保留默认策略。torch.cudnn.benchmark不直接控制ORT。")
    text = text.replace(old, new)
    text = text.replace("是否采用建议需结合逐次结果和数值差异，本批不擅自更改默认策略。", "具体建议：本批不采用HEURISTIC替换默认；已保存可供以后有明确复现条件时调查的分段证据，不继续无界试验。")
    text += ("\n六份低分辨率logits及最终mask在固定单图上位级一致，不是完整质量或全GPU算子证明。"
             "CUDA EP启用和disable_fallback只证明未整会话回退；未profile，因此不声称无CPU partition。"
             "本段由report_ort_startup_v1.py在执行结束后派生，原执行脚本/helper/config快照和子进程结果保留。\n")
    report_path.write_text(text, encoding="utf-8")
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in OUT.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"])
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()
