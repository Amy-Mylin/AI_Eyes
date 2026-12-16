"""整理C最终快审快照；保留首次准备证据，不前向感知模型或构建优化器。"""
import ast
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

from training_gate_v1 import ROOT, read, save, sha
from development_pilot_contract_v1 import body_hash
from roi_weighted_contract_v1 import CFG, OUT, validate_contract, FIXED_ROIS
from compare_roi_weighted_development_v1 import baseline_reference


def main():
    target = OUT / "preparation_review_checks.json"
    if target.exists() or (OUT / "stage_C").exists():
        raise RuntimeError("已有快审快照或C执行目录，禁止覆盖")
    initial = read(OUT / "preparation_checks.json")
    contract, admission = read(CFG / "contract.json"), read(CFG / "admission.json")
    if not initial["passed"] or validate_contract(contract, admission):
        raise RuntimeError("C合同或首次准备检查不通过")
    # 损失/权图及其上游依赖仍是实际合成检查时的字节，避免用新源码回填旧执行。
    unchanged = ["roi_weighted_loss_v1.py", "roi_weighted_maps_v1.py", "semantic10_metrics_v1.py",
                 "annotation_pilot_v1.py", "loss.py", "head.py", "tasks.py", "train.py"]
    for record in initial["sources"]:
        if Path(record["path"]).name in unchanged and sha(ROOT / record["path"]) != record["sha256"]:
            raise RuntimeError("已检查损失/权图/上游依赖发生变化，需要新执行证据")
    b_ast = ast.parse((ROOT / "app/development_pilot_v1.py").read_text(encoding="utf-8"))
    c_ast = ast.parse((ROOT / "app/roi_weighted_development_v1.py").read_text(encoding="utf-8"))
    invariants = {}
    for name in ("restore", "train_mode", "assert_bn", "state_hash", "save_checkpoint"):
        a = next(n for n in ast.walk(b_ast) if isinstance(n, ast.FunctionDef) and n.name == name)
        b = next(n for n in ast.walk(c_ast) if isinstance(n, ast.FunctionDef) and n.name == name)
        equal = ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
        invariants[name + "_AST_identical_to_B"] = equal
        if not equal:
            raise RuntimeError("应保持的B函数改变:" + name)
    baseline = baseline_reference()
    save(OUT / "B_last20_reference.json", baseline)
    # 实测未授权execute被拒绝，且拒绝前未导入Torch、未建立执行锁。
    probe = """import json,runpy,sys
sys.path.insert(0,'app')
sys.argv=['app/roi_weighted_development_v1.py','execute']
try:
    runpy.run_path('app/roi_weighted_development_v1.py',run_name='__main__')
except RuntimeError as exc:
    print(json.dumps({'expected_denial':str(exc),'torch_imported':'torch' in sys.modules},ensure_ascii=False))
    raise SystemExit(23 if 'torch' not in sys.modules else 24)
raise SystemExit(25)
"""
    command = [sys.executable, "-c", probe]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                             timeout=60, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    (OUT / "unauthorized_execute_stdout.log").write_text(process.stdout, encoding="utf-8")
    (OUT / "unauthorized_execute_stderr.log").write_text(process.stderr, encoding="utf-8")
    if process.returncode != 23 or (OUT / "stage_C").exists():
        raise RuntimeError("C未授权执行门未按预期阻断")
    save(OUT / "unauthorized_execution_check.json", {"passed": True, "returncode": process.returncode,
        "command": command, "torch_imported": False, "stage_C_created": False, "optimizer_steps": 0})
    protected = read(ROOT / "results/development_pilot_B_export_v1/protected_before.json")
    changed = [path for path, digest in protected.items() if sha(ROOT / path) != digest]
    if changed:
        raise RuntimeError("B历史或旧默认/r2文件改变:" + repr(changed))
    sources = []
    source_paths = [ROOT / r["path"] for r in initial["sources"]]
    source_paths += [Path(__file__), ROOT / "app/compare_roi_weighted_development_v1.py"]
    for path in source_paths:
        snap = OUT / "review_sources" / (path.parent.name + "_" + path.stem + "_" + sha(path)[:16] + path.suffix)
        snap.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, snap)
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "snapshot": str(snap.relative_to(ROOT))})
    checks = copy.deepcopy(initial)
    checks.update(sources=sources, revision="final_review_v1", initial_checks_sha256=sha(OUT / "preparation_checks.json"),
        protected_B_and_legacy_file_count=len(protected), protected_B_and_legacy_files_unchanged=True,
        unauthorized_execute_rejected_before_torch_import=True, invariants=invariants,
        B_reference_sha256=sha(OUT / "B_last20_reference.json"),
        source_revision_note="保留首次检查；损失/权图及其上游字节未变；执行器完善排版、末轮完整对照和快审摘要绑定",
        command=sys.argv)
    save(target, checks)
    roi_lines = "\n".join(f"| {sid}/{FIXED_ROIS[sid]} | {r['target_pixels']:,} | {r['exact_class_recall']:.4%} | {r['as_ground']:.4%} |"
                          for sid, r in baseline["fixed_ROIs"].items())
    class_lines = "\n".join(f"- {name}：历史mIoU union>0类={group['miou_included_ids']}；同GT支持类={group['fixed_GT_supported_ids']}。"
                            for name, group in baseline["groups"].items())
    text = f"""# C ROI加权独立开发试验：准备快审

状态：准备完成，等待主控/Astra快审及明确C执行授权。没有加载感知权重、没有模型前向、没有构建优化器、没有新增训练步。实际未授权execute拒绝测试通过，拒绝前未导入Torch、未创建stage_C。

## 预注册与唯一训练变化

合同正文SHA：{body_hash(contract)}。最终快审清单SHA：{sha(target)}。

同B的26张train、2张已见开发holdout、0张独立test；同原始官方19类初始化并重新建立十类输出，运行时须核初始state={contract['expected_initial_state_sha256']}，不得从A/B/8步恢复。seed20261101、FP32、batch1、AdamW1e-4/wd0.01常数、BN运行缓冲冻结且仿射可训练、长边960/stride32完整视野、无AMP/EMA/增强/类别权重/重采样，20轮520步硬上限。C只保存并比较last_epoch20，不按seen2选模，不按结果改变权重/seed/轮数。

唯一训练变化：批准train ROI内、最终owner属于region_ids、GT属于expected_class_ids且GT非0/255的像素并集权重4，其他有效像素1、ignore0；包含所有risk_type，不按B预测筛选，不给X22自然地面另加ROI。4是训练启发式，不代表物理危险等级。主/aux CE均为sum(w*CE)/sum(w)，aux系数0.4和Dice直接复用未改上游。C加权训练loss不与B loss计算百分比改善。

## 真实权图与合成检查

原图目标4,999,994 / 有效52,916,576（约9.45%）；B输入目标1,167,330 / 有效12,529,695（约9.32%），与预注册总数完全一致。权图使用相同cv2.INTER_NEAREST、round、stride32和padding；所有target映射后仍在GT非0/255上，权值只为0/1/4，sum(w)=valid+3*target，pad权0。逐图/逐ROI审计见weight_map_audit.json；实际映射GT/权图NPZ与数据/批准原字节快照见frozen_inputs/manifest.json及weight_maps。

六组纯合成检查通过：独立手算非均匀主/aux CE；全1对照上游main/aux/total与梯度（总loss浮点误差4.77e-7，主/aux梯度最大误差0）；ignore叶张量梯度0及all-ignore loss/梯度全0；Dice逐值不变；holes/背景/后写同类最终owner遮挡/ROI并集去重；GT/权图最近邻对齐与pad0。此处没有感知模型forward。

首次准备证据preparation_checks.json保留。最终执行审阅以preparation_review_checks.json及review_sources为准，损失/权图及其上游仍是实际合成测试时的相同字节。恢复、BN冻结、state hash、保存严格重载函数与B的AST一致；其他执行源码/上游loss/tasks/head/trainer均快照。初始state的C实际重建值要等放行后才核，当前不冒充已验证。

## 固定B末轮对照基线

| 固定ROI | GT目标像素 | B exact recall | B as-ground |
| --- | ---: | ---: | ---: |
{roi_lines}

最终同时报告以上逐目标exact recall/as-ground及五ROI等权均值，并保留campus/public/seen2的全部10x10未加权CM、ground P/R、class5 FP、道路1/台阶3/路沿4/自然地面2和所有十类。GT分母须相同。

{class_lines}

历史mIoU原样保留，C还列自身union>0参与类；额外派生同GT支持类的固定集合平均只是辅助，不能隐藏GT缺失类的FP。B_last20_reference.json是新目录中的只读派生基线，未重写B历史报告/曲线/失败图。

B严重失败继续明确：seen2道路→ground80.72%、台阶→ground45.67%、台阶召回11.23%；类4/人6未预测；C03扶手、C05/C17椅腿、C14脚部误作ground；public train自然地面2 TP=0/378298。无论C收益或退化，完成后自动生成B_vs_C_last20.json全量对照。

## 本次原路径恢复

首次data_gate_initial_missing_source_paths.json保留8张公开原始图路径缺失的真实失败。现图位于data/tupian/images，8份SHA均等于B admission.binding.source，未换照片；旧data/xiamen_extra/images仅补入相同字节兼容副本，保留tupian组织、不移动/删除文件，见source_path_recovery.json。重新真实数据准入通过。旧批准canonical、mask、权重、历史结果及其快照未改。

## 执行边界与复现

只读审计：`.venv/Scripts/python.exe app/roi_weighted_development_v1.py audit`。
授权后入口：`.venv/Scripts/python.exe app/roi_weighted_development_v1.py execute`。

当前不能运行训练。主控/Astra需先审阅合同、最终源码/快照和以上证据，再生成独立C授权事件并绑定合同正文及preparation_review_checks.json的SHA（字段preparation_checks_sha256）；仅授权字段可更新，正文不得变。授权事件必须purpose=roi_weighted_development、allowed_stages=[C]、stage_limits={{C:520}}、main_and_astra_reviewed=true及明确source。不得复用B授权。

旧锁保留，C执行锁独占创建，OOM/非有限/空GT/坏ID/步数越界/BN或来源漂移/重载不一致均停止，不自动降级或重试。当前进度/报告不作为每epoch漂移源；实际数据、批准、来源、权重、合同和代码严格绑定。B与旧默认/r2共{len(protected)}份保护文件SHA未变化。没有板端运行、没有最终随身盒/眼镜集成或通行安全结论。
"""
    (OUT / "C准备快审.md").write_text(text, encoding="utf-8")
    print(json.dumps({"prepared_for_review": True, "contract_body_sha256": body_hash(contract),
        "review_checks_sha256": sha(target), "optimizer_steps": 0,
        "protected_files_unchanged": True, "unauthorized_execute_denied": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
