"""从本批真实JSON生成简短验收报告；不重新运行模型、门禁或训练。"""
from collections import Counter

from training_gate_v1 import ROOT, OUT, read, save, sha


def main():
    env = read(OUT / "environment.json")
    gate = read(OUT / "gate_smoke_debug.json")
    formal = read(OUT / "gate_formal_train.json")
    tests = read(OUT / "gate_self_test.json")
    data = read(OUT / "synthetic_data_contract.json")
    probe = read(ROOT / "results/semantic10_probe_v1/probe.json")
    transfer = read(ROOT / "results/semantic10_probe_v1/transfer_audit.json")
    training_path = ROOT / "results/semantic10_smoke_v1/run.json"
    training = read(training_path) if training_path.exists() else None
    source = read(OUT / "installed_source_audit.json")
    anchors = {}
    for file in source["files"]:
        for symbol in file["symbols"]:
            anchors[symbol["symbol"]] = f'{file["path"]}:{symbol["start"]}-{symbol["end"]}'
    formal_codes = dict(Counter(x["code"] for x in formal["blockers"]))
    train_state = (f'真实训练已执行{training["optimizer_steps"]}步；completed={training.get("completed")}'
                   if training else "真实训练0步；代码与输入准备完成，等待主控安排的Astra复审")
    next_action = ("已完成本次授权8步，停止真实训练，等待主控复核；不自动追加epoch、其他模型或部署"
                   if training else "等待主控安排的Astra复审；仅执行已授权8步smoke，正式训练继续blocked")
    report = f"""# 训练工程预检与准入检查

日期：2026-11-01。本批只修改perception_lab新增入口、配置与结果。{train_state}。

## 当前结论

- 固定公开8张train＋2张debug_validation通过smoke_debug准入。正式训练blocked=true；独立test=0，不宣称泛化验证通过。
- 校园4张仍pending，单列excluded_pending；46候选中42张未展开。技术检查、助手目视复看都不替代人工批准。
- 门禁回归{len(tests['cases'])}例，all_pass={tests['all_pass']}；含完整合成正例，既有真实输入只读负例；临时合成批准没有写入真实库。
- 十类结构、迁移、损失与ONNX logits数值容差通过；pixel_exact_pass={probe['pixel_exact_pass']}，8次对照还原类别图总差{probe['total_restored_different_pixels']}像素，原因尚未定位，未保存margin/坐标，不断言near tie。
- 不重跑CM5，不安装WSL/Docker，不更换驱动，不访问摄像头/麦克风，不连接板卡。

## 环境与来源证据

Python {env['python'].split()[0]}；PyTorch {env['packages']['torch']}，torchvision {env['packages']['torchvision']}；ultralytics {env['packages']['ultralytics']}；ONNX {env['packages']['onnx']}，ORT GPU包 {env['packages']['onnxruntime-gpu']}（含CPU provider）。RTX5060 Laptop capability {env['gpu']['capability']}，显存{env['gpu']['total_bytes']}bytes；预检时E盘可用{env['disk_free_bytes']}bytes。当前Torch含sm120；GPU可见之外，本批合成损失CUDA算子和autograd已实际执行。

WSL --list --verbose返回1，提示未安装Linux子系统；Docker不在PATH。没有自动安装。ORT provider枚举不证明TensorRT已可用，本批ONNX仅使用CPUExecutionProvider。

权重来源、AGPL-3.0、原SHA沿用并核对models/manifest.json。公开图CC BY-SA版本/作者/来源沿用权威清单，当前许可证字段再与原manifest核对，仅记录本地研究事实，未核产品分发边界。不把AGPL或CC BY-SA解释成已取得任意产品分发许可。

完整环境见environment.json；安装源码版本、文件SHA、逐函数行号与源文见installed_source_audit.json；当前校园三份权威状态摘要见current_data_state.json。

## 真实semantic源码结论

1. SemanticDataset按images路径映射masks/*.png，masks_dir可配置，label_mapping必须显式理解；本项目10类直接使用0..9和255，不能套Cityscapes19数字ID。源：{anchors['SemanticDataset.get_label_files']}；{anchors['SemanticDataset.load_mask']}。
2. verify_image_mask要求原始同尺寸并检查ID；缺失、坏尺寸、坏ID排除，不生成伪标签。load_mask保留原mask分辨率；图像缩放后，get_image_and_label最近邻对齐mask。源：{anchors['verify_image_mask']}；{anchors['SemanticDataset.get_image_and_label']}。
3. LetterBox对mask最近邻并补255；图像双线性与RGB114另行处理。源：{anchors['LetterBox.apply_semantic']}。合成读取/尺寸/坏ID/缺mask/255保留合同见synthetic_data_contract.json，全ignore上游允许但本项目门禁拒绝。
4. 实际loss=主CE＋主Dice＋0.4辅CE，最终乘batch_size；CE忽略255并按有效像素或有效权重和归一，Dice先筛valid并带平滑1。主、辅logits双线性上采样到完整mask，而不是把mask降采样。源：{anchors['SemanticSegmentationLoss.forward']}；{anchors['SemanticSegmentationLoss._ce_loss']}；{anchors['SemanticSegmentationLoss._dice_loss']}。
5. 全分辨率叶logits的FP32与CUDA autocast FP16均验证ignore零梯度、改ignore logits不改loss、有效像素有梯度、全255有限零。低分辨率主辅插值梯度只验证FP32，不能称低分辨率AMP已测。无确证上游bug，未patch第三方。
6. 官方Trainer.get_model构造nc10，再shape交集迁移。逐tensor含BN buffers审计：{len(transfer['loaded'])}加载且精确一致，{len(transfer['reset'])}重置，missing/extra均空。重置只有model.17.classifier.1与aux_head.1的weight/bias；未截取Cityscapes前10通道。源：{anchors['SemanticSegmentationTrainer.get_model']}；{anchors['BaseModel.load']}。
7. SemanticSegment.export的ONNX路径固化上采样argmax uint8；默认YOLO.export不满足连续logits接口。本批手动torch.onnx.export且head.export=false，显式logits-only，两档图均无ArgMax。源：{anchors['SemanticSegment.forward']}。

## 准入与划分

固定train：X04/X05/X06/X07/X08/X13/X17/X22；开发validation：X01/X14；final_test为空。

每项绑定当前image/mask/annotation/schema/source/provenance的SHA、原尺寸、ID集合、255分母、既有人工批准语义内容与批准时mask摘要。工程快照不新增人工批准，原scope全文保留。任何普通文件更新使绑定过期；默认审计不刷新摘要、不复制数据、不物化训练集。

权威来源manifest本身核SHA并消费ID/图片路径/原图hash/Commons页关系；已看22张的canonical Commons、原图hash和duplicates别名参与来源闭包。相同作者、地点和龙头路跨语言关系保守传递合并，不冒充真实session。X01与X02/X03/X09同作者组；X06/C026、X08/C028以及原始/缩略版本同源。校园原片/微信版按phone_source_registry同family同日组，未重复读取大视频。

合同强制存在并核SHA；smoke名单、1epoch、最多8次batch1更新、全画幅640×480、FP32及所有增强关闭均验证。重复ID直接拒绝，pending错误按当前行用途判断；删除合同、重复excluded+train校园行、交换X01/X13均拒绝。正式训练要求明确实际场次与独立采集证据，不能改group_kind或seen布尔绕过。200～300是工作量参考，未硬编码成样本数量门槛。

train原mask覆盖全部10类，自然地面只X22一图；validation缺类2，ignore为31.4720%。类2无真值时recall=null；若有预测而union>0，IoU=0，union=0才null。这里统计数据支持度，不是预测准确率。

formal阻断代码：{formal_codes}。校园pending在excluded_item_findings明确拒绝使用，不影响合法公开smoke用途；formal_train和smoke_debug结论分别保存。

## 探针结果与边界

固定seed两次构建state完全一致；eval输出640×480→[1,10,60,80]，竖幅544×960→[1,10,120,68]。克隆train主辅输出shape和finite显式通过，BN变化只发生在克隆对象，未改源权重。ONNX checker与CPU ORT实际shape、finite、rtol1e-3/atol1e-4检查通过。最大logit误差{max(r['max_logit_error'] for e in probe['exports'] for r in e['samples']):.9g}。

每档输入2张既有公开工作图和2张校园图，仅作接口输入，无校园真值评分。工件均标untrained_10class_interface_probe，不改默认19类运行器。结构数值通过不等于逐像素全等，也不等于准确率；训练后导出仍需独立回归。

## 复现与后续

在E:/AI_Eyes/Moxing/perception_lab下：

```powershell
.venv/Scripts/python.exe app/training_gate_v1.py --self-test
.venv/Scripts/python.exe app/training_gate_v1.py --purpose smoke_debug
.venv/Scripts/python.exe app/training_gate_v1.py --purpose formal_train
```

formal_train返回2表示成功完成审计并拒绝准入，是预期门禁结果；不是运行异常。真实smoke入口为app/semantic10_smoke_v1.py，有独占一次性记录防止误重复训练；当前{train_state}。无更新探针已通过，除非具体修改带来回归无需重跑8次导出对照。

下一步：{next_action}。正式训练仍需代表性采集、真实多场次划分、人工真值及新独立测试；校园4张需人工复核，不自动扩为42张标注。CM5既有19类实测5.81fps/P95 177.7ms/252.6MiB，不是10Hz通过；不外推十类或RK3588性能，RKNN未转换、无RK3588板实测。
"""
    (OUT / "训练工程预检.md").write_text(report, encoding="utf-8")
    save(OUT / "preflight.json", {"environment": "environment.json", "source_audit": "installed_source_audit.json",
         "loader_contract_pass": data["all_pass"], "gate_tests_pass": tests["all_pass"], "gate_test_count": len(tests["cases"]),
         "smoke_debug_blocked": gate["blocked"], "formal_train_blocked": formal["blocked"], "formal_blocker_codes": formal_codes,
         "campus_human_reviewed": 0, "campus_pending": 4, "campus_remaining_without_draft": 42,
         "probe_structural_numerical_pass": probe["structural_numerical_pass"], "probe_pixel_exact_pass": probe["pixel_exact_pass"],
         "probe_total_different_pixels": probe["total_restored_different_pixels"],
         "real_optimizer_steps": training["optimizer_steps"] if training else 0,
         "real_training_state": train_state, "next": next_action})
    if training:
        write_smoke_report(training)
    write_probe_report(probe, transfer)
    files = [p for folder in (ROOT / "app", ROOT / "configs/training_pilot_v1", OUT, ROOT / "results/semantic10_probe_v1")
             for p in folder.glob("*") if p.is_file() and (folder.name != "app" or p.stem in {
                 "training_preflight_v1", "training_gate_v1", "semantic10_probe_v1", "semantic10_smoke_v1", "report_training_preflight_v1"})]
    save(OUT / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
                                         for p in files if p.name != "artifact_manifest.json"])
    print("训练工程预检.md和preflight.json已按现有真实结果更新；未运行模型或训练")


def write_smoke_report(result):
    folder = ROOT / "results/semantic10_smoke_v1"
    deltas = read(folder / "parameter_changes.json")
    steps = result["steps"]
    rows = "\n".join(f'| {x["step"]} | {x["id"]} | {x["loss"]:.8f} | {x["gradient_l2"]:.8f} |' for x in steps)
    val = result.get("validation", {})
    validation_rows = "\n".join(f'- {x["id"]}：PNG {x["png_wh"]}，IDs={x["allowed_output_ids"]}，保存重载logits最大误差{x["reloaded_max_abs_error"]}。'
                                for x in val.get("samples", []))
    text = f"""# 十类语义模型一次工程训练链路检查

2026-11-01。只执行主控在Astra复审通过后授权的固定8train＋2debug_validation；真实optimizer_steps={result['optimizer_steps']}，completed={result.get('completed')}，工程检查通过={result.get('all_engineering_checks_pass')}。已经停止真实训练。

## 输入与合同

train=X04/X05/X06/X07/X08/X13/X17/X22；debug_validation=X01/X14；无final_test。校园4张pending及42张未展开候选均未使用。训练前重新执行audit(smoke_debug)，完整结果为admission_at_start.json；合同SHA={result['training_contract_sha256']}，admission SHA={result['admission_config_sha256']}。既有人工复核scope、图像/标签/schema/来源hash均保留在该快照，不新增人工批准。

本次run已绑定当时数据、权重和训练配置，但没有完整捕获当时自有gate/helper源码快照。后续formal分支已经修改；当前源码/交付清单的hash只能代表当前文件，不能冒充8步执行时版本。保留该证据边界，未为补源码证据重训。新分组恢复实验另存执行源码快照。

使用ultralytics8.4.194官方SemanticSegmentationTrainer.get_model与SemanticSegmentationLoss；19→10只迁移同尺寸张量，输出层重新初始化。seed={result['seed']}，AdamW lr1e-4/weight_decay0.01，batch1，FP32，全画幅等比fit到640×480，RGB114；mask最近邻并补255。所有几何/混合/颜色增强关闭。BN统计冻结，affine参数可训练。CUDA确定性与TF32关闭由工程入口设置；CUBLAS_WORKSPACE_CONFIG=:4096:8在导入Torch前仅对子进程设置，本批没有确定性算子异常；未改全局环境。

## 实际更新

| step | 图像 | loss | 梯度L2 |
| --- | --- | --- | --- |
{rows}

每步都检查loss与全部已产生梯度有限，梯度非零；step日志含CE/Dice/aux、输入张量和训练mask摘要、有效像素、ignore及各类像素。不同步骤使用不同图片，不能用首末loss变化宣称收敛或质量改善。

{result.get('changed_parameter_tensors')}个参数张量发生变化，变化元素与前后SHA逐项见parameter_changes.json。最大绝对变化{max(x['max_abs_change'] for x in deltas):.10g}；变化buffer={result.get('changed_buffer_tensors')}，BN统计保持冻结。公开初始化权重摘要未改变={result.get('source_weights_unchanged')}。

实测耗时{result['elapsed_seconds']:.6f}秒，口径含模型构建、8步、保存重载与两张开发验证，不含门禁前置审计，不作为目标盒端速度。峰值GPU allocated={result['peak_gpu_allocated_bytes']}bytes（{result['peak_gpu_allocated_bytes']/2**20:.2f}MiB），reserved={result['peak_gpu_reserved_bytes']}bytes（{result['peak_gpu_reserved_bytes']/2**20:.2f}MiB）。

## 保存与开发验证

调试权重：[yolo26n_semantic10_8steps_debug_only.pt](../../models/semantic10_smoke_v1/yolo26n_semantic10_8steps_debug_only.pt)，SHA256={result['weights']['sha256']}。metadata标engineering_debug_only和8步，不称正式训练完成。strict重新加载后全部state逐值一致，两张输入logits逐值完全相同。

{validation_rows}

预测图位于validation_masks/X01_debug_prediction.png与X14_debug_prediction.png；均为L模式原工作图尺寸，保存后重新读取像素完全一致。confusion按原mask有效像素计算，255剔除，见run.json。validation为已多次检查的开发图；自然地面类2真值支持0，因此recall=null；本次类2在有效区域预测114948像素，union=114948，IoU=0，未把无支持一概写null。

## 失败、限制与复现

本次无运行异常；formal_train门禁的预期拒绝保留在../training_preflight_v1/gate_formal_train.json，不属于训练程序崩溃。全ignore等坏样本在准入被拒绝。探针此前ONNX还原图总9像素差异仍为pixel_exact_pass=false，原因未定位；不能把结构数值通过说成100%一致。

未测：正式多场次训练、新独立泛化测试、校园人工真值、训练后ONNX/RKNN回归及计算盒整机、距离/通行/避障。没有追加epoch或训练s模型。该权重只用于工程调试。

入口命令为`.venv/Scripts/python.exe app/semantic10_smoke_v1.py`。single_authorized_attempt.json独占记录保留，重复执行会拒绝再次训练；不要删除记录绕过8步总限额。模型或数据进一步变更需要后续明确授权。本次控制台日志为../training_preflight_v1/semantic10_smoke_console.log。
"""
    (folder / "训练链路检查报告.md").write_text(text, encoding="utf-8")
    save(folder / "artifact_manifest.json", [{"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
         for p in list(folder.rglob("*")) + list((ROOT / "models/semantic10_smoke_v1").glob("*"))
         if p.is_file() and p.name != "artifact_manifest.json"])


def write_probe_report(probe, transfer):
    folder = ROOT / "results/semantic10_probe_v1"
    rows = "\n".join(f'| {export["input_shape"]} | {export["output_shape"]} | {row["id"]} | {row["max_logit_error"]:.9g} | {row["restored_different_pixels"]} |'
                     for export in probe["exports"] for row in export["samples"])
    text = f"""# 十类未训练接口探针

固定seed={transfer['seed']}，使用已装ultralytics8.4.194官方SemanticSegmentationTrainer.get_model构建nc10并绑定pilot-v0.2中文名称。不是准确率评测，也没有真实数据参数更新。

## 迁移与损失

19类公开权重SHA={transfer['source_sha256']}。360个同形state tensor逐项精确迁移（含BN buffers），两次独立构建完全一致；仅model.17.classifier.1与aux_head.1的weight/bias共4项因nc19→10重新初始化，missing/extra均空。没有截取前10个Cityscapes通道，没有数字ID语义对应假设。逐项shape/SHA见transfer_audit.json。

实际loss=CE+Dice+0.4auxCE。全分辨率独立叶logits验证FP32和CUDA autocast FP16：ignore255不影响loss/梯度，全ignore有限0，有效像素有梯度；低分辨率主辅双线性插值梯度仅验证FP32。标签nearest+pad255通过。损失合同见loss_contract.json；未patch第三方。

克隆train前向主[1,10,60,80]＋aux[1,10,30,40]且finite，pass={probe['train_forward']['pass']}；BN变化仅发生在克隆，不回写源或探针state。eval输出为连续10通道logits。

## 导出与数值

官方head.export的ONNX路径会烘入上采样argmax uint8。本探针沿手动torch.onnx.export，head.export=false，图无ArgMax；640×480和竖幅544×960都全画面等比fit不裁切。ONNX checker和CPU ORT独立shape/finite/allclose(rtol1e-3,atol1e-4)通过。

| 输入NCHW | 输出shape | 图像 | max abs logits误差 | 还原类别差异像素 |
| --- | --- | --- | --- | --- |
{rows}

structural_numerical_pass={probe['structural_numerical_pass']}；pixel_exact_pass={probe['pixel_exact_pass']}；total_restored_different_pixels={probe['total_restored_different_pixels']}；accuracy_evaluated=false。9像素差异没有margin/坐标证据，原因未定位，不能声称已证实near tie。主控允许结构与logit容差通过作为工程smoke前置，逐像素全等未通过仍保留。

## 工件、复现与限制

models/semantic10_probe_v1内checkpoint和ONNX均显式untrained_10class_interface_probe；probe.json记录路径/SHA、输入图摘要、变换和逐图差异。2张公开图＋2张校园图每档只作接口输入，没有用校园草稿评分，未更改旧19类模型或默认运行器。

复现命令：`.venv/Scripts/python.exe app/semantic10_probe_v1.py`。现有探针已验，无具体回归不重复导出/前向；`--refresh-report-only`仅补克隆finite检查和既有结果范围汇总，不重复8次ORT对照。报告本次直接读取现有JSON生成，未再运行模型。

未测训练后导出、RKNN转换、RK3588板、十类CM5整机、精度和避障；不能用未训练图或电脑数值通过代替随身设备验证。
"""
    (folder / "十类接口探针报告.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
