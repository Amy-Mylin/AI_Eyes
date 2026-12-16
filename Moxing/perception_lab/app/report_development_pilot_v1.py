"""只读取A/B已保存结果，生成开发诊断报告和失败示意；不再推理或训练。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageOps
from annotation_pilot_v1 import font

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/development_pilot_v1"
REVIEW=OUT/"review"


def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def percent(value):return "null" if value is None else f"{value*100:.2f}%"


def failures(frozen,seen):
    records=[];folder=REVIEW/"failures";folder.mkdir(parents=True,exist_ok=True)
    for sid in ("X01","X14"):
        item=next(x for x in frozen["items"] if x["id"]==sid)
        image=Image.open(ROOT/item["files"]["image"]["path"]).convert("RGB")
        truth=np.asarray(Image.open(ROOT/item["files"]["mask"]["path"])).copy()
        predpath=OUT/"stage_B/diagnostics/epoch_20/seen_dev_holdout"/(sid+".png")
        pred=np.asarray(Image.open(predpath)).copy()
        metric=next(x for x in seen["samples"] if x["id"]==sid)
        assert sha(predpath)==metric["mask_png_sha256"] and truth.shape==pred.shape
        valid=truth!=255
        if sid=="X01":
            error=valid&(truth==1)&(pred==0);other=np.zeros_like(error)
            title="X01：红色=道路1误分地面0（语义像素错误）"
        else:
            error=valid&(truth==3)&(pred==0);other=valid&(truth!=3)&(pred==3)
            title="X14：红色=台阶→地面；紫色=非台阶→台阶"
        raw=np.asarray(image).copy().astype(np.float32);marked=raw.copy()
        marked[error]=raw[error]*.4+np.array([255,40,30])*.6
        marked[other]=raw[other]*.4+np.array([210,30,220])*.6
        overlay=Image.fromarray(np.clip(marked,0,255).astype(np.uint8))
        sheet=Image.new("RGB",(1240,850),"white");draw=ImageDraw.Draw(sheet)
        draw.text((12,8),title,font=font(19),fill="black")
        draw.text((12,38),"仅已保存开发预测与有效人工标签；不是碰撞事件、距离或可通行结论",font=font(16),fill="black")
        for k,part in enumerate((image,overlay)):
            part=ImageOps.contain(part,(610,770));sheet.paste(part,(k*620+(610-part.width)//2,76+(770-part.height)//2))
        target=folder/(sid+"_last_epoch20_errors.png");sheet.save(target)
        records.append({"id":sid,"path":str(target.relative_to(ROOT)),"sha256":sha(target),"source_prediction_sha256":sha(predpath),
            "source_gt_sha256":item["files"]["mask"]["sha256"],"red_error_pixels":int(error.sum()),"purple_error_pixels":int(other.sum()),
            "generated_from_saved_files_only":True,"model_forward_calls":0})
    return records


def main():
    REVIEW.mkdir(parents=True,exist_ok=True)
    a=read(OUT/"stage_A/result.json");b=read(OUT/"stage_B/result.json")
    assert a["completed"] and a["engineering_pass"] and a["optimizer_steps"]==52
    assert b["completed"] and b["engineering_pass"] and b["optimizer_steps"]==520
    assert a["initial_state_sha256"]==b["initial_state_sha256"]
    for checkpoint in (a["last_checkpoint"],b["last_checkpoint"],b["best_seen_dev"]["checkpoint"]):
        assert sha(ROOT/checkpoint["path"])==checkpoint["sha256"]
    seen=read(OUT/"stage_B/diagnostics/epoch_20/seen_dev_holdout/metrics.json")
    initial=read(OUT/"stage_B/diagnostics/epoch_00/seen_dev_holdout/metrics.json")
    train=read(OUT/"stage_B/diagnostics/epoch_20/train_development_diagnostic/metrics.json")
    groups={**train["groups"],**seen["groups"]}
    frozen=read(OUT/"frozen_inputs/manifest.json")
    error_artifacts=failures(frozen,seen)
    grads=[]
    for line in (OUT/"stage_B/steps.jsonl").read_text(encoding="utf-8").splitlines():grads.append(json.loads(line)["gradient_l2"])
    params=read(OUT/"stage_B/parameter_changes.json")
    assert len(grads)==520 and min(grads)>0
    with (REVIEW/"B_epochs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        keys=("epoch","optimizer_steps","train_loss_mean_per_image","train_ce_per_valid_pixel","train_valid_pixel_denominator","seen_dev_miou")
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows({k:e[k] for k in keys} for e in b["epochs"])
    primary=read(ROOT/"results/campus_annotation_review_v1/human_review_primary14_20261102.json")
    assert all(sha(ROOT/p)==v for p,v in primary["protected_before_sha256"].items())
    summary={"purpose":"development_pilot","completed_stages":{"A":52,"B":520},"B_weight_training_steps":520,
        "old_8_step_history_unchanged":True,"approved_campus_labels":18,"observation_pending":2,"not_drafted":26,
        "data":{"train_campus":18,"train_public":8,"seen_dev_holdout":2,"independent_final_test":0},
        "engineering_pass":True,"quality_accepted_for_walking":False,"deployment_accepted":False,"independent_generalization_validated":False,
        "initial_state_equal_A_B":True,"initial_state_sha256":b["initial_state_sha256"],"source_pretrained_sha256":b["source_pretrained_sha256"],
        "B_seen_dev_initial_miou":initial["aggregate"]["miou"],"B_seen_dev_last_miou":seen["aggregate"]["miou"],
        "B_best_seen_dev_epoch":b["best_seen_dev"]["epoch"],"B_best_seen_dev_miou":b["best_seen_dev"]["miou"],
        "primary_weight":b["last_checkpoint"],"best_seen_dev_weight":b["best_seen_dev"]["checkpoint"],"groups":groups,
        "B_gradient_l2_minmax":[min(grads),max(grads)],"B_changed_parameter_tensors":b["changed_parameter_tensors"],
        "B_changed_buffer_tensors":b["changed_buffer_tensors"],"B_max_abs_parameter_delta":max(x["max_abs_change"] for x in params),
        "B_elapsed_seconds":b["elapsed_seconds"],"B_peak_gpu_allocated_bytes":b["peak_gpu_allocated_bytes"],"B_peak_gpu_reserved_bytes":b["peak_gpu_reserved_bytes"],
        "B_oom_or_other_training_failure":False,"B_fallback_executed":False,"B_epoch20_is_primary":True,
        "failure_artifacts":error_artifacts,"report_generation_model_forward_calls":0,"report_generation_training_steps":0,
        "new_model_export_executed":False,"default_runtime_changed":False,"new_board_test_executed":False,
        "untested":["新独立泛化/最终测试","完整人/动态人","纸箱细命名","新明亮教室路线/S弯/路外连通","空间距离/净宽/避障","训练后导出/新CPU/盒端整机"]}
    save(REVIEW/"summary.json",summary)
    table="\n".join(f'| {name} | {g["image_count"]} | {g["valid_pixels"]} | {percent(g["miou"])} | {percent(g["ground0"]["precision"])} | {percent(g["ground0"]["recall"])} | {percent(g["road1_as_ground"]["rate"])} | {percent(g["classes"][3]["as_ground_rate"])} | {percent(g["risk_as_ground"]["rate"])} |'
                    for name,g in groups.items())
    epoch_table="\n".join(f'|{e["epoch"]}|{e["optimizer_steps"]}|{e["train_loss_mean_per_image"]:.6f}|{e["train_ce_per_valid_pixel"]:.6f}|{percent(e["seen_dev_miou"])}|' for e in b["epochs"])
    text=f"""# 有限开发小试A/B实际结果

工程训练/保存通路通过，**行走感知质量尚未通过，暂不能部署为可用模型**。B最后开发留出虽有mIoU={percent(seen['aggregate']['miou'])}，但道路→地面={percent(groups['seen_dev_holdout']['road1_as_ground']['rate'])}、台阶→地面={percent(groups['seen_dev_holdout']['classes'][3]['as_ground_rate'])}，关键错误仍严重。只有2张已反复看过的开发留出，不能称独立泛化或全项目准确率。

## 数据与实际执行

训练26＝校园已审18＋公开8；原X01/X14为seen开发留出2，finaltest0。校园同C栋同日全部在train，不拆出伪独立集合。C08/C09按精确帧光照策略排除主训，仍pending观察；26未精标原件保留。18校园标注批准只说明标签接受，不说明模型/空间/部署通过，static5合并不能证明已区分并命名椅子纸箱。

A执行2epoch/52更新；B独立从官方19类n重建10类，20epoch/520更新，不续A或旧8步。A/B初始state相同={a['initial_state_sha256']==b['initial_state_sha256']}，SHA={b['initial_state_sha256']}；360同形state逐项迁移，4分类输出项重置。A/B不是分辨率收益对照。

固定seed20261101、batch1 FP32、AdamW lr1e-4/wd.01 constant，无accum/AMP/EMA/增强/额外类权重，BN统计/num_batches冻结、affine可训练。A完整画面fit640×480；B每图长边960、stride32补边。校园H×W原1920×1080→有效960×540→tensor960×544；公开图按本身比例，未强挤统一横竖画幅。RGB114、mask nearest+255，所有变换及实际tensor尺寸存steps.jsonl。OOM策略为停记，不回退裁切或精度。

B损失/梯度全520步有限正，梯度L2范围{min(grads):.8f}～{max(grads):.8f}；参数改变{b['changed_parameter_tensors']}个tensor，buffer改变{b['changed_buffer_tensors']}，最大绝对delta={summary['B_max_abs_parameter_delta']:.10g}。A为184参数变化/0buffer，strict重载已过后才放B。B best与last均strict重载全部state及两图输出逐值一致，输出maxabs=0。没有训练异常/OOM或回退，所有20轮固定完成，没有因短期指标涨跌改早停/seed/轮数。

## 分组开发诊断（末轮）

| 组 | 图数 | 有效GT像素 | mIoU | ground0精确率 | ground0召回 | road1→0 | stairs3→0 | 风险3/4/5/6/7/8→0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

训练组高分不代表泛化。道路1/路沿4/车辆7靠公开少数图，路沿训练原mask仅18,222像素；校园6仅C14部分足部。完整per-class GT/pred support/TP/FP/FN/union/IoU/null和CM、ground P/R、风险ROI final owner分母在各metrics.json。ROI数不是实例数，instance_count/miss_rate均null。

seen留出第20轮class2：GT=0、pred=0、union=0，因此recall和IoU均null（若有FP则union>0、IoU应0）。mIoU只平均union>0类，参与ID={groups['seen_dev_holdout']['miou_included_ids']}；不能把缺类null写成全类高分。

关键实际错误：seen留出道路GT450664像素中363774误作ground0（80.72%）；台阶GT103692中47354误作ground0（45.67%），台阶精确召回仅11.23%，预测台阶precision约7.46%。公开训练自然地面2的GT378298像素TP0，说明训练内也有未学好类别。误差示意仅用已保存预测生成：[X01道路错误](failures/X01_last_epoch20_errors.png)、[X14台阶错误](failures/X14_last_epoch20_errors.png)，不是碰撞事件或真实通行标签。

## 初末、best与权重

B初态seen2 mIoU={percent(initial['aggregate']['miou'])}，last_epoch20={percent(seen['aggregate']['miou'])}；best_seen_dev按两图合并mIoU严格最大、相等取早轮，实际选epoch{b['best_seen_dev']['epoch']}，同末轮。best只据seen2，不称泛化最佳，也不隐藏末轮结果。

主权重：[last_epoch20.pt](../../../models/development_pilot_v1/stage_B/last_epoch20.pt)，SHA256={b['last_checkpoint']['sha256']}。

辅助best：[best_seen_dev.pt](../../../models/development_pilot_v1/stage_B/best_seen_dev.pt)，SHA256={b['best_seen_dev']['checkpoint']['sha256']}。二者独立归档，以各自文件SHA核验；不自动替换旧19类/默认运行器或旧r2包。

| epoch | 累计step | 同26图平均train loss | 有效像素CE | seen2合并mIoU |
| --- | --- | --- | --- | --- |
{epoch_table}

每轮同26图各一次，shuffle=seed+epoch。训练CE有效像素分母每轮12,529,695；Dice为逐图/类平均，不冒充可加性像素loss。没有拿首末不同图片的loss宣称收敛。B每轮2seen留出，epoch1/10/20另做全部train26开发诊断，校园/公开/留出分开。

## 资源、证据与停点

A整个阶段约{a['elapsed_seconds']:.3f}s；B约{b['elapsed_seconds']:.3f}s，B峰GPU allocated={b['peak_gpu_allocated_bytes']/2**20:.2f}MiB/reserved={b['peak_gpu_reserved_bytes']/2**20:.2f}MiB。包括构建/训练/诊断/保存重载等，不是目标盒或FPS/P95基准。这里是Torch GPU分配/保留峰值；CPU进程峰RSS与整机总内存未采样，不能拿该数代替总资源或盒端内存。

真实授权、合同正文/数据fingerprint、冻结PNG/mask/canonical/schema/批准/来源与原权重在frozen_inputs；各stage的sources、contract_at_execution/admission_at_execution/execution_authorization、result/steps/epochs/progress/parameter_changes保存当时版本。B授权只变3个metadata字段，body保持；A冻结文件未回填。源官方权重与结束时源代码/输入保护均通过。旧8步锁/合同/run/权重、旧r2包和默认模型保持。

本轮实际新更新A52＋B520，但B权重只训练520步，不能把A算作续训。本轮已停，不继续训练，不做训练后导出/新CPU/板端测试，等待主控复核这些开发结果。未测项目见summary.json，不将工程通路通过写成模型已可用于行走或5类命名通过。
"""
    (REVIEW/"开发小试实际结果.md").write_text(text,encoding="utf-8")
    for stage in ("A","B"):
        folder=OUT/("stage_"+stage)
        save(folder/"artifact_manifest.json",[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for p in folder.rglob("*") if p.is_file() and p.name!="artifact_manifest.json"])
    save(REVIEW/"artifact_manifest.json",[{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for p in REVIEW.rglob("*") if p.is_file() and p.name!="artifact_manifest.json"])
    print(json.dumps({"A_steps":52,"B_steps":520,"B_best_epoch":b['best_seen_dev']['epoch'],"seen_last_miou":seen['aggregate']['miou'],
        "road_as_ground":groups['seen_dev_holdout']['road1_as_ground']['rate'],"stairs_as_ground":groups['seen_dev_holdout']['classes'][3]['as_ground_rate'],"quality_accepted":False,"new_model_calls":0},ensure_ascii=False))


if __name__=="__main__":main()
