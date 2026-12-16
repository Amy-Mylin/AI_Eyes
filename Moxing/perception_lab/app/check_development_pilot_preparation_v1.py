"""开发合同边界及真实数据负例；没有执行授权，不构造模型或更新参数。"""
import copy
import json
import tempfile
from collections import Counter
from pathlib import Path

from training_gate_v1 import ROOT,read,save,sha,audit
from development_pilot_contract_v1 import errors,body_hash

CFG=ROOT/"configs/development_pilot_v1"
OUT=ROOT/"results/development_pilot_v1/preparation"


def main():
    config=read(CFG/"admission.json");contract=read(CFG/"contract.json")
    actual=audit(ROOT,config,purpose="development_pilot")
    assert Counter(x["code"] for x in actual["blockers"])=={"development_execution_authorization_pending":1}
    tests=[{"case":"actual_data_checks_pass_execution_stays_blocked","pass":actual["blocked"],"blockers":actual["blockers"]}]
    # 完整合同正例的执行记录仅在临时目录；没有写入真实授权或调用runner。
    with tempfile.TemporaryDirectory(prefix="development_contract_fixture_") as temp:
        temp=Path(temp);test_contract=copy.deepcopy(contract)
        proof={"event":"explicit_training_execution_authorization","purpose":"development_pilot","source":"SYNTHETIC CONTRACT PARSER TEST ONLY",
            "contract_body_sha256":body_hash(test_contract),"allowed_stages":["A","B"],"stage_B_requires_A_engineering_pass":True,"stage_limits":{"A":52,"B":520}}
        save(temp/"fixture.json",proof)
        test_contract.update(authorization_status="authorized_to_execute",training_execution_authorization={"path":"fixture.json","sha256":sha(temp/"fixture.json")})
        tests.append({"case":"complete_contract_parser_positive_temporary_only","pass":not errors(test_contract,temp,config)})
        mutations=[("A_epoch_over_limit",lambda c:c["stage_A"].update(epochs=3)),
            ("B_step_over_limit",lambda c:c["stage_B"].update(max_optimizer_steps=521)),
            ("B_cannot_resume_A",lambda c:c["stage_B"].update(initialization="resume_A")),
            ("AMP_forbidden",lambda c:c.update(amp=True)),("seed_not_changed_to_fit_results",lambda c:c.update(seed=20261102)),
            ("geometry_augmentation_forbidden",lambda c:c["augmentations"].update(fliplr=.5)),
            ("no_fake_test",lambda c:c.update(final_test=["C01"])),("constant_LR_only",lambda c:c.update(lr_schedule="cosine"))]
        for name,mutate in mutations:
            changed=copy.deepcopy(test_contract);mutate(changed)
            codes=errors(changed,temp,config)
            tests.append({"case":name,"pass":bool(codes),"codes":sorted(set(x["code"] for x in codes))})
        fake_label=copy.deepcopy(proof);fake_label["event"]="explicit_user_approval";save(temp/"label.json",fake_label)
        changed=copy.deepcopy(test_contract);changed["training_execution_authorization"]={"path":"label.json","sha256":sha(temp/"label.json")}
        tests.append({"case":"label_approval_is_not_training_execution_authorization","pass":any(x["code"]=="development_execution_authorization_invalid" for x in errors(changed,temp,config))})
        pidnet=next(x for x in read(ROOT/"models/manifest.json")["models"] if "PIDNet" in x["file"])
        other=copy.deepcopy(config);other["initialization"].update(path=pidnet["file"],sha256=pidnet["sha256"])
        bad_source=errors(test_contract,temp,other)
        tests.append({"case":"registered_PIDNet_cannot_replace_fixed_YOLO_source","pass":any(x["code"]=="development_contract_invalid" and x["detail"]["field"]=="initialization.path" for x in bad_source)})
        unseen=copy.deepcopy(test_contract);unseen["development_holdout_seen"]=False
        tests.append({"case":"seen_holdout_cannot_be_relabelled_unseen","pass":any(x["code"]=="development_contract_invalid" and x["detail"]["field"]=="development_holdout_seen" for x in errors(unseen,temp,config))})
    manifest=read(ROOT/"data/campus_annotation_batch2_v1/manifest.json")
    for sid in ("C08","C09"):
        raw=next(x for x in manifest["items"] if x["id"]==sid)
        item={"id":sid,"candidate_id":raw["candidate_id"],"split":"train","image":raw["working_image"],"source":raw["source"],
            "annotation":f"data/campus_annotation_batch2_v1/annotations/{sid}.json","mask":f"data/campus_annotation_batch2_v1/masks/{sid}.png",
            "schema":"data/campus_annotation_batch2_v1/label_schema_draft.json","provenance":"configs/development_pilot_v1/source_groups.json",
            "approval_record":"results/campus_annotation_review_v1/human_review_primary14_20261102.json",
            "approval_record_sha256":sha(ROOT/"results/campus_annotation_review_v1/human_review_primary14_20261102.json")}
        item["binding"]={k:sha(ROOT/item[k]) for k in ("image","source","annotation","mask","schema","provenance")}
        changed=copy.deepcopy(config);changed["items"].append(item)
        result=audit(ROOT,changed,purpose="development_pilot")
        tests.append({"case":sid+"_cannot_join_primary_development_train","pass":result["blocked"] and any(x["code"]=="lighting_policy_primary_training_excluded" for x in result["blockers"])})
    changed=copy.deepcopy(config);next(x for x in changed["items"] if x["id"]=="C03")["split"]="val"
    result=audit(ROOT,changed,purpose="development_pilot")
    tests.append({"case":"same_campus_day_not_split_into_validation","pass":result["blocked"] and any(x["code"]=="cross_split_leakage" for x in result["blockers"])})
    aggregate={}
    for group in ("campus_train","public_train","seen_dev_holdout"):
        items=[x for x in actual["items"] if (x["id"].startswith("C") if group=="campus_train" else x["id"].startswith("X") and x["split"]==("train" if group=="public_train" else "val"))]
        pixels=Counter();support=Counter();total=valid=0
        for item in items:
            counts={int(k):v for k,v in item["pixels_by_id"].items()};pixels.update(counts);support.update({k:1 for k,v in counts.items() if k!=255 and v>0})
            total+=item["total_pixels"];valid+=item["valid_pixels"]
        aggregate[group]={"images":len(items),"total_pixels":total,"valid_pixels":valid,"ignore_pixels":total-valid,
            "class_pixels":{str(k):pixels[k] for k in range(10)},"class_image_support":{str(k):support[k] for k in range(10)}}
    primary=read(ROOT/"results/campus_annotation_review_v1/human_review_primary14_20261102.json")
    assert all(sha(ROOT/p)==v for p,v in primary["protected_before_sha256"].items())
    result={"all_pass":all(x["pass"] for x in tests),"tests":tests,"groups":aggregate,"data_checks_pass":True,
        "actual_execution_blocked":True,"actual_blocker_codes":[x["code"] for x in actual["blockers"]],"source_contract_body_sha256":body_hash(contract),
        "actual_training_authorization_created":False,"temporary_contract_fixture_removed":True,"optimizer_steps":0,"model_forward_calls":0,
        "protected_historical_files_unchanged":True,"scope":"26训练+seen开发留出2；不是独立泛化，不改static5命名能力边界"}
    save(OUT/"preparation_checks.json",result);save(OUT/"class_coverage_by_group.json",aggregate)
    lines=["# 有限开发小试准备审计","",f"数据候选26train（校园18＋公开8），原X01/X14 seen开发留出2，final test0。数据/人审/来源闭包/光照/本地用途许可记录检查通过。实际执行仍blocked：{result['actual_blocker_codes']}。没有构造模型、没有更新参数。", "",
        f"合同正文SHA256：{body_hash(contract)}；当前所有{len(tests)}项针对性检查通过={result['all_pass']}。正授权解析仅临时fixture，不是真实执行授权。", "",
        "A固定2轮52更新、640×480全幅fit；B从原官方19类n独立重建10类头，20轮520更新，每图长边960＋stride32补边。seed20261101，batch1 FP32，AdamW lr1e-4/wd.01 constant，无AMP/EMA/accum/增强/额外类权重；BN统计冻结、affine可训练。OOM或异常停止，无静默回退。A/B不是分辨率收益对照。", "",
        "执行入口：`.venv/Scripts/python.exe app/development_pilot_v1.py audit`只读审计；execute仍须真实、正文hash绑定的主控执行放行。旧8步脚本/锁/合同/权重不动。", "",
        "每类像素/图支持数、valid/ignore原始分母见class_coverage_by_group.json。训练集全10类有像素；1/4/7主要靠公开少数图，校园6仅部分足部，不代表完整/动态人。seen留出缺2，recall=null，有FP时IoU=0。", "",
        "所有校园仍同C栋同日开发组，全18在train；不将同日帧随机拆入留出，不把seen2改称独立test。纸箱/完整人/明亮教室路线/S弯路外连接/独立来源缺口仍存在。static5合并不意味着会命名椅子纸箱。", "",
        "本地许可记录沿原公开作者/原页/CC版本及用户自采项目用途，初始化沿官方权重AGPL-3.0；未声明产品分发许可通过。实际训练授权另等本次合同审核后的明确指令。资源实时快照见resources.json；实际语义源码与已有loss合同摘要核对见semantic_source_unchanged.json，未重跑已通过算子/模型测试。"]
    (OUT/"开发小试准备审计.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"all_pass":result["all_pass"],"tests":len(tests),"train":26,"seen_holdout":2,"blocker_codes":result["actual_blocker_codes"]},ensure_ascii=False))


if __name__=="__main__":main()
