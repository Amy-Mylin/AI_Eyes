"""仅新训C：释放主分类器前卷积，与已存五图B逐项对应；不重训B。"""

import copy
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from parent5_fit_probe_v1 import continuous, IDS
from diagnose_e13_newrows_logits_v1 import describe
from e13_preserved_development_v1 import ROOT, HEAD, BACK, read, save, sha, summarize
from semantic13_smoke_v1 import pair

CFG = ROOT / "configs/head_local_adapt_probe_v1"
OUT = ROOT / "results/head_local_adapt_probe_v1"
OLD = ROOT / "results/parent5_fit_probe_v1"
CONV = "model.17.classifier.0.conv.weight"
ALLOWED = [5, 10, 11, 12]


def main():
    assert not CFG.exists() and not OUT.exists(), "本轮已准备/运行，不能覆盖或重开"
    old_contract_path = ROOT / "configs/parent5_fit_probe_v1/contract.json"
    previous = read(old_contract_path)
    previous_result = read(OLD / "result.json")
    B = read(OLD / "B/result.json")
    B_metrics = read(OLD / "B/metrics.json")
    B_steps = [json.loads(x) for x in (OLD / "B/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert previous_result["completed"] and B["completed"] and B["optimizer_steps"] == 100 and B["real_image_forwards"] == 106
    assert previous_result["contract_sha256"] == sha(old_contract_path)
    assert previous["train_ids"] == IDS and previous["arms"]["B"] == ALLOWED
    assert previous["seed"] == 20261101 and previous["epochs_per_arm"] == 20
    assert previous["lr"] == 1e-4 and previous["allowed_rows_decoupled_decay"] == .01
    assert previous["initialization_checkpoint"]["sha256"] == "80b60ed295b6194eb9518045586b7a49a5e4152bc65e765cb0cea30bc3647528"
    assert B_metrics["summary"]["paper_GT"] == 223664 and B_metrics["summary"]["GT5_10_negative"] == 833239
    assert len(B_steps) == 100 and all(x["phase"] == "allowed_output_rows" for x in B_steps)
    for epoch in range(1, 21):
        ids = IDS.copy()
        random.Random(previous["seed"] + epoch).shuffle(ids)
        assert [x["id"] for x in B_steps if x["epoch"] == epoch] == ids
    bound = [old_contract_path, OLD / "result.json", OLD / "B/result.json", OLD / "B/metrics.json", OLD / "B/steps.jsonl",
             OLD / "B/final_allowed_rows_delta.pt", OLD / "initial_cache_metrics.json"]
    assert sha(OLD / "B/final_allowed_rows_delta.pt") == B["delta_sha256"]
    for r in B_metrics["rows"]:
        for p, key in [(OLD / "B" / f"{r['id']}.png", "mask_sha256"), (OLD / "B" / f"{r['id']}_raw13.npz", "raw13_sha256")]:
            assert sha(p) == r[key]
            bound.append(p)
    config = {k: copy.deepcopy(previous[k]) for k in ["initialization_checkpoint", "names", "schema_version", "software",
        "loss_source", "class_weights", "class_weight_origin", "class_weight_derivation", "items", "train_ids", "seed",
        "lr", "optimizer", "optimizer_weight_decay", "allowed_rows_decoupled_decay", "batch", "precision", "long_side",
        "stride", "augmentation", "loss", "cache", "input_rows", "original_GT_paper_pixels", "original_valid_GT5_10_pixels", "protected_sources"]}
    config.update(purpose="single_local_feature_adaptation_C_vs_cached_B_fitting_diagnostic", allowed_output_rows=ALLOWED,
        extra_trainable_parameter=CONV, extra_lr=1e-5, extra_AdamW_weight_decay=.01,
        output_parameter_keys=sorted(HEAD), epochs=20, max_optimizer_steps=100, max_real_image_forwards=106,
        wall_time_limit_seconds=600, no_best_or_extension=True, new_E_forwards=0, new_B_forwards=0, new_baseline_forwards=0,
        inherited_history_note="旧B来源合同的E_baseline.new_E_forwards=6只指更早720步实验；本轮E/B/初态新增前向均0",
        E_baseline={"checkpoint": previous["E_baseline"]["checkpoint"], "sha256": previous["E_baseline"]["sha256"]},
        frozen="backbone0～16、aux_head.0、其他语义投影、全部BN仿射/运行统计和buffers；输出禁止行逐值保留",
        changed_condition_only="比旧B仅额外允许主classifier.0.conv.weight以lr1e-5、AdamW wd.01适配；不释放其他层",
        old_B_bindings=[{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in bound],
        source_dependencies=[{"path": f"app/{name}", "sha256": sha(ROOT / "app" / name)} for name in [
            "parent5_fit_probe_v1.py", "diagnose_e13_newrows_logits_v1.py", "semantic13_smoke_v1.py", "e13_preserved_development_v1.py"]],
        runner_sha256=sha(Path(__file__)), independent_test=0, deployment_candidate=False)
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    save(CFG / "contract.json", config)
    digest = sha(CFG / "contract.json")

    def verify():
        assert sha(CFG / "contract.json") == digest and sha(Path(__file__)) == config["runner_sha256"]
        for d in config["old_B_bindings"] + config["source_dependencies"] + [config["initialization_checkpoint"], config["protected_sources"]]:
            assert sha(ROOT / d["path"]) == d["sha256"]
        assert sha(ROOT / config["E_baseline"]["checkpoint"]) == config["E_baseline"]["sha256"]
        assert sha(Path(config["loss_source"]["path"])) == config["loss_source"]["sha256"]
        for item in config["items"]:
            assert all(sha(ROOT / item[key]) == value for key, value in item["binding"].items())

    verify()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics.nn.tasks import BaseModel
    from ultralytics.models.yolo.semantic.train import SemanticSegmentationTrainer
    from ultralytics.utils.loss import SemanticSegmentationLoss
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert {k: metadata.version(k) for k in config["software"]} == config["software"]
    result = {"completed": False, "optimizer_steps": 0, "real_image_forwards": 0, "constructor_dummy_forwards": 0,
        "new_E_forwards": 0, "new_B_forwards": 0, "new_baseline_forwards": 0, "old_B_historical_steps": 100,
        "old_B_historical_real_forwards": 106, "contract_sha256": digest, "default_changed": False, "next_training_started": False}
    save(OUT / "execution_lock.json", {"runner_sha256": config["runner_sha256"], "contract_sha256": digest})
    started = time.perf_counter()
    try:
        init = torch.load(ROOT / config["initialization_checkpoint"]["path"], map_location="cpu", weights_only=False)
        initial = init["state_dict"]
        trainer = object.__new__(SemanticSegmentationTrainer)
        trainer.data = {"nc": 13, "channels": 3, "names": {i: str(i) for i in range(13)}}
        trainer.args = SimpleNamespace(cls_remap=False)
        forward = BaseModel.forward
        def count_dummy(self, x, *args, **kwargs):
            assert x.device.type == "cpu" and tuple(x.shape) == (1, 3, 256, 256) and torch.count_nonzero(x) == 0
            result["constructor_dummy_forwards"] += 1
            return forward(self, x, *args, **kwargs)
        BaseModel.forward = count_dummy
        try:
            model = trainer.get_model(cfg=copy.deepcopy(init["yaml"]), verbose=False)
        finally:
            BaseModel.forward = forward
        model.args = SimpleNamespace(data=config["schema_version"])
        model.model[-1].export = False
        model.names = {int(k): v for k, v in config["names"].items()}
        model.load_state_dict(initial, strict=True)
        assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())
        model.to("cuda").float()
        params = dict(model.named_parameters())
        assert CONV in params and tuple(params[CONV].shape) == (64, 64, 3, 3)
        for key, p in params.items():
            p.requires_grad_(key in HEAD or key == CONV)
        assert {k for k,p in params.items() if p.requires_grad} == HEAD | {CONV}
        allowed = torch.tensor(ALLOWED, device="cuda", dtype=torch.long)
        banned_rows = [i for i in range(13) if i not in ALLOWED]
        banned = torch.tensor(banned_rows, device="cuda", dtype=torch.long)
        heads = [params[k] for k in sorted(HEAD)]
        for p in heads:
            p.register_hook(lambda grad: grad.clone().index_fill_(0, banned, 0))
        model.class_weights = torch.tensor(config["class_weights"], device="cuda", dtype=torch.float32)
        criterion = SemanticSegmentationLoss(model)
        assert torch.equal(criterion.ce.weight, model.class_weights)
        optimizer = torch.optim.AdamW([{"params": heads, "lr": config["lr"], "weight_decay": 0},
            {"params": [params[CONV]], "lr": config["extra_lr"], "weight_decay": config["extra_AdamW_weight_decay"]}])
        rng = {"CPU_RNG_before_training_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
               "CUDA_RNG_before_training_sha256": hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()}
        assert all(value == B[key] for key, value in rng.items())
        result.update(rng)
        checks = []
        def invariant(label):
            state = model.state_dict()
            assert all(torch.equal(v.detach().cpu(), initial[k]) for k,v in state.items() if k not in HEAD and k != CONV)
            assert all(torch.equal(state[k][banned].detach().cpu(), initial[k][banned_rows]) for k in HEAD)
            assert all(p.grad is None for k,p in params.items() if k not in HEAD and k != CONV)
            for p in heads:
                if p in optimizer.state:
                    assert all(torch.count_nonzero(optimizer.state[p][key][banned]) == 0 for key in ["exp_avg", "exp_avg_sq"])
            checks.append({"label": label, "step": result["optimizer_steps"], "outside_whitelist_and_all_buffers_exact": True,
                "output_banned_rows_and_moments_exact": True})
            save(OUT / "invariants.json", checks)
        initial_masks = {r["id"]: np.asarray(Image.open(ROOT / r["mask"])) for r in config["cache"]["references"]}
        for r in config["cache"]["references"]:
            assert sha(ROOT / r["mask"]) == r["mask_sha256"]
        assert sha(ROOT / config["cache"]["old10_raw"]) == config["cache"]["old10_raw_archive_sha256"]
        for item, original in zip(config["items"], config["input_rows"]):
            _, mask, tx = pair(item)
            assert item["id"] == original["id"] and hashlib.sha256(mask.tobytes()).hexdigest() == original["training_mask_sha256"]
            assert tx == original["transform"]
        invariant("initial")
        save(OUT / "preparation.json", {"passed": True, "old_B_not_retrained": True, "source_data_order_loss_and_RNG_match_B": True,
             "only_new_trainable_parameter": CONV, "new_initial_forwards": 0, "GT_paper": 223664, "GT5_10_negative": 833239})
        print("准备通过：旧B合同/GT/顺序/loss/初态/RNG逐项匹配；只额外开放主classifier.0.conv.weight。", flush=True)
        steps = []
        with (OUT / "steps.jsonl").open("x", encoding="utf-8") as stream:
            for epoch in range(1, 21):
                verify()
                model.train()
                for m in model.modules():
                    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                        m.eval()
                ids = IDS.copy()
                random.Random(config["seed"] + epoch).shuffle(ids)
                for sid in ids:
                    assert result["optimizer_steps"] < 100 and time.perf_counter() - started < 600
                    item = next(x for x in config["items"] if x["id"] == sid)
                    array, mask, _ = pair(item)
                    optimizer.zero_grad(set_to_none=True)
                    preds = model(torch.from_numpy(array).to("cuda"))
                    result["real_image_forwards"] += 1
                    loss, parts = criterion(preds, {"semantic_mask": torch.from_numpy(mask.astype(np.int32)[None]).to("cuda")})
                    assert torch.isfinite(loss) and float(loss.detach()) > 0
                    loss.backward()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in heads + [params[CONV]])
                    assert all(torch.count_nonzero(p.grad[banned]) == 0 for p in heads)
                    with torch.no_grad():
                        for p in heads:
                            p.index_copy_(0, allowed, p.index_select(0, allowed) * (1 - config["lr"] * .01))
                    optimizer.step()
                    result["optimizer_steps"] += 1
                    row = {"step": result["optimizer_steps"], "epoch": epoch, "id": sid, "phase": "allowed_output_rows",
                        "training_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(), "valid_input_pixels": int((mask != 255).sum()),
                        "loss": float(loss.detach()), "parts": {k: float(v) for k,v in parts.items()}}
                    old = B_steps[len(steps)]
                    assert all(row[k] == old[k] for k in ["step", "epoch", "id", "phase", "training_mask_sha256", "valid_input_pixels"])
                    steps.append(row)
                    stream.write(json.dumps(row) + "\n")
                    if len(steps) == 1:
                        result["first_step_parts_diff_from_B"] = {k: row["parts"][k] - old["parts"][k] for k in row["parts"]}
                        invariant("first_step")
                    del preds, loss
                stream.flush()
                invariant(f"epoch_{epoch}")
        assert result["optimizer_steps"] == 100
        model.eval()
        rows, pos_all, neg_all = [], [], []
        with np.load(ROOT / config["cache"]["old10_raw"]) as old_raw:
            for item in config["items"]:
                sid = item["id"]
                array, _, tx = pair(item)
                with torch.inference_mode():
                    raw = model(torch.from_numpy(array).to("cuda"))
                result["real_image_forwards"] += 1
                assert raw.dtype == torch.float32 and torch.isfinite(raw).all()
                raw = raw[0].cpu().numpy()
                np.savez_compressed(OUT / f"{sid}_raw13.npz", logits=raw[None])
                full = continuous(raw, tx)
                pred = full.argmax(2).astype(np.uint8)
                Image.fromarray(pred).save(OUT / f"{sid}.png")
                gt = np.asarray(Image.open(ROOT / item["mask"]))
                valid = gt != 255
                cm = np.bincount(13 * gt[valid].astype(np.int64) + pred[valid], minlength=169).reshape(13,13)
                parent = np.zeros((10,10), np.int64)
                for i in range(13):
                    for j in range(13):
                        parent[BACK[i], BACK[j]] += cm[i,j]
                logits = full[:,:, [5,10,11]]
                pos, neg = logits[gt == 11].copy(), logits[np.isin(gt,[5,10])].copy()
                pos_all.append(pos)
                neg_all.append(neg)
                old, new = initial_masks[sid] == 0, pred == 0
                ground = {"E_ground_all": int(old.sum()), "E_ground_retained_all": int((old&new).sum()),
                    "E_ground_valid": int((old&valid).sum()), "E_ground_retained_valid": int((old&new&valid).sum()),
                    "lost_true_ground": int((old&~new&(gt==0)).sum()), "removed_false_ground": int((old&~new&valid&(gt!=0)).sum()),
                    "new_ground_all": int((~old&new).sum()), "new_ground_valid": int((~old&new&valid).sum()),
                    "new_true_ground": int((~old&new&(gt==0)).sum()), "new_false_ground": int((~old&new&valid&(gt!=0)).sum())}
                difference = raw[:10] - old_raw[sid]
                rows.append({"id": sid, "transform": tx, "fine13": summarize(cm), "parent10": summarize(parent),
                    "paper_GT": int(cm[11].sum()), "paper_TP": int(cm[11,11]), "GT5_10_negative": int(np.isin(gt,[5,10]).sum()),
                    "paper_FP_on_GT5_10": int(cm[5,11]+cm[10,11]), "paper_FP_all_valid": int(cm[:,11].sum()-cm[11,11]),
                    "paper_margin": describe(pos), "GT5_10_margin": describe(neg), "ground": ground,
                    "old10_raw_change": {"changed_values": int(np.count_nonzero(difference)), "total_values": int(difference.size),
                        "max_abs_change": float(np.abs(difference).max())},
                    "mask_sha256": sha(OUT/f"{sid}.png"), "raw13_sha256": sha(OUT/f"{sid}_raw13.npz")})
        state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        invariant("final")
        assert not torch.equal(state[CONV], initial[CONV])
        save(OUT / "parameter_changes.json", {"extra_conv": CONV, "extra_conv_changed_values": int(torch.count_nonzero(state[CONV] != initial[CONV])),
            "extra_conv_max_abs_change": float((state[CONV]-initial[CONV]).abs().max()),
            "output_rows": [{"key": k, "row": i, "changed_values": int(torch.count_nonzero(state[k][i]!=initial[k][i]))} for k in sorted(HEAD) for i in range(13)]})
        saved_path = OUT / "C_allowed_state.pt"
        torch.save({"source_initial_sha256": config["initialization_checkpoint"]["sha256"], "contract_sha256": digest,
            "output_rows": ALLOWED, "output_values": {k: state[k][ALLOWED] for k in sorted(HEAD)}, "extra_conv_key": CONV,
            "extra_conv_value": state[CONV], "extra_conv_delta": state[CONV]-initial[CONV], "optimizer_steps": 100,
            "role": "fitting_diagnostic_not_deployment"}, saved_path)
        model.load_state_dict(initial, strict=True)
        saved = torch.load(saved_path, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for k,value in saved["output_values"].items():
                params[k].index_copy_(0, allowed, value.to("cuda"))
            params[CONV].copy_(saved["extra_conv_value"].to("cuda"))
        assert all(torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items())
        array, _, _ = pair(config["items"][0])
        with torch.inference_mode():
            reloaded = model(torch.from_numpy(array).to("cuda"))[0].cpu().numpy()
        result["real_image_forwards"] += 1
        with np.load(OUT / f"{IDS[0]}_raw13.npz") as archive:
            assert np.array_equal(reloaded,archive["logits"][0])
        summary = {"fine13": summarize(sum((np.asarray(r["fine13"]["confusion_matrix"]) for r in rows),start=np.zeros((13,13),np.int64))),
            "parent10": summarize(sum((np.asarray(r["parent10"]["confusion_matrix"]) for r in rows),start=np.zeros((10,10),np.int64))),
            "ground": {k: sum(r["ground"][k] for r in rows) for k in rows[0]["ground"]},
            **{k: sum(r[k] for r in rows) for k in ["paper_GT","paper_TP","GT5_10_negative","paper_FP_on_GT5_10","paper_FP_all_valid"]},
            "paper_margin": describe(np.concatenate(pos_all)), "GT5_10_margin": describe(np.concatenate(neg_all))}
        assert summary["paper_GT"] == 223664 and summary["GT5_10_negative"] == 833239
        summary["ground"]["E_ground_retention_all_fraction"] = summary["ground"]["E_ground_retained_all"] / summary["ground"]["E_ground_all"]
        summary["ground"]["E_ground_retention_valid_fraction"] = summary["ground"]["E_ground_retained_valid"] / summary["ground"]["E_ground_valid"]
        save(OUT / "metrics.json", {"rows": rows,"summary":summary})
        def loss_means(records):
            return {str(epoch): {key: float(np.mean([r["parts"][key] for r in records if r["epoch"] == epoch]))
                for key in ["ce_loss","dice_loss","aux_loss"]} for epoch in range(1,21)}
        loss_comparison = {"B": loss_means(B_steps), "C": loss_means(steps), "scope": "同5图每轮训练时动态参数下的平均；不是固定checkpoint验证损失"}
        save(OUT / "loss_parts.json",loss_comparison)
        for row in rows:
            item = next(x for x in config["items"] if x["id"] == row["id"])
            gt = np.asarray(Image.open(ROOT/item["mask"]))
            pred = np.asarray(Image.open(OUT/f"{row['id']}.png"))
            valid = gt != 255
            recount = np.bincount(13*gt[valid].astype(np.int64)+pred[valid],minlength=169).reshape(13,13)
            assert np.array_equal(recount,row["fine13"]["confusion_matrix"])
        verify()
        assert result["optimizer_steps"] == 100 and result["real_image_forwards"] == 106 and result["constructor_dummy_forwards"] == 1
        assert time.perf_counter()-started < 600
        result.update(completed=True, strict_reload_state_and_raw_exact=True, new_conv_actually_updated=True,
            outside_whitelist_changed=0, all_buffers_changed=0, output_banned_rows_changed=0,
            paired_order_GT_phase_exact=True, PNG_independently_recounted=5, allowed_state_sha256=sha(saved_path),
            elapsed_seconds=time.perf_counter()-started)
        save(OUT / "result.json",result)
        save(OUT / "comparison.json",{"B": B_metrics["summary"],"C":summary,"loss_parts":loss_comparison})
        write_report(B_metrics, rows, summary, loss_comparison, result)
    except BaseException as error:
        result.update(error=repr(error),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started)
        save(OUT / "result.json",result)
        raise


def write_report(B, rows, C, losses, result):
    table = ["|范围|纸箱TP/GT|纸箱precision（全部有效GT）|纸箱FP/GT5_10负例|地面P/R|E地面保留|失去真地面|新增真/误地面|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,s in [("旧B缓存",B["summary"]),("新C",C)]:
        g = s["ground"]
        table.append(f"|{name}|{s['paper_TP']:,}/{s['paper_GT']:,}|{s['fine13']['classes'][11]['precision']:.2%}|{s['paper_FP_on_GT5_10']:,}/{s['GT5_10_negative']:,}|{s['parent10']['ground_precision']:.2%}/{s['parent10']['ground_recall']:.2%}|{g['E_ground_retention_all_fraction']:.2%}|{g['lost_true_ground']:,}|{g['new_true_ground']:,}/{g['new_false_ground']:,}|")
    text = "# 主分类器前卷积局部适配：旧B与新C\n\n只新训C100步，与旧B缓存比较；唯一主要改动是额外允许主classifier.0.conv.weight以lr1e-5、AdamW wd.01更新。输出5/10/11/12行仍lr1e-4、仅这些行decay.01。其余参数与全部BN/buffers冻结，aux_head.0未开放。\n\n" + "\n".join(table)
    text += "\n\n|图|B纸箱TP/GT|C纸箱TP/GT|B纸箱FP（GT5/10）|C纸箱FP（GT5/10）|\n|---|---:|---:|---:|---:|\n"
    for old,new in zip(B["rows"],rows):
        text += f"|{new['id']}|{old['paper_TP']:,}/{old['paper_GT']:,}|{new['paper_TP']:,}/{new['paper_GT']:,}|{old['paper_FP_on_GT5_10']:,}|{new['paper_FP_on_GT5_10']:,}|\n"
    text += "\n主CE/Dice/aux(已含0.4)每轮平均分别保留于loss_parts.json。首轮→末轮：\n\n"
    for arm in ["B","C"]:
        text += arm + "：" + "；".join(f"{k} {losses[arm]['1'][k]:.6f}→{losses[arm]['20'][k]:.6f}" for k in ["ce_loss","dice_loss","aux_loss"]) + "。\n\n"
    text += "这是训练时动态参数的每轮均值；主输出质量须结合FP、margin与地面代价判断，不能只看总loss。main特征已允许变化，旧10行raw与ground子集不再作必过门槛；每图旧raw变化、全部有效GT混淆/父10指标、margin、E地面保留/失去/新增真误地面均在metrics.json，未伪称原能力严格保留。\n\n"
    text += f"实际新C100更新、{result['real_image_forwards']}次真实前向（100训练＋末轮5＋严格重载1），构造器全零dummy另1次；E/B/初态缓存新增前向0。旧B历史100更新/106前向仅作来源，未重训；更早合同E新增6同样是历史字段。首步/每轮/最终白名单外状态及输出禁改行逐值检查、5张新PNG独立重计、允许行+新增conv终值严格重载state与N04A01完整raw一致。\n\n"
    text += "五张均为同箱训练拟合，独立test0；不作泛化、在线检测或部署候选，不改阈值、默认、标签或庭院。固定last100，不挑best/延长，不自动扩大36图，不追加下一训练。新卷积主特征适配的影响只在这次旧B/新C的匹配条件下解释。\n\n复现：工程根目录执行`.venv/Scripts/python.exe app/head_local_adapt_probe_v1.py`，存在目录会拒绝重开。合同：../../configs/head_local_adapt_probe_v1/contract.json；保存5张PNG、完整13通道低分辨率raw及transform，原图margin可直接重算无需新增前向。\n"
    (OUT/"局部适配对比报告.md").write_text(text,encoding="utf-8")
    print({"completed":True,"C_paper_TP":C["paper_TP"],"B_paper_TP":B["summary"]["paper_TP"],
        "C_FP5_10":C["paper_FP_on_GT5_10"],"B_FP5_10":B["summary"]["paper_FP_on_GT5_10"],
        "C_ground":C["ground"],"real_image_forwards":result["real_image_forwards"]},flush=True)


if __name__ == "__main__":
    main()
