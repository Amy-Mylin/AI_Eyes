"""冻结下一批开发比较候选与口径；仅静态检查，不运行模型或碰目标硬件。"""

import importlib.metadata as metadata
from pathlib import Path

import torch

from e13_preserved_development_v1 import ROOT, HEAD, read, save, sha


def main():
    out = ROOT / "configs/next_development_eval_v1"
    assert not out.exists(), "已冻结候选不覆盖"
    candidates = []
    common_names = None
    for ident, config_name, weight_name, result_name, role in (
        ("native_B", "native_person_ab_v1/B_run", "native_person_ab_v1/B", "native_person_ab_v1/B", "显式人物先验、全参数适配"),
        ("native_D", "native_person_ab_v1/D_run", "native_person_ab_v1/D", "native_person_ab_v1/D", "仅输出层适配，作为地形取舍对照"),
        ("structure53", "eyeview_structure53_v1", "eyeview_structure53_v1", "eyeview_structure53_v1", "当前最新已审真实眼位监督"),
    ):
        config_path = ROOT / "configs" / config_name / "contract.json"
        model_path = ROOT / "models" / weight_name / "fitted_state.pt"
        result_path = ROOT / "results" / result_name / "result.json"
        config, result = read(config_path), read(result_path)
        assert result["completed"] and result["strict_reload_raw_exact"]
        assert result["weights_sha256"] == sha(model_path)
        assert {k:metadata.version(k) for k in config["software"]} == config["software"]
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        names = {str(k):v for k,v in checkpoint["names"].items()}
        if common_names is None:
            common_names = names
        assert names == common_names and len(names) == 13
        for key in HEAD:
            assert checkpoint["state_dict"][key].shape[0] == 13
        candidates.append({"id": ident, "role": role,
            "checkpoint": {"path":str(model_path.relative_to(ROOT)), "sha256":sha(model_path)},
            "contract": {"path":str(config_path.relative_to(ROOT)), "sha256":sha(config_path)},
            "result": {"path":str(result_path.relative_to(ROOT)), "sha256":sha(result_path)},
            "artifact_bytes":model_path.stat().st_size,
            "artifact_note":"training checkpoint includes optimizer; not deployment-weight size",
            "runtime":"same semantic n architecture, 13 outputs, full frame960, FP32, fixed pair/continuous transforms"})
        del checkpoint
    scene_path = ROOT / "data/xiamen_capture_incoming/phone_originals_20261104/scene_groups.json"
    scenes = read(scene_path)
    protected = [x for x in scenes["items"] if x["id"] in {f"N04V{i:02d}" for i in range(8,14)}]
    assert len(protected) == 6
    for item in protected:
        assert sha(ROOT / item["source_path"]) == item["sha256"]
    out.mkdir()
    save(out / "candidates.json", {"version":"next-development-v1", "date":"2026-11-05",
        "candidates":candidates, "names":common_names, "independent_test":0,
        "new_batch_received":False, "evaluation_launched":False, "extra_model_forwards":0,
        "excluded_from_primary_comparison":["G joint initialization regressed critical terrain/person", "ROI2 had no old-development benefit", "legacy E10 remains default and is not a13class naming baseline"],
        "new_data_inbox":"data/xiamen_capture_incoming/development_next",
        "protected_sources":{"manifest":str(scene_path.relative_to(ROOT)), "manifest_sha256":sha(scene_path),
                             "ids":[x["id"] for x in protected], "source_SHA_verified":True},
        "frozen_rules":[
            "split complete site/room/capture-round groups before frame extraction; never split adjacent frames across train/dev/test",
            "new batch first used only for development; new independent final test remains separate",
            "unknown room/group metadata remains unknown; no independent-site claim without confirmation",
            "select12to20 distinct representative frames, full visible target outlines and adjacent ground; no near-frame padding",
            "assistant/tool draft labels require explicit human approval and hash binding before metrics",
            "same GT and transforms for all3 candidates; no new training, threshold tuning, best-checkpoint selection or online extra branch during comparison",
            "report per-class/scene GT denominators, precision/recall, per-target coverage, thin-structure miss pixels, stair/curb/road-to-ground errors and examples",
            "ignore255 is excluded, not background; partial labels cannot establish frame-wide absence or object-level collision rate",
            "no fixed safety or passability inference from pixels; no depth, board, temperature, full-system or navigation claim",
            "if new development is later used for tuning, keep its development role and acquire another independent final test group"],
        "reason":"Astra critical review recommends no more recipe search on repeatedly viewed seen2; new capture is the decision gate"})
    print({"frozen":len(candidates), "head_shapes_and_schema":"passed", "protected_source_SHA":6,
           "extra_model_forwards":0, "new_batch_received":False})


if __name__ == "__main__":
    main()
