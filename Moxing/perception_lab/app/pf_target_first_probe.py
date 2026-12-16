"""PC 候选：LRPC 前两层先算目标，再对可能命中的 anchor 验证全词表赢家。"""

import hashlib
import json
import math
from pathlib import Path
import time
import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pf_target_first_probe"
WEIGHT = ROOT / "models/yoloe_object_frontend_v1/yoloe-26n-seg-pf.pt"
TARGETS = (741, 821)
CONF = 0.25
GUARD_LOGIT = 0.001


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def image_from_video(source, index):
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, image = cap.read()
    actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    cap.release()
    if not ok or actual != index:
        raise RuntimeError(f"源视频第 {index} 帧解码失败")
    return image, pts


def row_of_result(result):
    boxes = result.boxes.data.cpu().numpy()
    masks = result.masks.data.cpu().numpy() if result.masks is not None else np.empty((0,))
    return dict(boxes=boxes, masks=masks)


def restore_original_ids(result, full_names):
    """紧凑类别仅在临时候选内使用；结果立刻恢复 checkpoint 原生编号。"""
    boxes = result.boxes.data.clone()
    if boxes.numel():
        slots = boxes[:, 5].long()
        if not torch.all((slots == 0) | (slots == 1)):
            raise RuntimeError("候选返回未约定的紧凑类别")
        boxes[:, 5] = torch.tensor(TARGETS, device=boxes.device)[slots].to(boxes.dtype)
        result.update(boxes=boxes)
    result.names = full_names
    return result


def exact_result(a, b):
    return bool(np.array_equal(a["boxes"], b["boxes"]) and np.array_equal(a["masks"], b["masks"]))


def patch_lrpc(model, counters):
    head = model.model[-1]
    assert head.nc == 4585 and head.nm == 32 and not head.end2end
    assert len(head.lrpc) == 3
    assert [part.enabled for part in head.lrpc] == [True, True, False]
    originals = []

    def candidate_forward(self, cls_feat, loc_feat, conf):
        if (cls_feat.dtype != torch.float32 or self.vocab.weight.dtype != torch.float32
                or not 0 < conf < 1 or cls_feat.shape[0] != 1):
            raise RuntimeError("候选仅支持 B=1、FP32、0<conf<1")
        keep = self.pf(cls_feat)[:, 0].flatten(1).sigmoid() > conf
        union = keep.any(0)
        features = cls_feat.flatten(2).transpose(-1, -2)[:, union]
        target_logits = F.linear(features, self.vocab.weight[list(TARGETS)],
                                 self.vocab.bias[list(TARGETS)])
        # PF 的 conf 通常为 0.001；目标筛选使用实际下游 NMS 的 0.25。
        threshold = math.log(CONF / (1 - CONF))
        possible = (target_logits.max(-1).values >= threshold - GUARD_LOGIT) & keep[:, union]
        scores = features.new_full((1, features.shape[1], len(TARGETS)), float("-inf"))
        selected = possible[0].nonzero(as_tuple=True)[0]
        winners = 0
        if selected.numel():
            # 原生权重和全词表 Linear 再算赢家；torch.argmax 的小ID优先规则不变。
            full = self.vocab(features[:, selected])
            best = full.argmax(-1)[0]
            matched = torch.isin(best, torch.tensor(TARGETS, device=best.device))
            chosen = selected[matched]
            category = best[matched]
            compact = torch.where(category == TARGETS[0], 0, 1)
            scores[0, chosen, compact] = full[0, matched, category]
            winners = int(matched.sum().item())
        counters.append(dict(proposals=int(union.sum().item()),
                             target_possible=int(selected.numel()), target_winners=winners,
                             anchors=int(keep.shape[1])))
        return self.loc(loc_feat), scores.transpose(-1, -2), union

    def compact_disabled_forward(self, cls_feat, loc_feat, conf):
        if (cls_feat.dtype != torch.float32 or cls_feat.shape[0] != 1
                or self.vocab.weight.shape != (4585, 80, 1, 1)):
            raise RuntimeError("第3层候选仅支持 B=1、FP32")
        target_logits = F.conv2d(cls_feat, self.vocab.weight[list(TARGETS)],
                                 self.vocab.bias[list(TARGETS)]).flatten(2).transpose(-1, -2)
        possible = target_logits.max(-1).values >= math.log(CONF / (1 - CONF)) - GUARD_LOGIT
        selected = possible[0].nonzero(as_tuple=True)[0]
        compact = cls_feat.new_full((1, len(TARGETS), target_logits.shape[1]), float("-inf"))
        winners = 0
        if selected.numel():
            features = cls_feat.flatten(2).transpose(-1, -2)[:, selected]
            full = F.linear(features, self.vocab.weight.flatten(1), self.vocab.bias)
            best = full.argmax(-1)[0]
            matched = torch.isin(best, torch.tensor(TARGETS, device=best.device))
            chosen = selected[matched]
            category = best[matched]
            slot = torch.where(category == TARGETS[0], 0, 1)
            compact[0, slot, chosen] = full[0, matched, category]
            winners = int(matched.sum().item())
        counters.append(dict(proposals=int(target_logits.shape[1]),
                             target_possible=int(selected.numel()), target_winners=winners,
                             anchors=int(target_logits.shape[1]), level="target_conv_then_selected_full_linear"))
        return self.loc(loc_feat).flatten(2), compact, cls_feat.new_ones(target_logits.shape[1], dtype=torch.bool)

    for layer in head.lrpc[:2]:
        originals.append((layer, layer.forward))
        layer.forward = types.MethodType(candidate_forward, layer)
    third = head.lrpc[2]
    originals.append((third, third.forward))
    third.forward = types.MethodType(compact_disabled_forward, third)
    return originals


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sha(WEIGHT) != "ae805a9ac11c85214588b32da8248d68a516e1d071465e1e86a03cbfadb66ba7":
        raise RuntimeError("PF checkpoint SHA 不符")
    expected_sources = {
        "VID_20261106_151210.mp4": "84041abcd14c513ad47b51e101f56eee5b7361ed8706f9faf8aef30b72e35dec",
        "VID_20261106_151107.mp4": "75f52c8d8069d1e2468f5cdb95de5099d79ade1547d9a331b87f3f60244fc6f5",
    }
    specs = [
        ("N06V02_f217", "data/xiamen_capture_incoming/development_next/phone_originals_20261106/VID_20261106_151210.mp4", 217),
        ("N06V01_f199", "data/xiamen_capture_incoming/development_next/phone_originals_20261106/VID_20261106_151107.mp4", 199),
        ("N06V01_f235", "data/xiamen_capture_incoming/development_next/phone_originals_20261106/VID_20261106_151107.mp4", 235),
        ("N06V01_f679", "data/xiamen_capture_incoming/development_next/phone_originals_20261106/VID_20261106_151107.mp4", 679),
    ]
    model = YOLO(str(WEIGHT))
    head = model.model.model[-1]
    full_names = model.names
    if model.names[821] != "chair" or model.names[741] != "cardboard box":
        raise RuntimeError("目标类别索引与 checkpoint 不符")
    kwargs = dict(imgsz=960, device="cpu", conf=CONF, iou=0.7, max_det=50,
                  retina_masks=True, classes=list(TARGETS), rect=True, nms=True,
                  agnostic_nms=True, verbose=False)
    rows = []
    for name, relative, index in specs:
        source = ROOT / relative
        source_sha = sha(source)
        if source_sha != expected_sources[source.name]:
            raise RuntimeError(f"源视频 SHA 不符：{source.name}")
        image, pts = image_from_video(source, index)
        start = time.perf_counter()
        native = row_of_result(model.predict(image, **kwargs)[0])
        native_ms = (time.perf_counter() - start) * 1000
        counters = []
        original = patch_lrpc(model.predictor.model.model, counters)
        native_backend_names = model.predictor.model.names
        model.predictor.model.names = {0: full_names[TARGETS[0]], 1: full_names[TARGETS[1]]}
        try:
            start = time.perf_counter()
            candidate_result = model.predict(image, **(kwargs | dict(classes=[0, 1])))[0]
            candidate = row_of_result(restore_original_ids(candidate_result, full_names))
            candidate_ms = (time.perf_counter() - start) * 1000
        finally:
            for layer, forward in original:
                layer.forward = forward
            model.predictor.model.names = native_backend_names
        equal = exact_result(native, candidate)
        if len(counters) != 3:
            raise RuntimeError("候选未进入实际 AutoBackend 的三个 LRPC 层")
        rows.append(dict(name=name, source=relative, source_sha256=source_sha,
                         source_frame=index, source_pts_s=pts,
                         native_count=len(native["boxes"]), candidate_count=len(candidate["boxes"]),
                         native_classes=native["boxes"][:, 5].astype(int).tolist(),
                         candidate_classes=candidate["boxes"][:, 5].astype(int).tolist(),
                         exact_boxes_masks=equal, native_ms=native_ms,
                         candidate_ms=candidate_ms, lrpc_levels=counters))
        if not equal:
            break
    reverse_order = []
    if len(rows) == len(specs) and all(r["exact_boxes_masks"] for r in rows):
        for spec in (specs[0], specs[2]):
            name, relative, index = spec
            image, _ = image_from_video(ROOT / relative, index)
            counters = []
            original = patch_lrpc(model.predictor.model.model, counters)
            native_backend_names = model.predictor.model.names
            model.predictor.model.names = {0: full_names[TARGETS[0]], 1: full_names[TARGETS[1]]}
            try:
                start = time.perf_counter()
                candidate_result = model.predict(image, **(kwargs | dict(classes=[0, 1])))[0]
                candidate = row_of_result(restore_original_ids(candidate_result, full_names))
                candidate_ms = (time.perf_counter() - start) * 1000
            finally:
                for layer, forward in original:
                    layer.forward = forward
                model.predictor.model.names = native_backend_names
            start = time.perf_counter()
            native = row_of_result(model.predict(image, **kwargs)[0])
            native_ms = (time.perf_counter() - start) * 1000
            reverse_order.append(dict(name=name, exact_boxes_masks=exact_result(native, candidate),
                                      native_ms=native_ms, candidate_ms=candidate_ms))
    result = dict(status="passed" if len(rows) == len(specs)
                  and all(r["exact_boxes_masks"] for r in rows)
                  and len(reverse_order) == 2 and all(r["exact_boxes_masks"] for r in reverse_order)
                  else "failed", device="PC CPU", torch=torch.__version__,
                  model_sha256=sha(WEIGHT), script_sha256=sha(Path(__file__)),
                  head_proposal_conf=getattr(model.predictor.model.model.model[-1], "conf", None),
                  checkpoint_lrpc_enabled=[p.enabled for p in head.lrpc],
                  vocab_shapes=[list(p.vocab.weight.shape) for p in head.lrpc],
                  target_ids=list(TARGETS), conf=CONF, guard_logit=GUARD_LOGIT,
                  output_contract="compact 2-class scores; full-vocab winner gate, then native IDs restored; boxes/masks/NMS unchanged",
                  rows=rows, reverse_order=reverse_order)
    (OUT / "probe.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=result["status"], rows=len(rows),
                          output=str(OUT / "probe.json")), ensure_ascii=False))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
