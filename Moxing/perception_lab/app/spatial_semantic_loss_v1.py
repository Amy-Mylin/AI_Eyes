"""训练端稀疏关键结构CE加权；Dice沿用官方实现，不改变推理网络。"""

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import SemanticSegmentationLoss


class SpatialSemanticLoss(SemanticSegmentationLoss):
    def forward(self, predictions, batch):
        self.spatial_weights = batch["roi_weights"]
        assert self.ce.weight is None, "本次不叠加类别权重"
        return super().forward(predictions, batch)

    def _ce_loss(self, predictions, masks, valid):
        logits = predictions.permute(0, 2, 3, 1).reshape(-1, self.nc)
        targets = masks.reshape(-1).long()
        weights = self.spatial_weights.reshape(-1).to(logits.dtype)
        assert weights.shape == targets.shape
        # 保持二维logit输入，避开原工程曾遇到的CUDA二维图像NLL路径。
        loss = F.cross_entropy(logits, targets, ignore_index=255, reduction="none")
        return (loss[valid] * weights[valid]).sum() / weights[valid].sum().clamp_min(1)


def check_unit_weight_equivalence(predictions, target, weighted, reference):
    """复用同一前向，在全1权重下核对loss及主/aux logit梯度。"""
    ones = torch.ones_like(target, dtype=torch.float32)
    actual, actual_parts = weighted(predictions, {"semantic_mask": target, "roi_weights": ones})
    expected, expected_parts = reference(predictions, {"semantic_mask": target})
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
    for key in expected_parts:
        assert torch.allclose(actual_parts[key], expected_parts[key], rtol=1e-5, atol=1e-6)
    logits = predictions if isinstance(predictions, tuple) else (predictions,)
    ga = torch.autograd.grad(actual, logits, retain_graph=True)
    gb = torch.autograd.grad(expected, logits, retain_graph=True)
    differences = []
    for a, b in zip(ga, gb):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7)
        differences.append(float((a-b).abs().max()))
    return {"passed": True, "total_loss_abs_difference": float((actual-expected).abs().detach()),
            "logit_gradient_max_abs_differences": differences,
            "extra_model_forwards": 0, "extra_loss_calls": 2}
