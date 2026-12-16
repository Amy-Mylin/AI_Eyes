"""C只替换主头与aux的CE像素平均；Dice及上游aux系数0.4原样复用。"""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import SemanticSegmentationLoss


class ROIWeightedSemanticLoss(SemanticSegmentationLoss):
    def __init__(self, model):
        super().__init__(model)
        if self.nc != 10 or self.ce.weight is not None:
            raise ValueError("C仅允许十类、无类别权重")
        self._spatial_weights = None

    def forward(self, preds, batch):
        main = preds[0] if isinstance(preds, tuple) else preds
        masks = batch["semantic_mask"].to(main.device)
        weights = batch["spatial_weights"].to(device=main.device, dtype=torch.float32)
        if (weights.shape != masks.shape or not bool(torch.isfinite(weights).all())
                or not bool(((weights == 0) | (weights == 1) | (weights == 4)).all())
                or not torch.equal(weights == 0, masks == 255)
                or bool(((weights == 4) & ((masks == 0) | (masks == 255))).any())):
            raise ValueError("C权图shape/ignore/目标/权值不符合合同")
        # 上游forward分别插值主/aux并调用同一CE函数，避免另写Dice或变更系数。
        self._spatial_weights = weights
        try:
            return super().forward(preds, batch)
        finally:
            self._spatial_weights = None

    def _ce_loss(self, preds, masks, valid):
        if self._spatial_weights is None:
            raise RuntimeError("必须通过带权图的forward调用")
        logits = preds.permute(0, 2, 3, 1).reshape(-1, self.nc)
        target = masks.reshape(-1).long()
        weights = self._spatial_weights.reshape(-1)
        per_pixel = F.cross_entropy(logits, target, ignore_index=255, reduction="none")
        return (weights * per_pixel).sum() / weights.sum().clamp_min(1)
