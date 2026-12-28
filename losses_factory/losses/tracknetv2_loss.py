import torch
import torch.nn as nn
from ..builder import LOSSES


@LOSSES.register_module
class TrackNetV2Loss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets, **kwargs):
        prob = logits
        y = torch.where(targets == 255, 1.0, 0.0)

        pos_weight = (1.0 - prob).pow(2)
        neg_weight = prob.pow(2)

        eps = 1e-6
        prob = torch.clamp(prob, eps, 1.0 - eps)
        weight_bce_loss = -(
            pos_weight * y * torch.log(prob + eps) +
            neg_weight * (1.0 - y) * torch.log((1.0 - prob + eps))
        )

        if self.reduction == 'mean':
            return weight_bce_loss.mean()
        elif self.reduction == 'sum':
            return weight_bce_loss.sum()
        else:
            return weight_bce_loss
