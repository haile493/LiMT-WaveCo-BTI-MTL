"""
Volume-Aware Empty-Slice False-Positive Suppression Loss.
Uses `ag_models.VolumeAwareEmptySliceSuppressionLoss` when installed locally,
and falls back to a self-contained identical implementation for standalone reproducibility.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ag_models import VolumeAwareEmptySliceSuppressionLoss
except ImportError:
    class VolumeAwareEmptySliceSuppressionLoss(nn.Module):  # type: ignore[no-redef]
        """
        Volume-Aware Empty-Slice False-Positive Suppression Loss combining:
        1. Batch-Volume Soft Dice (penalizes empty-slice FP probability mass in global denominator)
        2. Positive-Slice Dice (protects small-lesion recall)
        3. Empty-Slice Hard-Negative Top-k BCE + MSE Suppression
        4. Balanced Focal BCE
        5. Optional Anatomical Organ Containment outside the liver mask
        """

        def __init__(
            self,
            smooth: float = 1e-5,
            batch_dice_weight: float = 2.0,
            pos_dice_weight: float = 1.0,
            empty_fp_weight: float = 2.5,
            focal_weight: float = 1.0,
            focal_alpha: float = 0.45,
            focal_gamma: float = 2.0,
            containment_weight: float = 0.5,
            hard_neg_topk_ratio: float = 0.03,
        ):
            super().__init__()
            self.smooth = smooth
            self.batch_dice_weight = batch_dice_weight
            self.pos_dice_weight = pos_dice_weight
            self.empty_fp_weight = empty_fp_weight
            self.focal_weight = focal_weight
            self.focal_alpha = focal_alpha
            self.focal_gamma = focal_gamma
            self.containment_weight = containment_weight
            self.hard_neg_topk_ratio = hard_neg_topk_ratio

        def forward(
            self,
            logit_tumor: torch.Tensor,
            target_tumor: torch.Tensor,
            target_liver: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            logits_f = logit_tumor.float()
            targets_f = target_tumor.float()
            probs = torch.sigmoid(logits_f)

            batch_inter = torch.sum(probs * targets_f)
            batch_card = torch.sum(probs) + torch.sum(targets_f)
            loss_batch_dice = 1.0 - (2.0 * batch_inter + self.smooth) / (batch_card + self.smooth)

            spatial_dims = tuple(range(1, probs.ndim))
            pos_mask = torch.sum(targets_f, dim=spatial_dims) > 0
            if pos_mask.any():
                p_pos = probs[pos_mask]
                t_pos = targets_f[pos_mask]
                s_dims = tuple(range(1, p_pos.ndim))
                inter_s = torch.sum(p_pos * t_pos, dim=s_dims)
                card_s = torch.sum(p_pos, dim=s_dims) + torch.sum(t_pos, dim=s_dims)
                loss_pos_dice = 1.0 - ((2.0 * inter_s + self.smooth) / (card_s + self.smooth)).mean()
            else:
                loss_pos_dice = torch.tensor(0.0, device=logits_f.device)

            neg_mask = ~pos_mask
            if neg_mask.any():
                l_neg = logits_f[neg_mask]
                p_neg = probs[neg_mask]
                flat_l = l_neg.reshape(l_neg.shape[0], -1)
                flat_p = p_neg.reshape(p_neg.shape[0], -1)
                k = max(64, int(flat_p.shape[1] * self.hard_neg_topk_ratio))
                topk_logits, _ = torch.topk(flat_l, k=min(k, flat_l.shape[1]), dim=1)
                loss_topk_bce = F.binary_cross_entropy_with_logits(
                    topk_logits, torch.zeros_like(topk_logits)
                )
                loss_empty_mse = (flat_p ** 2).mean()
                loss_empty_fp = loss_topk_bce + 2.0 * loss_empty_mse
            else:
                loss_empty_fp = torch.tensor(0.0, device=logits_f.device)

            bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
            p_t = targets_f * probs + (1.0 - targets_f) * (1.0 - probs)
            alpha_t = targets_f * self.focal_alpha + (1.0 - targets_f) * (1.0 - self.focal_alpha)
            loss_focal = (alpha_t * ((1.0 - p_t) ** self.focal_gamma) * bce).mean()

            if target_liver is not None and self.containment_weight > 0:
                loss_contain = (probs * (1.0 - target_liver.float())).mean()
            else:
                loss_contain = torch.tensor(0.0, device=logits_f.device)

            total = (
                self.batch_dice_weight * loss_batch_dice
                + self.pos_dice_weight * loss_pos_dice
                + self.empty_fp_weight * loss_empty_fp
                + self.focal_weight * loss_focal
                + self.containment_weight * loss_contain
            )
            return total, {
                "loss_batch_dice": float(loss_batch_dice.item()),
                "loss_pos_dice": float(loss_pos_dice.item()),
                "loss_empty_fp": float(loss_empty_fp.item()),
                "loss_focal": float(loss_focal.item()),
                "loss_contain": float(loss_contain.item()),
            }
