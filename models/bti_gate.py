"""
Bidirectional Decoder-Level Task Interaction via Uncertainty-Aware Gating (`BTIUncertaintyTaskGate`).
Uses `ag_models.BTIUncertaintyTaskGate` when installed locally, and falls back to an
identical standalone implementation with matching state_dict keys for GitHub users.
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ag_models import BTIUncertaintyTaskGate
except ImportError:
    def _get_conv(dims: int):
        if dims == 2:
            return nn.Conv2d
        if dims == 3:
            return nn.Conv3d
        raise ValueError(f"Unsupported dims={dims}; expected 2 or 3.")

    class BTIUncertaintyTaskGate(nn.Module):  # type: ignore[no-redef]
        """
        Uncertainty-Aware Bidirectional Task Interaction Gate (BTI-Net, 2026).
        Modulates dense segmentation logits with slice/volume classification logits
        conditioned on pixel Shannon entropy and cross-task alignment.
        """

        def __init__(
            self,
            dims: int = 2,
            feat_channels: int = 0,
            hidden_channels: int = 8,
            init_cls_scale: float = 0.5,
        ):
            super().__init__()
            self.dims = dims
            self.feat_channels = feat_channels

            conv = _get_conv(dims)
            in_upa = 4 + (feat_channels if feat_channels > 0 else 0)
            self.upa_net = nn.Sequential(
                conv(in_upa, hidden_channels, kernel_size=1, bias=True),
                nn.LeakyReLU(0.01, inplace=True),
                conv(hidden_channels, 1, kernel_size=1, bias=True),
            )
            self.delta_conv = conv(4, 1, kernel_size=1, bias=True)
            nn.init.zeros_(self.delta_conv.weight)
            nn.init.zeros_(self.delta_conv.bias)

            self.cls_suppression_scale = nn.Parameter(torch.tensor(float(init_cls_scale)))
            self.res_scale = nn.Parameter(torch.tensor(0.1))

        def forward(
            self,
            seg_logits: torch.Tensor,
            cls_logit: torch.Tensor,
            seg_feat: Optional[torch.Tensor] = None,
            return_dict: bool = False,
        ):
            orig_dtype = seg_logits.dtype
            logits_f = seg_logits.float()
            cls_f = cls_logit.float().view(logits_f.shape[0], 1, *([1] * (logits_f.ndim - 2)))

            p_seg = torch.sigmoid(logits_f)
            p_c = p_seg.clamp(1e-6, 1.0 - 1e-6)
            entropy = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c)) / math.log(2.0)

            p_cls = torch.sigmoid(cls_f).expand_as(p_seg)
            log_cls = F.logsigmoid(cls_f).expand_as(p_seg)

            upa_base = torch.cat([p_seg, entropy, p_cls, p_seg * p_cls], dim=1)
            if seg_feat is not None and self.feat_channels > 0:
                upa_in = torch.cat([upa_base, seg_feat.float()], dim=1)
            else:
                upa_in = upa_base

            gate = torch.sigmoid(self.upa_net(upa_in.to(self.upa_net[0].weight.dtype))).float()
            alpha = torch.clamp(self.cls_suppression_scale.float(), min=0.0, max=5.0)
            delta_res = self.delta_conv(upa_base.to(self.delta_conv.weight.dtype)).float()

            gated_logits = (logits_f + alpha * gate * log_cls + self.res_scale.float() * delta_res).to(orig_dtype)
            if return_dict:
                return {
                    "logits": gated_logits,
                    "gate": gate.to(orig_dtype),
                    "uncertainty": entropy.to(orig_dtype),
                }
            return gated_logits
