"""
Blind Predicted-Liver 128^3 3D Contextual Diagnosis Branch for WaveCo-BTI-MTL.
Uses exact module attribute names for strict state_dict compatibility with `best_contextual_3d_cls_128.pth`.
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.waveattn_3d_blocks import CoSegWaveAttn3DStream, WaveAttn3DStream


class SOPSegTextureBlock3D(nn.Module):
    """3D Second-Order Bilinear Texture Covariance Block for diagnostic lesion micro-texture modeling."""

    def __init__(self, in_c: int, reduced_c: int = 48):
        super().__init__()
        self.conv_reduce = nn.Sequential(
            nn.Conv3d(in_c, reduced_c, kernel_size=1, bias=False),
            nn.InstanceNorm3d(reduced_c, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.fc = nn.Sequential(nn.Linear(reduced_c, in_c), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        feat = self.conv_reduce(x)
        r = feat.shape[1]
        flat = feat.view(b, r, -1)
        cov = torch.bmm(flat, flat.transpose(1, 2)) / (d * h * w)
        diag = torch.diagonal(cov, dim1=1, dim2=2)
        weights = self.fc(diag).view(b, c, 1, 1, 1)
        return x * (1.0 + weights)


class Contextual3DDiagnosisNet(nn.Module):
    """
    Blind Predicted-Liver 128^3 3D Contextual Branch for WaveCo-BTI-MTL.
    Combines dual 3D collaborative/wavelet streams with Second-Order Bilinear Texture
    Covariance (`sopseg_tex`) and Masked Feature Pooling (`cls_head_mfp`) for 5-class
    multi-label lesion characterization from predicted-liver ROI crops (zero GT leakage).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_seg_classes: int = 6,
        num_cls_classes: int = 5,
        base_channels: int = 24,
    ):
        super().__init__()
        self.num_seg_classes = num_seg_classes
        self.num_cls_classes = num_cls_classes
        c4 = base_channels * 8

        self.coseg_stream = CoSegWaveAttn3DStream(
            in_channels=in_channels,
            num_seg_classes=num_seg_classes,
            num_cls_classes=num_cls_classes,
            base_channels=base_channels,
        )
        self.wave_stream = WaveAttn3DStream(
            in_channels=in_channels,
            num_seg_classes=num_seg_classes,
            num_cls_classes=num_cls_classes,
            base_channels=base_channels,
        )
        self.tumor_fuse_logit = nn.Parameter(torch.tensor(-0.85))

        self.sopseg_tex = SOPSegTextureBlock3D(in_c=c4, reduced_c=48)
        self.global_pool_avg = nn.AdaptiveAvgPool3d(1)
        self.global_pool_max = nn.AdaptiveMaxPool3d(1)
        self.cls_head_mfp = nn.Sequential(
            nn.Linear(c4 * 3, c4),
            nn.BatchNorm1d(c4),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(c4, c4 // 2),
            nn.BatchNorm1d(c4 // 2),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(c4 // 2, num_cls_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out_co = self.coseg_stream(x)
        out_wa = self.wave_stream(x)

        w_co = torch.sigmoid(self.tumor_fuse_logit)
        seg_co = out_co["seg_logits"]
        seg_wa = out_wa["seg_logits"]
        p_co = F.softmax(seg_co, dim=1)
        p_wa = F.softmax(seg_wa, dim=1)
        p_tum = w_co * p_co[:, 2:] + (1.0 - w_co) * p_wa[:, 2:]
        p_bg = p_co[:, 0:1]
        p_liv_tot = p_co[:, 1:].sum(dim=1, keepdim=True)
        p_paren = (p_liv_tot - p_tum.sum(dim=1, keepdim=True)).clamp(min=1e-6)
        p_fused = torch.cat([p_bg, p_paren, p_tum], dim=1)
        p_fused = p_fused / (p_fused.sum(dim=1, keepdim=True) + 1e-7)
        fused_seg = torch.log(p_fused.clamp(min=1e-7))

        pred_liver_mask = out_co["pred_liver_mask"]
        pred_tumor_mask = w_co * out_co["pred_tumor_mask"] + (1.0 - w_co) * out_wa["pred_tumor_mask"]

        z_fused = (0.5 * out_co["z"] + 0.5 * out_wa["z"]).detach()
        z_tex = self.sopseg_tex(z_fused)
        p_seg_sg = F.softmax(fused_seg.detach(), dim=1)
        prob_liv_sg = p_seg_sg[:, 1:2] + p_seg_sg[:, 2:].sum(dim=1, keepdim=True)
        prob_tum_sg = p_seg_sg[:, 2:].sum(dim=1, keepdim=True)

        soft_lesion_gate = F.interpolate(prob_tum_sg * prob_liv_sg, size=z_tex.shape[2:], mode="trilinear", align_corners=False)
        mask_weights = soft_lesion_gate / (soft_lesion_gate.sum(dim=(2, 3, 4), keepdim=True) + 1e-5)

        f_avg = self.global_pool_avg(z_tex).flatten(1)
        f_max = self.global_pool_max(z_tex).flatten(1)
        f_lesion = (z_tex * mask_weights).sum(dim=(2, 3, 4))
        cls_logits = self.cls_head_mfp(torch.cat([f_avg, f_max, f_lesion], dim=1))

        return {
            "seg_logits": fused_seg,
            "pred_liver_mask": pred_liver_mask,
            "pred_tumor_mask": pred_tumor_mask,
            "cls_logits": cls_logits,
            "tumor_burden": out_co["tumor_burden"],
            "latent_feat": z_tex,
            "tumor_prob": prob_tum_sg,
        }
