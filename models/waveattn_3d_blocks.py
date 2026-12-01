"""3D Haar wavelet refinement and GLCAM contextual attention streams for blind 128^3 ROI diagnosis."""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.coseg_3d_blocks import ConvBlock3D, RPEncoder3D


class HaarDWT3D(nn.Module):
    """3D Haar Discrete Wavelet Transform decomposing (B, C, D, H, W) into LLL + 7 high-frequency bands."""

    def __init__(self):
        super().__init__()
        l = torch.tensor([1.0, 1.0]) / (2.0 ** 0.5)
        h = torch.tensor([-1.0, 1.0]) / (2.0 ** 0.5)
        filters = [torch.einsum("i,j,k->ijk", i, j, k) for i in (l, h) for j in (l, h) for k in (l, h)]
        self.register_buffer("filters", torch.stack(filters, dim=0).unsqueeze(1).float())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, _, _, _ = x.shape
        dwt_out = F.conv3d(x, self.filters.repeat(c, 1, 1, 1, 1), stride=2, groups=c)
        d2, h2, w2 = dwt_out.shape[-3:]
        dwt_out = dwt_out.view(b, c, 8, d2, h2, w2)
        return dwt_out[:, :, 0], dwt_out[:, :, 1:].reshape(b, c * 7, d2, h2, w2)


class HaarIDWT3D(nn.Module):
    """3D Inverse Haar Discrete Wavelet Transform via transposed grouped convolutions."""

    def __init__(self):
        super().__init__()
        l = torch.tensor([1.0, 1.0]) / (2.0 ** 0.5)
        h = torch.tensor([-1.0, 1.0]) / (2.0 ** 0.5)
        filters = [torch.einsum("i,j,k->ijk", i, j, k) for i in (l, h) for j in (l, h) for k in (l, h)]
        self.register_buffer("filters", torch.stack(filters, dim=0).unsqueeze(1).float())

    def forward(self, lll: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        b, c, d2, h2, w2 = lll.shape
        x_dwt = torch.cat([lll.unsqueeze(2), high.view(b, c, 7, d2, h2, w2)], dim=2)
        return F.conv_transpose3d(x_dwt.view(b, c * 8, d2, h2, w2), self.filters.repeat(c, 1, 1, 1, 1), stride=2, groups=c)


class GLCAMContextAttention3D(nn.Module):
    """3D Global-Local Contextual Attention Module."""

    def __init__(self, in_channels: int, reduction: int = 8):
        super().__init__()
        red_dim = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.channel_mlp = nn.Sequential(
            nn.Conv3d(in_channels, red_dim, kernel_size=1, bias=False),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(red_dim, in_channels, kernel_size=1, bias=False),
        )
        self.spatial_conv = nn.Sequential(nn.Conv3d(2, 1, kernel_size=3, padding=1, bias=False), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = torch.sigmoid(self.channel_mlp(self.avg_pool(x)) + self.channel_mlp(self.max_pool(x)))
        x_ca = x * ca
        sa = self.spatial_conv(torch.cat([torch.mean(x_ca, dim=1, keepdim=True), torch.max(x_ca, dim=1, keepdim=True)[0]], dim=1))
        return x_ca * sa + x


class WaveFusionRefinementBlock3D(nn.Module):
    """3D WaveFusion block separating low-frequency semantics and high-frequency boundary gradients."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.dwt = HaarDWT3D()
        self.idwt = HaarIDWT3D()
        self.conv_high1 = nn.Conv3d(in_channels * 7, in_channels, kernel_size=1, bias=False)
        self.res_high = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(in_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(in_channels, affine=True),
        )
        self.conv_high2 = nn.Conv3d(in_channels, in_channels * 7, kernel_size=1, bias=False)
        self.res_low = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(in_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(in_channels, affine=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False), nn.InstanceNorm3d(out_channels, affine=True))
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lll, high = self.dwt(x)
        high_feat = self.conv_high1(high)
        high_out = self.conv_high2(F.leaky_relu(high_feat + self.res_high(high_feat), 0.01))
        low_out = F.leaky_relu(lll + self.res_low(lll), 0.01)
        return self.out_conv(self.idwt(low_out, high_out)) + self.shortcut(x)


class WaveAttnProgressiveRefinementModule3D(nn.Module):
    """Multi-scale 3D progressive wavelet refinement module."""

    def __init__(self, deep_dim: int = 192, skip_dims: List[int] = [96, 48, 24], feat_dim: int = 48, out_channels: int = 2):
        super().__init__()
        self.glcam_deep = GLCAMContextAttention3D(deep_dim)
        self.glcam_s3 = GLCAMContextAttention3D(skip_dims[0])
        self.glcam_s2 = GLCAMContextAttention3D(skip_dims[1])
        self.glcam_s1 = GLCAMContextAttention3D(skip_dims[2])

        self.up_deep = nn.Sequential(
            nn.ConvTranspose3d(deep_dim, feat_dim, kernel_size=2, stride=2),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.fuse1 = nn.Sequential(
            nn.Conv3d(feat_dim + skip_dims[0] + 1 + out_channels, feat_dim, kernel_size=1, bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.wave1 = WaveFusionRefinementBlock3D(feat_dim, feat_dim)
        self.phi1 = nn.Conv3d(feat_dim, out_channels, kernel_size=1)

        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(feat_dim, feat_dim, kernel_size=2, stride=2),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.fuse2 = nn.Sequential(
            nn.Conv3d(feat_dim + skip_dims[1] + 1 + out_channels, feat_dim, kernel_size=1, bias=False),
            nn.InstanceNorm3d(feat_dim, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.wave2 = WaveFusionRefinementBlock3D(feat_dim, feat_dim)
        self.phi2 = nn.Conv3d(feat_dim, out_channels, kernel_size=1)

        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(feat_dim, feat_dim // 2, kernel_size=2, stride=2),
            nn.InstanceNorm3d(feat_dim // 2, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.fuse3 = nn.Sequential(
            nn.Conv3d((feat_dim // 2) + skip_dims[2] + 1 + out_channels, feat_dim // 2, kernel_size=1, bias=False),
            nn.InstanceNorm3d(feat_dim // 2, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.wave3 = WaveFusionRefinementBlock3D(feat_dim // 2, feat_dim // 2)
        self.phi3 = nn.Conv3d(feat_dim // 2, out_channels, kernel_size=1)

    def forward(self, deep_feats: torch.Tensor, skips: List[torch.Tensor], image_vol: torch.Tensor, init_preds: torch.Tensor) -> Dict[str, torch.Tensor]:
        s3, s2, s1 = skips
        deep_att = self.glcam_deep(deep_feats)
        s3_att, s2_att, s1_att = self.glcam_s3(s3), self.glcam_s2(s2), self.glcam_s1(s1)

        x1_in = self.up_deep(deep_att)
        i16 = F.interpolate(image_vol, size=s3_att.shape[2:], mode="trilinear", align_corners=False)
        p16 = F.interpolate(init_preds, size=s3_att.shape[2:], mode="trilinear", align_corners=False)
        x1 = self.wave1(self.fuse1(torch.cat([x1_in, s3_att, i16, p16], dim=1)))
        p1 = self.phi1(x1)

        x2_in = self.up1(x1)
        i32 = F.interpolate(image_vol, size=s2_att.shape[2:], mode="trilinear", align_corners=False)
        p32 = F.interpolate(p1, size=s2_att.shape[2:], mode="trilinear", align_corners=False)
        x2 = self.wave2(self.fuse2(torch.cat([x2_in, s2_att, i32, p32], dim=1)))
        p2 = self.phi2(x2)

        x3_in = self.up2(x2)
        p64 = F.interpolate(p2, size=s1_att.shape[2:], mode="trilinear", align_corners=False)
        x3 = self.wave3(self.fuse3(torch.cat([x3_in, s1_att, image_vol, p64], dim=1)))
        p3 = self.phi3(x3)
        return {"p16": p1, "p32": p2, "p64": p3, "last_feat": x3}


class WaveAttn3DStream(nn.Module):
    """3D wavelet-attentive progressive refinement stream."""

    def __init__(self, in_channels: int = 1, num_seg_classes: int = 6, num_cls_classes: int = 5, base_channels: int = 24):
        super().__init__()
        self.num_seg_classes = num_seg_classes
        self.num_cls_classes = num_cls_classes
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(c1, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.stage1 = ConvBlock3D(c1, c1, stride=1)
        self.stage2 = ConvBlock3D(c1, c2, stride=2)
        self.stage3 = ConvBlock3D(c2, c3, stride=2)
        self.stage4 = ConvBlock3D(c3, c4, stride=2)

        self.coarse_liver_head = nn.Conv3d(c4, 2, kernel_size=1)
        self.coarse_tumor_head = nn.Conv3d(c4, 2, kernel_size=1)
        self.prm_liver = WaveAttnProgressiveRefinementModule3D(deep_dim=c4, skip_dims=[c3, c2, c1], feat_dim=48, out_channels=2)
        self.prm_tumor = WaveAttnProgressiveRefinementModule3D(deep_dim=c4, skip_dims=[c3, c2, c1], feat_dim=48, out_channels=2)
        self.subtype_head = nn.Conv3d(24, 4, kernel_size=1)

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.cls_head = nn.Sequential(
            nn.Linear(c4, 128), nn.LeakyReLU(0.01, inplace=True), nn.Dropout(0.2), nn.Linear(128, num_cls_classes)
        )
        self.burden_head = nn.Sequential(nn.Linear(c4, 64), nn.LeakyReLU(0.01, inplace=True), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s1 = self.stage1(self.stem(x))
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        z = self.stage4(s3)

        init_liver = self.coarse_liver_head(z)
        init_tumor = self.coarse_tumor_head(z)
        ref_liver = self.prm_liver(z, [s3, s2, s1], x, init_liver)
        ref_tumor = self.prm_tumor(z, [s3, s2, s1], x, init_tumor)

        liv_p64, tum_p64 = ref_liver["p64"], ref_tumor["p64"]
        pred_liver_mask, pred_liver_edge = liv_p64[:, 0:1], liv_p64[:, 1:2]
        pred_tumor_mask, pred_tumor_edge = tum_p64[:, 0:1], tum_p64[:, 1:2]
        subtypes = self.subtype_head(ref_tumor["last_feat"])

        full_seg = torch.cat([-pred_liver_mask, pred_liver_mask - pred_tumor_mask, subtypes + pred_tumor_mask], dim=1)
        z_pool = self.pool(z).flatten(1)
        return {
            "seg_logits": full_seg,
            "pred_liver_mask": pred_liver_mask,
            "pred_tumor_mask": pred_tumor_mask,
            "pred_liver_edge": pred_liver_edge,
            "pred_tumor_edge": pred_tumor_edge,
            "cls_logits": self.cls_head(z_pool),
            "tumor_burden": self.burden_head(z_pool),
            "z": z,
        }


class CoSegWaveAttn3DStream(nn.Module):
    """3D collaborative Co-Seg + WaveAttn contextual stream."""

    def __init__(self, in_channels: int = 1, num_seg_classes: int = 6, num_cls_classes: int = 5, base_channels: int = 24):
        super().__init__()
        self.num_seg_classes = num_seg_classes
        self.num_cls_classes = num_cls_classes
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.embed_dim = c4

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(c1, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.stage1 = ConvBlock3D(c1, c1, stride=1)
        self.stage2 = ConvBlock3D(c1, c2, stride=2)
        self.stage3 = ConvBlock3D(c2, c3, stride=2)
        self.stage4 = ConvBlock3D(c3, c4, stride=2)

        self.coarse_liver_head = nn.Conv3d(c4, 2, kernel_size=1)
        self.coarse_tumor_head = nn.Conv3d(c4, 2, kernel_size=1)
        self.rp_encoder_liver = RPEncoder3D(in_channels=1, embed_dim=c4, num_heads=4)
        self.rp_encoder_tumor = RPEncoder3D(in_channels=1, embed_dim=c4, num_heads=4)

        self.query_liver = nn.Parameter(torch.randn(1, 16, c4) * 0.02)
        self.query_tumor = nn.Parameter(torch.randn(1, 16, c4) * 0.02)
        self.attn_liver_sa = nn.MultiheadAttention(c4, num_heads=4, batch_first=True)
        self.attn_liver_ca = nn.MultiheadAttention(c4, num_heads=4, batch_first=True)
        self.norm_liv_q = nn.LayerNorm(c4)
        self.attn_liver_rev = nn.MultiheadAttention(c4, num_heads=4, batch_first=True)
        self.norm_liv_feat = nn.LayerNorm(c4)

        self.attn_tumor_sa = nn.MultiheadAttention(c4, num_heads=4, batch_first=True)
        self.attn_tumor_ca = nn.MultiheadAttention(c4, num_heads=4, batch_first=True)
        self.norm_tum_q = nn.LayerNorm(c4)
        self.attn_tumor_rev = nn.MultiheadAttention(c4, num_heads=4, batch_first=True)
        self.norm_tum_feat = nn.LayerNorm(c4)

        self.prm_liver = WaveAttnProgressiveRefinementModule3D(deep_dim=c4, skip_dims=[c3, c2, c1], feat_dim=48, out_channels=2)
        self.prm_tumor = WaveAttnProgressiveRefinementModule3D(deep_dim=c4, skip_dims=[c3, c2, c1], feat_dim=48, out_channels=2)
        self.subtype_head = nn.Conv3d(24, 4, kernel_size=1)

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.cls_head = nn.Sequential(
            nn.Linear(c4, 128), nn.LeakyReLU(0.01, inplace=True), nn.Dropout(0.2), nn.Linear(128, num_cls_classes)
        )
        self.burden_head = nn.Sequential(nn.Linear(c4, 64), nn.LeakyReLU(0.01, inplace=True), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = x.shape[0]
        s1 = self.stage1(self.stem(x))
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        z = self.stage4(s3)

        init_liver = self.coarse_liver_head(z)
        init_tumor = self.coarse_tumor_head(z)
        m0_liv = F.interpolate(init_liver[:, 0:1], size=x.shape[2:], mode="trilinear", align_corners=False)
        m0_tum = F.interpolate(init_tumor[:, 0:1], size=x.shape[2:], mode="trilinear", align_corners=False)

        g_liver = self.rp_encoder_liver(torch.sigmoid(m0_liv), z)
        g_tumor = self.rp_encoder_tumor(torch.sigmoid(m0_tum), z)

        z_liv_seq = (z + g_tumor).flatten(2).transpose(1, 2)
        z_tum_seq = (z + g_liver).flatten(2).transpose(1, 2)

        q_liv = self.query_liver.repeat(b, 1, 1)
        q_liv = self.norm_liv_q(q_liv + self.attn_liver_sa(q_liv, q_liv, q_liv)[0])
        q_liv = self.norm_liv_q(q_liv + self.attn_liver_ca(q_liv, z_liv_seq, z_liv_seq)[0])
        z_liv_refined = self.norm_liv_feat(z_liv_seq + self.attn_liver_rev(z_liv_seq, q_liv, q_liv)[0]).transpose(1, 2).view_as(z)

        q_tum = self.query_tumor.repeat(b, 1, 1)
        q_tum = self.norm_tum_q(q_tum + self.attn_tumor_sa(q_tum, q_tum, q_tum)[0])
        q_tum = self.norm_tum_q(q_tum + self.attn_tumor_ca(q_tum, z_tum_seq, z_tum_seq)[0])
        z_tum_refined = self.norm_tum_feat(z_tum_seq + self.attn_tumor_rev(z_tum_seq, q_tum, q_tum)[0]).transpose(1, 2).view_as(z)

        ref_liver = self.prm_liver(z_liv_refined, [s3, s2, s1], x, init_liver)
        ref_tumor = self.prm_tumor(z_tum_refined, [s3, s2, s1], x, init_tumor)

        liv_p64, tum_p64 = ref_liver["p64"], ref_tumor["p64"]
        pred_liver_mask = liv_p64[:, 0:1]
        pred_tumor_mask = tum_p64[:, 0:1]
        subtypes = self.subtype_head(ref_tumor["last_feat"])

        full_seg = torch.cat([-pred_liver_mask, pred_liver_mask - pred_tumor_mask, subtypes + pred_tumor_mask], dim=1)
        z_pool = self.pool(z).flatten(1)
        return {
            "seg_logits": full_seg,
            "pred_liver_mask": pred_liver_mask,
            "pred_tumor_mask": pred_tumor_mask,
            "cls_logits": self.cls_head(z_pool),
            "tumor_burden": self.burden_head(z_pool),
            "z": z,
        }
