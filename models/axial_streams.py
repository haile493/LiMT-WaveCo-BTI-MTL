"""
High-Resolution 2D and 2.5D Axial Segmentation Streams with Bidirectional Task Interaction
(WaveCoBTISegNet & WaveCoBTICoSegNet) for WaveCo-BTI-MTL.
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from models.bti_gate import BTIUncertaintyTaskGate


class AttentionBlock(nn.Module):
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        psi = self.psi(self.relu(g1 + x1))
        return x * psi


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class WeakMedSAM_SegNet(nn.Module):
    """2D Attention U-Net axial stream with auxiliary slice classification head."""

    def __init__(self, in_channels: int = 3, base_encoder: str = "resnet34", pretrained: bool = True):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.initial = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.cls_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att4 = AttentionBlock(f_g=256, f_l=256, f_int=128)
        self.conv4 = ConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att3 = AttentionBlock(f_g=128, f_l=128, f_int=64)
        self.conv3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att2 = AttentionBlock(f_g=64, f_l=64, f_int=32)
        self.conv2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.att1 = AttentionBlock(f_g=32, f_l=64, f_int=32)
        self.conv1 = ConvBlock(64 + 32, 32)

        self.head_liver = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.head_tumor = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x0 = self.initial(x)
        p0 = self.maxpool(x0)
        x1 = self.layer1(p0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        cls_logits = self.cls_head(self.avgpool(x4).flatten(1))

        d4 = self.up4(x4)
        d4 = self.conv4(torch.cat([self.att4(g=d4, x=x3), d4], dim=1))
        d3 = self.up3(d4)
        d3 = self.conv3(torch.cat([self.att3(g=d3, x=x2), d3], dim=1))
        d2 = self.up2(d3)
        d2 = self.conv2(torch.cat([self.att2(g=d2, x=x1), d2], dim=1))
        d1 = self.up1(d2)
        d1 = self.conv1(torch.cat([self.att1(g=d1, x=x0), d1], dim=1))

        d0 = F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False)
        seg_logits = torch.cat([self.head_liver(d0), self.head_tumor(d0)], dim=1)
        return {"seg_logits": seg_logits, "cls_logits": cls_logits, "latent_feat": x4}


class HaarDWT2D(nn.Module):
    """2D Haar Discrete Wavelet Transform decomposing feature maps into LL + 3 high-frequency bands."""

    def __init__(self):
        super().__init__()
        l = torch.tensor([1.0, 1.0]) / 1.41421356
        h = torch.tensor([-1.0, 1.0]) / 1.41421356
        ll = torch.outer(l, l)
        lh = torch.outer(l, h)
        hl = torch.outer(h, l)
        hh = torch.outer(h, h)
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("filters", filters.float())

    def forward(self, x: torch.Tensor):
        b, c, _, _ = x.shape
        out = F.conv2d(x, self.filters.repeat(c, 1, 1, 1), stride=2, groups=c)
        h2, w2 = out.shape[-2:]
        out = out.view(b, c, 4, h2, w2)
        return out[:, :, 0], out[:, :, 1:].reshape(b, c * 3, h2, w2)


class SOPSegTextureBlock(nn.Module):
    """Second-order bilinear covariance pooling block for tumor texture enhancement."""

    def __init__(self, in_c: int, reduced_c: int = 64):
        super().__init__()
        self.conv_reduce = nn.Sequential(
            nn.Conv2d(in_c, reduced_c, kernel_size=1),
            nn.BatchNorm2d(reduced_c),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(nn.Linear(reduced_c, in_c), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        feat = self.conv_reduce(x)
        r = feat.shape[1]
        flat = feat.view(b, r, -1)
        cov = torch.bmm(flat, flat.transpose(1, 2)) / (h * w)
        diag = torch.diagonal(cov, dim1=1, dim2=2)
        weights = self.fc(diag).view(b, c, 1, 1)
        return x * (1.0 + weights)


class WaveletAttentionGate(nn.Module):
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.conv_high = nn.Sequential(
            nn.Conv2d(f_l * 3, f_int, kernel_size=1),
            nn.BatchNorm2d(f_int),
            nn.ReLU(inplace=True),
        )
        self.w_g = nn.Sequential(nn.Conv2d(f_g, f_int, kernel_size=1), nn.BatchNorm2d(f_int))
        self.w_x = nn.Sequential(nn.Conv2d(f_l, f_int, kernel_size=1), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, kernel_size=1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        _, high = self.dwt(x)
        high_up = F.interpolate(self.conv_high(high), size=x1.shape[2:], mode="bilinear", align_corners=False)
        return x * self.psi(self.relu(g1 + x1 + high_up))


class DoubleConv(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class WeakMedSAM_CoSeg_WaveAttn_Net(nn.Module):
    """2.5D axial stream combining Co-Seg mutual guidance, Haar DWT attention, SOPSeg, and sub-class exploration."""

    def __init__(self, in_channels: int = 3, child_classes: int = 4, pretrained: bool = True):
        super().__init__()
        self.child_classes = child_classes
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.initial = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.sopseg = SOPSegTextureBlock(512, reduced_c=64)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.primary_cls_head = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 2)
        )
        self.subclass_head = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 2 * child_classes + 1)
        )

        self.att4 = WaveletAttentionGate(f_g=256, f_l=256, f_int=128)
        self.att3 = WaveletAttentionGate(f_g=128, f_l=128, f_int=64)
        self.att2 = WaveletAttentionGate(f_g=64, f_l=64, f_int=32)
        self.att1 = WaveletAttentionGate(f_g=32, f_l=64, f_int=32)

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(64 + 32, 32)

        self.liver_stream = nn.Sequential(nn.Conv2d(32, 24, kernel_size=3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.tumor_stream = nn.Sequential(nn.Conv2d(32, 24, kernel_size=3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.liver_to_tumor_gate = nn.Sequential(nn.Conv2d(24, 24, kernel_size=1), nn.Sigmoid())
        self.tumor_to_liver_gate = nn.Sequential(nn.Conv2d(24, 24, kernel_size=1), nn.Sigmoid())

        self.head_liver = nn.Sequential(nn.Conv2d(24, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, kernel_size=1))
        self.head_tumor = nn.Sequential(nn.Conv2d(24, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, kernel_size=1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x0 = self.initial(x)
        p0 = self.maxpool(x0)
        x1 = self.layer1(p0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x4_sop = self.sopseg(x4)
        feat_pool = self.avgpool(x4_sop).flatten(1)
        p_cls = self.primary_cls_head(feat_pool)
        s_cls = self.subclass_head(feat_pool)

        d4 = self.up4(x4_sop)
        d4 = self.conv4(torch.cat([self.att4(g=d4, x=x3), d4], dim=1))
        d3 = self.up3(d4)
        d3 = self.conv3(torch.cat([self.att3(g=d3, x=x2), d3], dim=1))
        d2 = self.up2(d3)
        d2 = self.conv2(torch.cat([self.att2(g=d2, x=x1), d2], dim=1))
        d1 = self.up1(d2)
        d1 = self.conv1(torch.cat([self.att1(g=d1, x=x0), d1], dim=1))

        f_shared = F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False)
        f_liv = self.liver_stream(f_shared)
        f_tum = self.tumor_stream(f_shared)

        f_tum_guided = f_tum * self.liver_to_tumor_gate(f_liv)
        f_liv_guided = f_liv + 0.5 * (f_tum * self.tumor_to_liver_gate(f_tum))

        seg_logits = torch.cat([self.head_liver(f_liv_guided), self.head_tumor(f_tum_guided)], dim=1)
        return {"seg_logits": seg_logits, "primary_cls": p_cls, "subclass_cls": s_cls, "latent_feat": x4_sop}


class WaveCoBTISegNet(nn.Module):
    """2D axial Attention-U-Net stream equipped with BTIUncertaintyTaskGate."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.backbone_net = WeakMedSAM_SegNet(pretrained=pretrained)
        self.bti_gate = BTIUncertaintyTaskGate(dims=2, feat_channels=0, init_cls_scale=0.5)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone_net(x)
        seg_raw = out["seg_logits"]
        logit_liv = seg_raw[:, 0:1]
        logit_tum_gated = self.bti_gate(seg_raw[:, 1:2], out["cls_logits"][:, 1:2])
        return {
            "seg_logits": torch.cat([logit_liv, logit_tum_gated], dim=1),
            "seg_logits_raw": seg_raw,
            "cls_logits": out["cls_logits"],
            "latent_feat": out["latent_feat"],
        }


class WaveCoBTICoSegNet(nn.Module):
    """2.5D axial Wavelet-CoSeg-SOPSeg stream equipped with BTIUncertaintyTaskGate."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.backbone_net = WeakMedSAM_CoSeg_WaveAttn_Net(pretrained=pretrained)
        self.bti_gate = BTIUncertaintyTaskGate(dims=2, feat_channels=0, init_cls_scale=0.5)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.backbone_net(x)
        seg_raw = out["seg_logits"]
        logit_liv = seg_raw[:, 0:1]
        logit_tum_gated = self.bti_gate(seg_raw[:, 1:2], out["primary_cls"][:, 1:2])
        return {
            "seg_logits": torch.cat([logit_liv, logit_tum_gated], dim=1),
            "seg_logits_raw": seg_raw,
            "primary_cls": out["primary_cls"],
            "subclass_cls": out["subclass_cls"],
            "latent_feat": out["latent_feat"],
        }


AxialAttnSegStream = WeakMedSAM_SegNet
AxialWaveCoSegStream = WeakMedSAM_CoSeg_WaveAttn_Net
