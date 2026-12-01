"""3D Co-Seg residual block and region-aware prompt encoder for contextual 3D liver ROI analysis."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    """Residual 3D Convolutional Block with InstanceNorm3d and LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)

        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(0.01, inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act2(out + res)


class RPEncoder3D(nn.Module):
    """3D Region-Aware Prompt Encoder with canonical 8^3 token pooling for multi-resolution inputs."""

    def __init__(self, in_channels: int = 1, embed_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.downsample = nn.Sequential(
            nn.Conv3d(in_channels, embed_dim // 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(embed_dim // 4, affine=True),
            nn.GELU(),
            nn.Conv3d(embed_dim // 4, embed_dim // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(embed_dim // 2, affine=True),
            nn.GELU(),
            nn.Conv3d(embed_dim // 2, embed_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm3d(embed_dim, affine=True),
            nn.GELU(),
            nn.Conv3d(embed_dim, embed_dim, kernel_size=1, bias=True),
        )
        self.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm_sa = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm_ca = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)

    def forward(self, mask_logits: torch.Tensor, z_embed: torch.Tensor) -> torch.Tensor:
        b, c, d_z, h_z, w_z = z_embed.shape
        m = self.downsample(mask_logits)

        if (d_z, h_z, w_z) != (8, 8, 8):
            m_tok_grid = F.adaptive_avg_pool3d(m, (8, 8, 8))
            z_tok_grid = F.adaptive_avg_pool3d(z_embed, (8, 8, 8))
            gt_d, gt_h, gt_w = 8, 8, 8
        else:
            m_tok_grid = m
            z_tok_grid = z_embed
            gt_d, gt_h, gt_w = d_z, h_z, w_z

        m_tokens = m_tok_grid.flatten(2).permute(0, 2, 1)
        z_tokens = z_tok_grid.flatten(2).permute(0, 2, 1)

        sa_out, _ = self.self_attn(m_tokens, m_tokens, m_tokens)
        m_tokens = self.norm_sa(m_tokens + sa_out)

        ca_out, _ = self.cross_attn(m_tokens, z_tokens, z_tokens)
        prompt_tokens = self.norm_ca(m_tokens + ca_out)
        prompt_tokens = self.norm_ffn(prompt_tokens + self.ffn(prompt_tokens))

        g_prompt = prompt_tokens.permute(0, 2, 1).view(b, c, gt_d, gt_h, gt_w)
        if (d_z, h_z, w_z) != (8, 8, 8):
            g_prompt = F.interpolate(g_prompt, size=(d_z, h_z, w_z), mode="trilinear", align_corners=False)
        return g_prompt
