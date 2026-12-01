"""In-RAM cached 2D/2.5D slice dataset and 3D NIfTI split preloader for WaveCo-BTI-MTL."""

import os
import random
from typing import Dict, List

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class CachedLiMTSliceDataset(Dataset):
    """Caches 256x256 uint8 PNG slices and masks in RAM for high-throughput fine-tuning."""

    def __init__(
        self,
        slices_dir: str = "data/LiMT_Slices",
        split: str = "train",
        mode: str = "2d",
        is_train: bool = True,
    ):
        self.mode = mode
        self.is_train = is_train
        meta = pd.read_csv(os.path.join(slices_dir, "slices_meta.csv"))
        self.df = meta[meta["split"] == split].reset_index(drop=True)

        img_dir = os.path.join(slices_dir, "images")
        seg_dir = os.path.join(slices_dir, "masks")

        self.imgs: Dict[str, np.ndarray] = {}
        self.segs: Dict[str, np.ndarray] = {}
        for _, row in self.df.iterrows():
            sid = row["slice_id"]
            self.imgs[sid] = np.array(Image.open(os.path.join(img_dir, f"{sid}.png")).convert("L"), dtype=np.uint8)
            self.segs[sid] = np.array(Image.open(os.path.join(seg_dir, f"{sid}.png")).convert("L"), dtype=np.uint8)

        self.sam_mean = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(3, 1, 1) / 255.0
        self.sam_std = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(3, 1, 1) / 255.0
        self.im_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.im_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        case_id = row["case_id"]
        z = int(row["slice_idx"])
        total_z = int(row["total_slices"])
        sid = row["slice_id"]

        seg_arr = self.segs[sid]
        if self.mode == "2d":
            img_pil = Image.fromarray(self.imgs[sid], mode="L")
            seg_pil = Image.fromarray(seg_arr, mode="L")
            if self.is_train:
                if random.random() > 0.5:
                    img_pil, seg_pil = TF.hflip(img_pil), TF.hflip(seg_pil)
                if random.random() > 0.5:
                    img_pil, seg_pil = TF.vflip(img_pil), TF.vflip(seg_pil)
                if random.random() > 0.3:
                    angle = random.uniform(-15.0, 15.0)
                    img_pil = TF.rotate(img_pil, angle, interpolation=TF.InterpolationMode.BILINEAR)
                    seg_pil = TF.rotate(seg_pil, angle, interpolation=TF.InterpolationMode.NEAREST)
            t_c = TF.to_tensor(img_pil).repeat(3, 1, 1)
            img_norm = (t_c - self.sam_mean) / self.sam_std
            seg_final = np.array(seg_pil, dtype=np.uint8)
        else:
            zp = max(0, z - 1)
            zn = min(total_z - 1, z + 1)
            ip = Image.fromarray(self.imgs[f"{case_id}_z{zp:03d}"], mode="L")
            ic = Image.fromarray(self.imgs[sid], mode="L")
            in_ = Image.fromarray(self.imgs[f"{case_id}_z{zn:03d}"], mode="L")
            seg_pil = Image.fromarray(seg_arr, mode="L")
            if self.is_train:
                if random.random() > 0.5:
                    ip, ic, in_, seg_pil = TF.hflip(ip), TF.hflip(ic), TF.hflip(in_), TF.hflip(seg_pil)
                if random.random() > 0.5:
                    ip, ic, in_, seg_pil = TF.vflip(ip), TF.vflip(ic), TF.vflip(in_), TF.vflip(seg_pil)
                if random.random() > 0.3:
                    angle = random.uniform(-15.0, 15.0)
                    ip = TF.rotate(ip, angle, interpolation=TF.InterpolationMode.BILINEAR)
                    ic = TF.rotate(ic, angle, interpolation=TF.InterpolationMode.BILINEAR)
                    in_ = TF.rotate(in_, angle, interpolation=TF.InterpolationMode.BILINEAR)
                    seg_pil = TF.rotate(seg_pil, angle, interpolation=TF.InterpolationMode.NEAREST)
            t_25d = torch.cat([TF.to_tensor(ip), TF.to_tensor(ic), TF.to_tensor(in_)], dim=0)
            img_norm = (t_25d - self.im_mean) / self.im_std
            seg_final = np.array(seg_pil, dtype=np.uint8)

        liv_mask = (seg_final >= 1).astype(np.float32)
        tum_mask = (seg_final >= 2).astype(np.float32)
        plab = torch.tensor([float(liv_mask.sum() > 0), float(tum_mask.sum() > 0)], dtype=torch.float32)

        return {
            "img": img_norm,
            "liver": torch.from_numpy(liv_mask).unsqueeze(0),
            "tumor": torch.from_numpy(tum_mask).unsqueeze(0),
            "plab": plab,
        }


def preload_3d_split(
    data_dir: str = "data/LiMT Dataset",
    splits_csv: str = "data/limt_splits.csv",
    split_name: str = "val",
) -> List[Dict]:
    """Preload 256x256 inputs and native 3D GT masks for exact volumetric validation."""
    df = pd.read_csv(splits_csv)
    sub_df = df[df["split_3way"] == split_name].reset_index(drop=True)

    mean1 = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
    std1 = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)
    mean2 = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std2 = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    cases = []
    for _, row in sub_df.iterrows():
        fname = row["Filename"]
        seg = nib.load(os.path.join(data_dir, "seg", fname.replace("volume_", "segmentation_"))).get_fdata()
        vol = nib.load(os.path.join(data_dir, "ct", fname)).get_fdata()
        h, w, d = vol.shape

        clipped = np.clip(vol, -100.0, 250.0)
        norm01 = ((clipped + 100.0) / 350.0).astype(np.float32)
        s256 = np.stack([cv2.resize(norm01[:, :, z], (256, 256), interpolation=cv2.INTER_LINEAR) for z in range(d)], axis=0)

        u8 = (s256 * 255.0).astype(np.uint8).astype(np.float32)
        inp1 = (np.repeat(u8[:, None, :, :], 3, axis=1) - mean1) / std1

        idx_p = np.clip(np.arange(d) - 1, 0, d - 1)
        idx_n = np.clip(np.arange(d) + 1, 0, d - 1)
        inp2 = (np.stack([s256[idx_p], s256, s256[idx_n]], axis=1) - mean2) / std2

        cases.append({
            "case": fname,
            "H": h,
            "W": w,
            "D": d,
            "inp1": torch.from_numpy(inp1).half(),
            "inp2": torch.from_numpy(inp2).half(),
            "gt_liver": (seg >= 1).astype(np.uint8),
            "gt_tumor": (seg >= 2).astype(np.uint8),
            "has_tumor": bool((seg >= 2).sum() > 0),
        })
    return cases
