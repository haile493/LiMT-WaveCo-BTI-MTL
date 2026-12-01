"""
Preprocess LiMT 3D NIfTI CT volumes into 2D/2.5D axial PNG slices (256x256).
Applies abdominal liver windowing [-100, 250] HU and preserves anatomical/subtype masks.
"""

import argparse
import os
import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm


def window_and_normalize(slice_2d: np.ndarray, hu_min: float = -100.0, hu_max: float = 250.0) -> np.ndarray:
    clipped = np.clip(slice_2d, hu_min, hu_max)
    return ((clipped - hu_min) / (hu_max - hu_min) * 255.0).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 256x256 axial slices from LiMT NIfTI volumes.")
    parser.add_argument("--data_dir", type=str, default="data/LiMT Dataset", help="Directory with ct/ and seg/ subfolders")
    parser.add_argument("--splits_csv", type=str, default="data/limt_splits.csv", help="Path to limt_splits.csv")
    parser.add_argument("--out_dir", type=str, default="data/LiMT_Slices", help="Output slice directory")
    parser.add_argument("--size", type=int, default=256, help="Target square slice size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    img_dir = os.path.join(args.out_dir, "images")
    seg_dir = os.path.join(args.out_dir, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)

    splits_df = pd.read_csv(args.splits_csv)
    print(f"Total cases to process: {len(splits_df)}")

    slice_records = []
    for _, row in tqdm(splits_df.iterrows(), total=len(splits_df), desc="Extracting slices"):
        fname = row["Filename"]
        case_id = os.path.splitext(fname)[0]
        split = row["split_3way"]

        vol_path = os.path.join(args.data_dir, "ct", fname)
        seg_path = os.path.join(args.data_dir, "seg", fname.replace("volume_", "segmentation_"))

        vol = nib.load(vol_path).get_fdata()
        seg = nib.load(seg_path).get_fdata()

        depth = vol.shape[2]
        for z in range(depth):
            slice_vol = vol[:, :, z]
            slice_seg = seg[:, :, z]

            slice_norm = window_and_normalize(slice_vol)
            slice_resized = cv2.resize(slice_norm, (args.size, args.size), interpolation=cv2.INTER_LINEAR)
            seg_resized = cv2.resize(slice_seg.astype(np.uint8), (args.size, args.size), interpolation=cv2.INTER_NEAREST)

            slice_name = f"{case_id}_z{z:03d}"
            cv2.imwrite(os.path.join(img_dir, f"{slice_name}.png"), slice_resized)
            cv2.imwrite(os.path.join(seg_dir, f"{slice_name}.png"), seg_resized)

            slice_records.append({
                "slice_id": slice_name,
                "case_id": case_id,
                "slice_idx": z,
                "total_slices": depth,
                "split": split,
                "has_liver": int((slice_seg >= 1).sum() > 0),
                "has_tumor": int((slice_seg >= 2).sum() > 0),
                "has_cyst": int((slice_seg == 2).sum() > 0),
                "has_hemangioma": int((slice_seg == 4).sum() > 0),
                "has_metastasis": int((slice_seg == 3).sum() > 0),
                "has_hcc": int((slice_seg == 6).sum() > 0 or (slice_seg == 5).sum() > 0),
                "liver_pixels": int((seg_resized >= 1).sum()),
                "tumor_pixels": int((seg_resized >= 2).sum()),
            })

    df_slices = pd.DataFrame(slice_records)
    meta_path = os.path.join(args.out_dir, "slices_meta.csv")
    df_slices.to_csv(meta_path, index=False)
    print(f"Saved metadata for {len(df_slices)} slices to {meta_path}")
    print(df_slices["split"].value_counts())


if __name__ == "__main__":
    main()
