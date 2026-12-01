"""3D CT volume preprocessing utilities for LiMT blind liver-ROI extraction and label mapping."""

from typing import List, Tuple
import cv2
import numpy as np
import scipy.ndimage as ndimage

RAW_TO_CONTIGUOUS = {
    0: 0,  # Background
    1: 1,  # Liver parenchyma
    2: 2,  # Hepatic Cyst
    4: 3,  # Cavernous Hemangioma
    3: 4,  # Hepatic Metastasis
    6: 5,  # Hepatocellular Carcinoma (HCC)
}

CONTIGUOUS_TO_NAME = {
    0: "Background",
    1: "Liver",
    2: "Cyst",
    3: "Hemangioma",
    4: "Metastasis",
    5: "HCC",
}


def map_raw_seg_to_contiguous(seg_array: np.ndarray) -> np.ndarray:
    """Map raw ITK-SNAP segmentation labels to contiguous indices [0..5]."""
    out = np.zeros_like(seg_array, dtype=np.int64)
    for raw_val, cont_val in RAW_TO_CONTIGUOUS.items():
        out[seg_array == raw_val] = cont_val
    return out


def get_liver_bbox(seg_mask: np.ndarray, margin: int = 15) -> List[int]:
    """Return [min_z, max_z, min_y, max_y, min_x, max_x] around foreground mask > 0."""
    pos = np.where(seg_mask > 0)
    if len(pos[0]) == 0:
        return [0, seg_mask.shape[0], 0, seg_mask.shape[1], 0, seg_mask.shape[2]]

    min_z, max_z = int(pos[0].min()), int(pos[0].max())
    min_y, max_y = int(pos[1].min()), int(pos[1].max())
    min_x, max_x = int(pos[2].min()), int(pos[2].max())

    min_z = max(0, min_z - margin)
    max_z = min(seg_mask.shape[0], max_z + margin + 1)
    min_y = max(0, min_y - margin)
    max_y = min(seg_mask.shape[1], max_y + margin + 1)
    min_x = max(0, min_x - margin)
    max_x = min(seg_mask.shape[2], max_x + margin + 1)
    return [min_z, max_z, min_y, max_y, min_x, max_x]


def apply_clahe_3d(
    vol: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply slice-wise 2D CLAHE along axial dimension on a [0, 1] normalized 3D volume."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    out = np.zeros_like(vol, dtype=np.float32)
    for z in range(vol.shape[0]):
        slice_uint8 = np.clip(vol[z] * 255.0, 0, 255).astype(np.uint8)
        out[z] = clahe.apply(slice_uint8).astype(np.float32) / 255.0
    return out


def crop_liver_roi_3d(
    vol_hwd: np.ndarray,
    pred_liver_hwd: np.ndarray,
    res_3d: int = 128,
    margin: int = 15,
    hu_min: float = -100.0,
    hu_max: float = 250.0,
) -> Tuple[np.ndarray, List[int], Tuple[int, int, int]]:
    """
    Extract a blind predicted-liver ROI crop (zero GT leakage), apply HU windowing + CLAHE,
    and resample to (res_3d, res_3d, res_3d) for the 3D contextual diagnosis stream.
    """
    liv_zyx = np.transpose(pred_liver_hwd, (2, 1, 0))
    ct_zyx = np.transpose(vol_hwd, (2, 1, 0))
    bbox = get_liver_bbox(liv_zyx, margin=margin)
    min_z, max_z, min_y, max_y, min_x, max_x = bbox

    ct_crop = ct_zyx[min_z:max_z, min_y:max_y, min_x:max_x]
    ct_norm = np.clip(ct_crop, hu_min, hu_max)
    ct_norm = (ct_norm - hu_min) / (hu_max - hu_min)
    ct_clahe = apply_clahe_3d(ct_norm)
    factors = [res_3d / ct_clahe.shape[i] for i in range(3)]
    ct_3d = ndimage.zoom(ct_clahe, factors, order=1, prefilter=False).astype(np.float32)
    return ct_3d, bbox, ct_crop.shape
