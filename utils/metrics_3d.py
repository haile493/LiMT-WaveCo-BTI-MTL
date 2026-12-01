"""3D volumetric segmentation post-processing and surface/overlap evaluation metrics."""

from typing import Tuple
import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    generate_binary_structure,
    label,
)


def compute_3d_surface_distances(
    result: np.ndarray,
    reference: np.ndarray,
    voxelspacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray]:
    result = np.atleast_1d(result.astype(bool))
    reference = np.atleast_1d(reference.astype(bool))
    if result.sum() == 0 or reference.sum() == 0:
        return np.array([np.nan]), np.array([np.nan])

    footprint = generate_binary_structure(3, 1)
    result_border = result ^ binary_erosion(result, structure=footprint, iterations=1)
    reference_border = reference ^ binary_erosion(reference, structure=footprint, iterations=1)

    dt_ref = distance_transform_edt(~reference_border, sampling=voxelspacing)
    dt_res = distance_transform_edt(~result_border, sampling=voxelspacing)
    return dt_ref[result_border], dt_res[reference_border]


def compute_asd_hd95(
    result: np.ndarray,
    reference: np.ndarray,
    voxelspacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[float, float]:
    if result.sum() == 0 and reference.sum() == 0:
        return 0.0, 0.0
    if result.sum() == 0 or reference.sum() == 0:
        return 20.0, 50.0
    sds1, sds2 = compute_3d_surface_distances(result, reference, voxelspacing)
    if np.isnan(sds1).any() or np.isnan(sds2).any():
        return 20.0, 50.0
    all_dists = np.concatenate([sds1, sds2])
    return float(np.mean(all_dists)), float(np.percentile(all_dists, 95))


def compute_binary_metrics_3d(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Tuple[float, float, float, float]:
    pred = (pred_mask > 0).astype(bool)
    gt = (gt_mask > 0).astype(bool)

    inter = int(np.logical_and(pred, gt).sum())
    sum_pred = int(pred.sum())
    sum_gt = int(gt.sum())

    if sum_gt == 0:
        val = 100.0 if sum_pred == 0 else 0.0
        return val, val, val, val

    dice = (2.0 * inter / (sum_pred + sum_gt)) * 100.0
    union = sum_pred + sum_gt - inter
    jaccard = (inter / union) * 100.0 if union > 0 else 0.0
    sens = (inter / sum_gt) * 100.0
    prec = (inter / sum_pred) * 100.0 if sum_pred > 0 else 0.0
    return float(dice), float(jaccard), float(sens), float(prec)


def postprocess_3d_liver(liver_3d: np.ndarray) -> np.ndarray:
    """Keep largest 3D connected component for predicted liver parenchyma."""
    lbl, num = label(liver_3d)
    if num == 0:
        return liver_3d.astype(np.uint8)
    counts = np.bincount(lbl.flat)
    counts[0] = 0
    return (lbl == counts.argmax()).astype(np.uint8)


def postprocess_3d_tumor(tumor_3d: np.ndarray, liver_3d: np.ndarray, min_size: int = 5) -> np.ndarray:
    """Constrain predicted tumor voxels inside the liver mask and remove noise components < min_size."""
    tumor_inside = (tumor_3d > 0) & (liver_3d > 0)
    lbl, num = label(tumor_inside)
    if num == 0:
        return tumor_inside.astype(np.uint8)
    counts = np.bincount(lbl.flat)
    valid = np.zeros_like(tumor_inside, dtype=np.uint8)
    for c_id in range(1, num + 1):
        if counts[c_id] >= min_size:
            valid[lbl == c_id] = 1
    return valid
