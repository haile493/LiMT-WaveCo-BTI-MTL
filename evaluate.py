"""
Validation-Calibrated Evaluation of WaveCo-BTI-MTL on LiMT (Fold 3 -> Fold 4 Test, N=30).

Pipeline:
1. High-resolution 2D & 2.5D BTI-gated axial streams (`WaveCoBTISegNet` + `WaveCoBTICoSegNet`)
2. Blind predicted-liver 128^3 3D contextual diagnosis branch (`Contextual3DDiagnosisNet`,
   cropped strictly from predicted liver ROI with zero ground-truth leakage)
3. Strict Fold 3 validation calibration of fusion weights and thresholds, followed by
   single-pass evaluation on held-out Test Set (Fold 4).
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.volume_utils import crop_liver_roi_3d
from models.axial_streams import WaveCoBTICoSegNet, WaveCoBTISegNet
from models.contextual_3d_cls import Contextual3DDiagnosisNet
from utils.metrics_3d import (
    compute_asd_hd95,
    compute_binary_metrics_3d,
    postprocess_3d_liver,
    postprocess_3d_tumor,
)

CLASS_NAMES = ["Liver (0)", "Cyst (1)", "Hemangioma (2)", "Metastasis (3)", "HCC (4)"]


def infer_case_all_streams(
    fname: str,
    data_dir: str,
    m1: WaveCoBTISegNet,
    m2: WaveCoBTICoSegNet,
    m3d: Optional[Contextual3DDiagnosisNet],
    device: torch.device,
    res_3d: int = 128,
) -> Dict:
    """Run all enabled streams strictly without ground-truth mask leakage."""
    vol_obj = nib.load(os.path.join(data_dir, "ct", fname))
    vol = vol_obj.get_fdata().astype(np.float32)
    zooms = vol_obj.header.get_zooms()[:3]
    seg = nib.load(os.path.join(data_dir, "seg", fname.replace("volume_", "segmentation_"))).get_fdata()
    h, w, d = vol.shape

    clipped = np.clip(vol, -100.0, 250.0)
    norm01 = ((clipped + 100.0) / 350.0).astype(np.float32)
    s256 = np.stack([cv2.resize(norm01[:, :, z], (256, 256), interpolation=cv2.INTER_LINEAR) for z in range(d)], axis=0)

    mean1 = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
    std1 = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)
    u8 = (s256 * 255.0).astype(np.uint8).astype(np.float32)
    inp1 = torch.from_numpy((np.repeat(u8[:, None, :, :], 3, axis=1) - mean1) / std1)

    idx_p = np.clip(np.arange(d) - 1, 0, d - 1)
    idx_n = np.clip(np.arange(d) + 1, 0, d - 1)
    mean2 = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std2 = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    inp2 = torch.from_numpy((np.stack([s256[idx_p], s256, s256[idx_n]], axis=1) - mean2) / std2)

    p1_l, p2_l, c1_l, c2_l = [], [], [], []
    with torch.no_grad():
        for s in range(0, d, 64):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                o1 = m1(inp1[s : s + 64].to(device))
                o2 = m2(inp2[s : s + 64].to(device))
            p1_l.append(torch.sigmoid(o1["seg_logits"].float()).cpu())
            p2_l.append(torch.sigmoid(o2["seg_logits"].float()).cpu())
            c1_l.append(torch.sigmoid(o1["cls_logits"].float())[:, 1].cpu())
            c2_l.append(torch.sigmoid(o2["primary_cls"].float())[:, 1].cpu())

    p1_orig = F.interpolate(torch.cat(p1_l, dim=0), size=(h, w), mode="bilinear", align_corners=False).numpy()
    p2_orig = F.interpolate(torch.cat(p2_l, dim=0), size=(h, w), mode="bilinear", align_corners=False).numpy()

    p1_liv = np.transpose(p1_orig[:, 0], (1, 2, 0))
    p1_tum = np.transpose(p1_orig[:, 1], (1, 2, 0))
    p2_liv = np.transpose(p2_orig[:, 0], (1, 2, 0))
    p2_tum = np.transpose(p2_orig[:, 1], (1, 2, 0))

    pred_liv_init = postprocess_3d_liver(((0.4 * p1_liv + 0.6 * p2_liv) >= 0.50).astype(np.uint8))

    if m3d is not None:
        ct_3d, bbox, crop_shape = crop_liver_roi_3d(vol, pred_liv_init, res_3d=res_3d, margin=15)
        min_z, max_z, min_y, max_y, min_x, max_x = bbox
        with torch.no_grad():
            out3d = m3d(torch.from_numpy(ct_3d[None, None]).to(device))
            cls_logits_3d = out3d["cls_logits"][0].cpu().numpy()
            p3d_tum_crop_t = F.interpolate(
                out3d["tumor_prob"].float().cpu(), size=crop_shape, mode="trilinear", align_corners=False
            )[0, 0].numpy()

        p3d_tum_zyx = np.zeros((d, w, h), dtype=np.float32)
        p3d_tum_zyx[min_z:max_z, min_y:max_y, min_x:max_x] = p3d_tum_crop_t
        p3d_tum = np.transpose(p3d_tum_zyx, (2, 1, 0))
    else:
        cls_logits_3d = None
        p3d_tum = np.zeros_like(p1_tum, dtype=np.float32)

    return {
        "case": fname,
        "zooms": zooms,
        "p1_liv": p1_liv,
        "p1_tum": p1_tum,
        "p2_liv": p2_liv,
        "p2_tum": p2_tum,
        "p3d_tum": p3d_tum,
        "c1": torch.cat(c1_l, dim=0).numpy(),
        "c2": torch.cat(c2_l, dim=0).numpy(),
        "cls_logits_3d": cls_logits_3d,
        "gt_liver": (seg >= 1).astype(np.uint8),
        "gt_tumor": (seg >= 2).astype(np.uint8),
    }


def predict_from_cache(
    item: Dict,
    w1: float,
    w2: float,
    w3d: float,
    tum_th: float,
    liv_gate: float = 0.35,
    cls_gate_th: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    p_liv = 0.4 * item["p1_liv"] + 0.6 * item["p2_liv"]
    p_tum = w1 * item["p1_tum"] + w2 * item["p2_tum"] + w3d * item["p3d_tum"]

    if cls_gate_th > 0:
        cz = 0.5 * item["c1"] + 0.5 * item["c2"]
        scale_z = np.where(cz >= cls_gate_th, 1.0, cz / (cls_gate_th + 1e-6)).astype(np.float32)
        p_tum = p_tum * scale_z[None, None, :]

    pred_liv = postprocess_3d_liver((p_liv >= 0.50).astype(np.uint8))
    pred_tum = postprocess_3d_tumor(((p_tum >= tum_th) & (p_liv >= liv_gate)).astype(np.uint8), pred_liv)
    return pred_liv, pred_tum


def calibrate_on_val(val_items: List[Dict]) -> Tuple[float, float, float, float, float]:
    """Grid search fusion weights and thresholds strictly on Fold 3 validation set."""
    best_cfg = (0.65, 0.35, 0.0, 0.50, 0.0)
    best_tum_dice = -1.0

    weight_grid = [
        (0.65, 0.35, 0.00),
        (0.55, 0.35, 0.10),
        (0.50, 0.35, 0.15),
        (0.60, 0.40, 0.00),
        (0.75, 0.25, 0.00),
        (1.00, 0.00, 0.00),
        (0.00, 1.00, 0.00),
    ]
    for w1, w2, w3d in weight_grid:
        for tum_th in [0.40, 0.45, 0.50, 0.55]:
            for cls_gate in [0.0, 0.15, 0.25]:
                tum_dices, liv_dices = [], []
                for item in val_items:
                    pred_liv, pred_tum = predict_from_cache(item, w1, w2, w3d, tum_th, 0.35, cls_gate)
                    ld, _, _, _ = compute_binary_metrics_3d(pred_liv, item["gt_liver"])
                    liv_dices.append(ld)
                    if item["gt_tumor"].sum() > 0:
                        td, _, _, _ = compute_binary_metrics_3d(pred_tum, item["gt_tumor"])
                        tum_dices.append(td)
                mean_tum = float(np.mean(tum_dices))
                mean_liv = float(np.mean(liv_dices))
                if mean_tum > best_tum_dice and mean_liv >= 93.5:
                    best_tum_dice = mean_tum
                    best_cfg = (w1, w2, w3d, tum_th, cls_gate)
    print(f"[Fold 3 Calibration] Best w=({best_cfg[0]:.2f}, {best_cfg[1]:.2f}, {best_cfg[2]:.2f}), "
          f"tum_th={best_cfg[3]:.2f}, cls_gate={best_cfg[4]:.2f} -> Val Tumor Dice={best_tum_dice:.2f}%")
    return best_cfg


def calibrate_cls_thresholds(val_probs: np.ndarray, val_targets: np.ndarray) -> List[float]:
    ths = []
    for c in range(val_targets.shape[1]):
        best_t, best_f1 = 0.50, -1.0
        for t in np.arange(0.15, 0.85, 0.02):
            f1 = f1_score(val_targets[:, c], (val_probs[:, c] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(round(t, 2))
        ths.append(best_t)
    return ths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate WaveCo-BTI-MTL on LiMT Fold 4 Test Set.")
    parser.add_argument("--data_dir", type=str, default="data/LiMT Dataset", help="LiMT NIfTI directory")
    parser.add_argument("--splits_csv", type=str, default="data/limt_splits.csv", help="Path to limt_splits.csv")
    parser.add_argument("--ckpt_2d", type=str, default="checkpoints/best_waveco_bti_seg.pth", help="2D BTI stream weights")
    parser.add_argument("--ckpt_25d", type=str, default="checkpoints/best_waveco_bti_coseg_waveattn.pth", help="2.5D BTI stream weights")
    parser.add_argument("--ckpt_cls_3d", type=str, default="checkpoints/best_contextual_3d_cls_128.pth", help="128^3 contextual 3D weights")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to write evaluation CSVs")
    parser.add_argument("--skip_cls", action="store_true", help="Skip blind predicted-liver 128^3 classification branch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Evaluating WaveCo-BTI-MTL on LiMT ({device}) ===")
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.splits_csv)
    val_df = df[df["split_3way"] == "val"].reset_index(drop=True)
    test_df = df[df["split_3way"] == "test"].reset_index(drop=True)

    m1 = WaveCoBTISegNet(pretrained=False).to(device).eval()
    ck1 = torch.load(args.ckpt_2d, map_location=device, weights_only=False)
    m1.load_state_dict(ck1["model_state_dict"] if "model_state_dict" in ck1 else ck1)

    m2 = WaveCoBTICoSegNet(pretrained=False).to(device).eval()
    ck2 = torch.load(args.ckpt_25d, map_location=device, weights_only=False)
    m2.load_state_dict(ck2["model_state_dict"] if "model_state_dict" in ck2 else ck2)

    m3d: Optional[Contextual3DDiagnosisNet] = None
    ck3d: Dict = {}
    res_3d = 128
    if not args.skip_cls and args.ckpt_cls_3d and os.path.exists(args.ckpt_cls_3d):
        ck3d = torch.load(args.ckpt_cls_3d, map_location=device, weights_only=False)
        res_3d = int(ck3d.get("resolution", 128))
        m3d = Contextual3DDiagnosisNet(in_channels=1, num_seg_classes=6, num_cls_classes=5, base_channels=24).to(device).eval()
        m3d.load_state_dict(ck3d["model_state_dict"] if "model_state_dict" in ck3d else ck3d)

    val_items = [
        infer_case_all_streams(row["Filename"], args.data_dir, m1, m2, m3d, device, res_3d)
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Val Fold 3 Inference")
    ]
    w1, w2, w3d, tum_th, cls_gate = calibrate_on_val(val_items)

    test_items = [
        infer_case_all_streams(row["Filename"], args.data_dir, m1, m2, m3d, device, res_3d)
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Test Fold 4 Inference")
    ]

    case_records = []
    liver_dices, liver_jaccs, liver_asds, liver_hd95s = [], [], [], []
    tumor_dices, tumor_jaccs, tumor_sens, tumor_prec, tumor_asds, tumor_hd95s = [], [], [], [], [], []
    normal_fp_vox = []

    for item in test_items:
        pred_liv, pred_tum = predict_from_cache(item, w1, w2, w3d, tum_th, 0.35, cls_gate)
        gt_liv, gt_tum, zooms = item["gt_liver"], item["gt_tumor"], item["zooms"]

        ld, lj, _, _ = compute_binary_metrics_3d(pred_liv, gt_liv)
        la, lh = compute_asd_hd95(pred_liv, gt_liv, zooms)
        liver_dices.append(ld)
        liver_jaccs.append(lj)
        liver_asds.append(la)
        liver_hd95s.append(lh)

        has_tum = gt_tum.sum() > 0
        if has_tum:
            td, tj, ts, tp = compute_binary_metrics_3d(pred_tum, gt_tum)
            ta, th = compute_asd_hd95(pred_tum, gt_tum, zooms)
            tumor_dices.append(td)
            tumor_jaccs.append(tj)
            tumor_sens.append(ts)
            tumor_prec.append(tp)
            tumor_asds.append(ta)
            tumor_hd95s.append(th)
        else:
            fp = int(pred_tum.sum())
            normal_fp_vox.append(fp)
            td = 100.0 if fp == 0 else 0.0
            tj = 100.0 if fp == 0 else 0.0
            ts, tp, ta, th = np.nan, np.nan, np.nan, np.nan

        case_records.append({
            "case": item["case"],
            "has_tumor": bool(has_tum),
            "liver_dice": ld,
            "liver_jaccard": lj,
            "liver_asd_mm": la,
            "liver_hd95_mm": lh,
            "tumor_dice": td,
            "tumor_jaccard": tj,
            "tumor_sensitivity": ts,
            "tumor_precision": tp,
            "tumor_asd_mm": ta,
            "tumor_hd95_mm": th,
        })

    print("\n" + "=" * 82)
    print(" WAVECO-BTI-MTL HELD-OUT TEST RESULTS (FOLD 4, N=30)")
    print("=" * 82)
    print(f"LIVER 3D -> Dice: {np.mean(liver_dices):.2f}% | IoU: {np.mean(liver_jaccs):.2f}% | ASD: {np.mean(liver_asds):.2f} mm | HD95: {np.mean(liver_hd95s):.2f} mm")
    print(f"TUMOR 3D -> Dice: {np.mean(tumor_dices):.2f}% | IoU: {np.mean(tumor_jaccs):.2f}% | Sens: {np.mean(tumor_sens):.2f}% | Prec: {np.mean(tumor_prec):.2f}% | ASD: {np.mean(tumor_asds):.2f} mm | HD95: {np.mean(tumor_hd95s):.2f} mm")
    print(f"HEALTHY  -> {sum(v == 0 for v in normal_fp_vox)}/{len(normal_fp_vox)} FP-free (Mean FP: {np.mean(normal_fp_vox):.1f} vox)")

    if m3d is not None:
        val_probs = 1.0 / (1.0 + np.exp(-np.stack([x["cls_logits_3d"] for x in val_items], axis=0)))
        val_targets = val_df[["0", "1", "2", "3", "4"]].values.astype(int)
        cal_ths = ck3d.get("val_per_class_thresholds", calibrate_cls_thresholds(val_probs, val_targets))

        test_probs = 1.0 / (1.0 + np.exp(-np.stack([x["cls_logits_3d"] for x in test_items], axis=0)))
        test_targets = test_df[["0", "1", "2", "3", "4"]].values.astype(int)
        preds_cal = np.column_stack([(test_probs[:, c] >= cal_ths[c]).astype(int) for c in range(5)])

        hamming_acc = float((test_targets == preds_cal).mean() * 100.0)
        macro_rec = float(recall_score(test_targets, preds_cal, average="macro", zero_division=0) * 100.0)
        macro_f1 = float(f1_score(test_targets, preds_cal, average="macro", zero_division=0) * 100.0)
        macro_auc = float(np.mean([roc_auc_score(test_targets[:, c], test_probs[:, c]) * 100.0 for c in range(5)]))
        macro_ap = float(np.mean([average_precision_score(test_targets[:, c], test_probs[:, c]) * 100.0 for c in range(5)]))
        print(f"CLS 128^3 -> ROC-AUC: {macro_auc:.2f}% | PR-AUC: {macro_ap:.2f}% | Acc: {hamming_acc:.2f}% | Rec: {macro_rec:.2f}% | Macro F1: {macro_f1:.2f}%")

    pd.DataFrame(case_records).to_csv(os.path.join(args.output_dir, "waveco_bti_per_case_test_results.csv"), index=False)


if __name__ == "__main__":
    main()
