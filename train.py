"""
Training & Fine-Tuning Pipeline for WaveCo-BTI-MTL (2D & 2.5D Axial Streams) on LiMT.

Combines:
1. Bidirectional Task Interaction Gate (`BTIUncertaintyTaskGate`)
2. Volume-Aware Empty-Slice False-Positive Suppression (`VolumeAwareEmptySliceSuppressionLoss`)
3. Teacher-Guided Positive-Region Distillation to preserve small-lesion recall
4. Exact 3D volumetric Tumor Dice model selection across Fold 3 validation cases (N=30)
"""

import argparse
import copy
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.slice_dataset import CachedLiMTSliceDataset, preload_3d_split
from losses.vess_loss import VolumeAwareEmptySliceSuppressionLoss
from models.axial_streams import WaveCoBTICoSegNet, WaveCoBTISegNet
from utils.metrics_3d import postprocess_3d_liver, postprocess_3d_tumor


def set_seed(seed: int = 1337) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_3d_volumes(
    model: nn.Module,
    val_cases: List[Dict],
    device: torch.device,
    mode: str = "2d",
    tum_th: float = 0.50,
    liv_gate: float = 0.35,
) -> Tuple[float, float, float]:
    """Compute Fold 3 3D Liver Dice, Tumor Dice (tumor-bearing), and Normal-Case FP voxels."""
    model.eval()
    liver_dices, tumor_dices, normal_fp_vox = [], [], []
    inp_key = "inp1" if mode == "2d" else "inp2"

    for item in val_cases:
        h, w, d = item["H"], item["W"], item["D"]
        inp = item[inp_key]
        probs_list = []
        for s in range(0, d, 64):
            batch = inp[s : s + 64].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(batch)
            probs_list.append(torch.sigmoid(out["seg_logits"].float()).cpu().numpy())
        probs_256 = np.concatenate(probs_list, axis=0)

        p_orig = F.interpolate(torch.from_numpy(probs_256), size=(h, w), mode="bilinear", align_corners=False).numpy()
        p_liv = np.transpose(p_orig[:, 0], (1, 2, 0))
        p_tum = np.transpose(p_orig[:, 1], (1, 2, 0))

        pred_liv = postprocess_3d_liver((p_liv >= 0.50).astype(np.uint8))
        pred_tum = postprocess_3d_tumor(((p_tum >= tum_th) & (p_liv >= liv_gate)).astype(np.uint8), pred_liv)

        gt_liv = item["gt_liver"]
        inter_l = np.logical_and(pred_liv > 0, gt_liv > 0).sum()
        liver_dices.append(float(200.0 * inter_l / (pred_liv.sum() + gt_liv.sum() + 1e-6)))

        if item["has_tumor"]:
            gt_tum = item["gt_tumor"]
            inter_t = np.logical_and(pred_tum > 0, gt_tum > 0).sum()
            tumor_dices.append(float(200.0 * inter_t / (pred_tum.sum() + gt_tum.sum() + 1e-6)))
        else:
            normal_fp_vox.append(int(pred_tum.sum()))

    return float(np.mean(liver_dices)), float(np.mean(tumor_dices)), float(np.mean(normal_fp_vox))


def finetune_stream(
    mode: str,
    slices_dir: str,
    init_ckpt: Optional[str],
    save_ckpt: str,
    val_cases: List[Dict],
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
) -> Tuple[float, float]:
    print(f"\n==================================================================")
    print(f" Training WaveCo-BTI-MTL ({mode.upper()} stream) -> {save_ckpt}")
    print(f"==================================================================")

    train_ds = CachedLiMTSliceDataset(slices_dir=slices_dir, split="train", mode=mode, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

    has_init = init_ckpt is not None and os.path.exists(init_ckpt)
    model = (
        WaveCoBTISegNet(pretrained=not has_init)
        if mode == "2d"
        else WaveCoBTICoSegNet(pretrained=not has_init)
    ).to(device)

    if has_init:
        state = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.backbone_net.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        print(f"Initialized backbone from {init_ckpt}")

    teacher = copy.deepcopy(model.backbone_net).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    base_liv, base_tum, base_fp = evaluate_3d_volumes(model.backbone_net, val_cases, device, mode=mode)
    print(f"[Pre-Finetune Val 3D] Liver Dice: {base_liv:.2f}% | Tumor Dice: {base_tum:.2f}% | Normal FP: {base_fp:.1f} vox")

    tumor_loss_fn = VolumeAwareEmptySliceSuppressionLoss(
        batch_dice_weight=2.0,
        pos_dice_weight=1.0,
        empty_fp_weight=2.5,
        focal_weight=1.0,
        focal_alpha=0.45,
        focal_gamma=2.0,
        containment_weight=0.5,
        hard_neg_topk_ratio=0.03,
    ).to(device)
    cls_bce_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0, 2.5], device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_tum = -1.0
    best_val_liv = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_accum = 0.0
        tum_loss_accum = 0.0

        for batch in train_loader:
            imgs = batch["img"].to(device, non_blocking=True)
            t_liv = batch["liver"].to(device, non_blocking=True)
            t_tum = batch["tumor"].to(device, non_blocking=True)
            plab = batch["plab"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                t_out = teacher(imgs)
                t_prob_liv = torch.sigmoid(t_out["seg_logits"][:, 0:1].float())
                t_prob_tum = torch.sigmoid(t_out["seg_logits"][:, 1:2].float())

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(imgs)
                seg_logits = out["seg_logits"]
                logit_liv, logit_tum = seg_logits[:, 0:1], seg_logits[:, 1:2]
                cls_logits = out["cls_logits"] if mode == "2d" else out["primary_cls"]

                p_liv = torch.sigmoid(logit_liv.float())
                inter_l = torch.sum(p_liv * t_liv)
                card_l = torch.sum(p_liv) + torch.sum(t_liv)
                loss_liver = (
                    1.0 - (2.0 * inter_l + 1e-5) / (card_l + 1e-5)
                    + F.binary_cross_entropy_with_logits(logit_liv.float(), t_liv)
                    + 0.5 * F.mse_loss(p_liv, t_prob_liv)
                )

                loss_tum_gated, _ = tumor_loss_fn(logit_tum, t_tum, target_liver=t_liv)
                loss_tum_raw, _ = tumor_loss_fn(out["seg_logits_raw"][:, 1:2], t_tum, target_liver=t_liv)

                p_tum = torch.sigmoid(logit_tum.float())
                pos_pix = t_tum > 0.5
                if pos_pix.any():
                    loss_pos_distill = F.mse_loss(
                        p_tum[pos_pix],
                        torch.maximum(t_prob_tum[pos_pix], torch.tensor(0.85, device=device)),
                    )
                else:
                    loss_pos_distill = torch.tensor(0.0, device=device)

                loss_cls = cls_bce_fn(cls_logits.float(), plab)
                loss = (
                    loss_liver
                    + 1.5 * (0.7 * loss_tum_gated + 0.3 * loss_tum_raw)
                    + 1.0 * loss_pos_distill
                    + 0.8 * loss_cls
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_accum += loss.item()
            tum_loss_accum += loss_tum_gated.item()

        val_liv, val_tum, val_fp = evaluate_3d_volumes(model, val_cases, device, mode=mode)
        dt = time.time() - t0
        mark = ""
        if val_tum > best_val_tum and val_liv >= (base_liv - 1.5):
            best_val_tum = val_tum
            best_val_liv = val_liv
            torch.save(
                {
                    "epoch": epoch,
                    "mode": mode,
                    "model_state_dict": model.state_dict(),
                    "val_liver_dice_3d": val_liv,
                    "val_tumor_dice_3d": val_tum,
                    "val_normal_fp_vox": val_fp,
                    "baseline_val_tumor_dice_3d": base_tum,
                },
                save_ckpt,
            )
            mark = " [*BEST*]"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({dt:.1f}s) | Loss: {loss_accum/len(train_loader):.4f} "
            f"(Tum: {tum_loss_accum/len(train_loader):.3f}) | "
            f"Val 3D Liv: {val_liv:.2f}% | Val 3D Tum: {val_tum:.2f}% | NormFP: {val_fp:.1f}{mark}"
        )

    return best_val_liv, best_val_tum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WaveCo-BTI-MTL 2D and 2.5D axial streams on LiMT.")
    parser.add_argument("--mode", type=str, default="all", choices=["2d", "25d", "all"], help="Stream(s) to train")
    parser.add_argument("--slices_dir", type=str, default="data/LiMT_Slices", help="Extracted 256x256 slices folder")
    parser.add_argument("--data_dir", type=str, default="data/LiMT Dataset", help="LiMT NIfTI directory")
    parser.add_argument("--splits_csv", type=str, default="data/limt_splits.csv", help="Path to limt_splits.csv")
    parser.add_argument("--init_ckpt_2d", type=str, default=None, help="Optional pretrained 2D backbone checkpoint")
    parser.add_argument("--init_ckpt_25d", type=str, default=None, help="Optional pretrained 2.5D backbone checkpoint")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save best checkpoints")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Slice mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    val_cases = preload_3d_split(data_dir=args.data_dir, splits_csv=args.splits_csv, split_name="val")
    print(f"Preloaded {len(val_cases)} validation cases ({sum(c['has_tumor'] for c in val_cases)} tumor-bearing).")

    if args.mode in ("2d", "all"):
        finetune_stream(
            mode="2d",
            slices_dir=args.slices_dir,
            init_ckpt=args.init_ckpt_2d,
            save_ckpt=os.path.join(args.output_dir, "best_waveco_bti_seg.pth"),
            val_cases=val_cases,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    if args.mode in ("25d", "all"):
        finetune_stream(
            mode="25d",
            slices_dir=args.slices_dir,
            init_ckpt=args.init_ckpt_25d,
            save_ckpt=os.path.join(args.output_dir, "best_waveco_bti_coseg_waveattn.pth"),
            val_cases=val_cases,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )


if __name__ == "__main__":
    main()
