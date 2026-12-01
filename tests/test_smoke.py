"""Smoke tests for WaveCo-BTI-MTL modules, forward shapes, loss computation, and checkpoint loading."""

import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from losses import VolumeAwareEmptySliceSuppressionLoss
from models import (
    BTIUncertaintyTaskGate,
    Contextual3DDiagnosisNet,
    WaveCoBTICoSegNet,
    WaveCoBTISegNet,
)


def run_forward_tests() -> None:
    x2d = torch.randn(2, 3, 256, 256)

    m2d = WaveCoBTISegNet(pretrained=False).eval()
    with torch.no_grad():
        o2d = m2d(x2d)
    assert o2d["seg_logits"].shape == (2, 2, 256, 256), o2d["seg_logits"].shape
    assert o2d["cls_logits"].shape == (2, 2), o2d["cls_logits"].shape

    m25d = WaveCoBTICoSegNet(pretrained=False).eval()
    with torch.no_grad():
        o25d = m25d(x2d)
    assert o25d["seg_logits"].shape == (2, 2, 256, 256), o25d["seg_logits"].shape
    assert o25d["primary_cls"].shape == (2, 2), o25d["primary_cls"].shape
    assert o25d["subclass_cls"].shape == (2, 9), o25d["subclass_cls"].shape

    gate = BTIUncertaintyTaskGate(dims=2, feat_channels=0, init_cls_scale=0.5)
    gated = gate(torch.randn(2, 1, 64, 64), torch.randn(2, 1))
    assert gated.shape == (2, 1, 64, 64)

    vess = VolumeAwareEmptySliceSuppressionLoss()
    t_liv = (torch.rand(2, 1, 64, 64) > 0.3).float()
    t_tum = torch.zeros(2, 1, 64, 64)
    t_tum[0, 0, 20:28, 20:28] = 1.0
    loss, stats = vess(torch.randn(2, 1, 64, 64, requires_grad=True), t_tum, target_liver=t_liv)
    assert torch.isfinite(loss) and "loss_empty_fp" in stats

    m3d = Contextual3DDiagnosisNet(in_channels=1, num_seg_classes=6, num_cls_classes=5, base_channels=24).eval()
    with torch.no_grad():
        o3d = m3d(torch.randn(2, 1, 64, 64, 64))
    assert o3d["seg_logits"].shape == (2, 6, 64, 64, 64)
    assert o3d["cls_logits"].shape == (2, 5)
    print("[PASS] Forward shapes & VolumeAwareEmptySliceSuppressionLoss verified.")


def run_checkpoint_tests() -> None:
    ckpt_dir = os.environ.get("LIMT_CKPT_DIR", os.path.join(os.path.dirname(ROOT), "checkpoints"))
    if not os.path.isdir(ckpt_dir):
        print(f"[SKIP] Checkpoint dir not found: {ckpt_dir}")
        return

    checks = [
        ("best_waveco_bti_seg.pth", WaveCoBTISegNet(pretrained=False)),
        ("best_waveco_bti_coseg_waveattn.pth", WaveCoBTICoSegNet(pretrained=False)),
    ]
    for fname, model in checks:
        p = os.path.join(ckpt_dir, fname)
        if os.path.exists(p):
            sd = torch.load(p, map_location="cpu", weights_only=False)
            model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd, strict=True)
            print(f"[PASS] strict=True loaded {fname}")

    cls_ckpt = os.environ.get("LIMT_CLS_3D_CKPT", os.path.join(ckpt_dir, "best_contextual_3d_cls_128.pth"))
    if os.path.exists(cls_ckpt):
        m3d = Contextual3DDiagnosisNet(in_channels=1, num_seg_classes=6, num_cls_classes=5, base_channels=24)
        sd = torch.load(cls_ckpt, map_location="cpu", weights_only=False)
        m3d.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd, strict=True)
        print(f"[PASS] strict=True loaded Contextual3DDiagnosisNet from {os.path.basename(cls_ckpt)}")


if __name__ == "__main__":
    run_forward_tests()
    run_checkpoint_tests()
