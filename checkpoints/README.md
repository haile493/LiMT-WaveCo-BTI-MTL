# Pretrained Checkpoints

To keep repository cloning fast and stay below GitHub file-size limits, `.pth` weights are excluded from Git tracking and hosted via **GitHub Releases**.

## Release Assets

Download the release weights and place them inside `checkpoints/`:

| File | Role | Size | Validation 3D Score |
|:---|:---|:---:|:---:|
| `best_waveco_bti_seg.pth` | BTI-Gated 2D Axial Attention-U-Net Stream (`WaveCoBTISegNet`) | ~93.7 MB | 3D Liver & Tumor 2D Axial Stream |
| `best_waveco_bti_coseg_waveattn.pth` | BTI-Gated 2.5D Wavelet Co-Seg Stream (`WaveCoBTICoSegNet`) | ~94.8 MB | 3D Liver & Tumor 2.5D Axial Stream |
| `best_contextual_3d_cls_128.pth` | Blind Predicted-Liver $128^3$ 3D Contextual Diagnosis Branch (`Contextual3DDiagnosisNet`) | ~48.6 MB | Fold 4 Macro ROC-AUC 76.68%, PR-AUC 56.93%, Macro F1 58.92% |

Once downloaded, run end-to-end evaluation with:

```bash
python evaluate.py
```
