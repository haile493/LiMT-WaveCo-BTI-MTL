# WaveCo-BTI-MTL: Uncertainty-Gated 2.5D–3D Multi-Task Learning for Volumetric Liver & Tumor Segmentation and Lesion Classification

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)

Official PyTorch implementation of **WaveCo-BTI-MTL**, a bidirectional uncertainty-gated 2.5D–3D multi-task framework designed for high-resolution volumetric liver parenchyma and focal lesion segmentation, empty-slice false-positive suppression, and blind predicted-liver multi-label CT lesion characterization on the LiMT benchmark.

---

## Architecture Overview

<p align="center">
  <img src="docs/figures/fig2_waveco_bti_mtl_framework.png" width="92%" alt="WaveCo-BTI-MTL Architecture">
</p>

### Core Contributions
1. **Bidirectional Decoder-Level Task Interaction Gate (`BTIUncertaintyTaskGate`)**: Couples slice-level tumor-presence logits back into dense segmentation maps conditioned on pixel Shannon entropy and cross-task alignment (`models/bti_gate.py`).
2. **Volume-Aware Empty-Slice False-Positive Suppression (`VolumeAwareEmptySliceSuppressionLoss`)**: Combines Batch-Volume Soft Dice, Positive-Slice Dice, Top-$k$ Hard-Negative BCE + MSE on tumor-free axial slices, Balanced Focal BCE, and liver anatomical containment (`losses/vess_loss.py`).
3. **Teacher-Guided Positive-Region Distillation & Volumetric Model Selection**: Preserves small-lesion recall (<15 mm and 15–30 mm lesions) while selecting checkpoints by exact Fold 3 3D volumetric Tumor Dice.
4. **Blind Predicted-Liver $128^3$ 3D Contextual Diagnosis Branch (`Contextual3DDiagnosisNet`)**: Crops a $128^3$ ROI strictly around the ensemble-predicted liver mask (zero ground-truth leakage) to classify 5 diagnostic labels (*Liver/Normal, Hepatic Cyst, Cavernous Hemangioma, Hepatic Metastasis, HCC*) via second-order bilinear texture covariance and masked feature pooling (`models/contextual_3d_cls.py`).

---

## Verified Benchmark Performance (Fold 4 Held-Out Test Set, $N=30$)

All thresholds and ensemble fusion weights were locked strictly on Validation Fold 3 ($N=30$) before single-pass evaluation on Held-Out Test Fold 4 ($N=30$).

### 1. 3D Volumetric Segmentation Performance

| Model Architecture | Liver Dice (%) [95% CI] | Liver IoU (%) | Liver ASD (mm) | Liver HD95 (mm) | Tumor Dice (%) [95% CI] | Tumor IoU (%) | Tumor Sens (%) | Tumor Prec (%) | Tumor ASD (mm) | Tumor HD95 (mm) | Wilcoxon $p$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Single-Task (3D U-Net) | 61.27 [58.4, 63.9] | 44.53 | 23.25 | 104.52 | 5.72 [2.8, 9.3] | 3.13 | 46.14 | 3.71 | 39.16 | 144.71 | $1.91\times 10^{-6}$ |
| MultiTaskLiverNet | 85.12 [82.6, 87.2] | 74.58 | 6.00 | 23.49 | 8.96 [5.0, 13.1] | 4.96 | 26.10 | 8.06 | 25.89 | 95.25 | $3.81\times 10^{-6}$ |
| MultiTaskLiverNet\_MSFF | 86.38 [84.8, 88.0] | 76.29 | 5.12 | 19.03 | 21.59 [12.0, 32.0] | 14.55 | 38.05 | 20.38 | 24.86 | 71.29 | $3.81\times 10^{-6}$ |
| Co-Seg (3D) | 93.63 [92.6, 94.5] | 88.14 | 2.12 | 7.42 | 29.12 [18.9, 41.0] | 19.99 | 30.42 | 37.15 | 27.41 | 64.95 | $1.91\times 10^{-6}$ |
| WaveAttn-SOPSeg (3D) | 89.87 [88.8, 90.9] | 81.74 | 5.83 | 26.67 | 31.85 [20.6, 44.2] | 22.60 | 33.81 | 39.19 | 21.81 | 64.59 | $9.54\times 10^{-6}$ |
| WeakMedSAM 2.5D Synergy (Uncalibrated) | 94.24 [92.4, 95.5] | 89.39 | 1.51 | 7.23 | 47.69 [36.7, 58.8] | 35.40 | **71.13** | 41.94 | 18.24 | 51.18 | $1.99\times 10^{-3}$ |
| **WaveCo-BTI-MTL (2.5D–3D Hybrid, Ours)** | **94.62 [93.3, 95.6]** | **89.95** | **1.46** | **7.29** | **57.41 [45.0, 68.1]** | **44.86** | 65.65 | **61.48** | **13.67** | **39.43** | — |

### 2. Seven-Stage Component Ablation & Size-Stratified Lesion Dice (Fold 4, $N=30$)

| Configuration Stage | Liver Dice (%) | Tumor Dice (%) | Tumor Prec (%) | `<15 mm` | `15–30 mm` | `>30 mm` | Healthy FP Voxels | Zero-FP Healthy Cases |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Pre-BTI 2D+2.5D Synergy | 94.24 | 47.69 | 41.94 | 23.07 | 39.11 | 53.76 | 25,276.6 | 0 / 10 |
| BTI 2D Stream (`WaveCoBTISegNet`) | 94.30 | 58.08 | 61.32 | **35.02** | **63.99** | **61.90** | 19,225.5 | 3 / 10 |
| BTI 2.5D Stream (`WaveCoBTICoSegNet`) | 94.40 | 52.41 | 57.26 | 24.28 | 32.58 | 60.68 | 17,115.5 | **5 / 10** |
| **WaveCo-BTI-MTL (Full Hybrid, $\tau_{\text{gate}}=0.15$)** | **94.62** | **57.41** | **61.48** | **34.13** | **60.59** | **61.64** | **16,548.3** | **5 / 10** |

*On Validation Fold 3 tumor-free controls, normal-case false-positive voxels drop **9.9×** (2D) to **16.4×** (2.5D) down to 890.7–1,233.2 voxels per volume.*

### 3. Blind Predicted-Liver $128^3$ 5-Class Diagnosis & Efficiency (Fold 4)

| Operating Point (Fold 3 Locked) | Thresholds | Macro ROC-AUC (%) | Macro PR-AUC (%) | Hamming Acc (%) | Macro Prec (%) | Macro Rec (%) | Macro F1 (%) | Micro F1 (%) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Fixed Default ($\tau=0.50$) | `[0.50, 0.50, 0.50, 0.50, 0.50]` | 76.68 | 56.93 | 64.00 | 46.67 | 85.29 | 56.63 | 66.25 |
| Val-Optimized Global ($\tau^*=0.60$) | `[0.60, 0.60, 0.60, 0.60, 0.60]` | 76.68 | 56.93 | **70.67** | 50.83 | 72.71 | 56.02 | **68.57** |
| **Val-Calibrated Per-Class ($\tau_c^*$)** | **`[0.50, 0.65, 0.49, 0.41, 0.65]`** | **76.68** | **56.93** | 67.33 | **52.12** | **83.43** | **58.92** | 67.55 |

- **Compute Footprint**: `61.99M` parameters (all 3 streams combined), `2.41 GB` peak inference VRAM, `819.0 ms/volume`.

---

## Repository Structure

```text
LiMT-WaveCo-BTI-MTL/
├── checkpoints/                  # Release weight directory (.pth excluded via .gitignore)
├── data/
│   ├── limt_splits.csv           # Stratified 3-way & 5-fold partitions
│   ├── cls_labels.csv            # 5-class multi-label patient diagnoses
│   ├── preprocess_slices.py      # Extract [-100, 250] HU 256x256 axial slices
│   ├── slice_dataset.py          # Cached 2D/2.5D dataset & Fold 3 3D volume preloader
│   └── volume_utils.py           # Blind predicted-liver 128^3 ROI cropping + CLAHE
├── docs/
│   ├── figures/                  # Manuscript figures (11 publication PNGs)
│   ├── results/                  # Audited CSV tables & per-case Fold 4 results
│   ├── Supplementary_S1_CLAIM_Checklist_WaveCo_BTI_MTL.docx
│   └── Supplementary_Table_patient_level_split.xlsx
├── losses/
│   └── vess_loss.py              # VolumeAwareEmptySliceSuppressionLoss
├── models/
│   ├── axial_streams.py          # WaveCoBTISegNet (2D) & WaveCoBTICoSegNet (2.5D)
│   ├── bti_gate.py               # BTIUncertaintyTaskGate
│   ├── contextual_3d_cls.py      # Blind 128^3 Contextual3DDiagnosisNet
│   ├── coseg_3d_blocks.py        # 3D ResBlock & RP-Encoder blocks
│   └── waveattn_3d_blocks.py     # 3D HaarDWT, GLCAM-3D, WaveFusion & PRM streams
├── tests/
│   └── test_smoke.py             # Forward-pass & strict checkpoint compatibility tests
├── utils/
│   └── metrics_3d.py             # 3D Dice/IoU/ASD/HD95 & connected-component postprocessing
├── train.py                      # BTI-gated training & Fold 3 3D checkpoint selection
├── evaluate.py                   # Zero-leakage Fold 3 calibration + Fold 4 test evaluation
└── requirements.txt
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/haile493/LiMT-WaveCo-BTI-MTL.git
cd LiMT-WaveCo-BTI-MTL
pip install -r requirements.txt
```

### 2. Dataset & Checkpoints

Place the raw LiMT NIfTI volumes under `data/LiMT Dataset/ct/` and `data/LiMT Dataset/seg/`. Download the pretrained weights from **GitHub Releases** into `checkpoints/`:
- `checkpoints/best_waveco_bti_seg.pth` (~93.7 MB)
- `checkpoints/best_waveco_bti_coseg_waveattn.pth` (~94.8 MB)
- `checkpoints/best_contextual_3d_cls_128.pth` (~48.6 MB)

### 3. Extract Axial Slices & Train

```bash
# 1. Extract 256x256 axial slices (windowed [-100, 250] HU)
python data/preprocess_slices.py --data_dir "data/LiMT Dataset" --out_dir data/LiMT_Slices

# 2. Fine-tune / train 2D and 2.5D BTI streams with Volume-Aware Empty-Slice Suppression
python train.py --mode all --slices_dir data/LiMT_Slices --data_dir "data/LiMT Dataset" --epochs 10 --batch_size 32 --lr 1e-4
```

### 4. Evaluate (Fold 3 Calibration -> Held-Out Fold 4 Test)

```bash
python evaluate.py \
  --data_dir "data/LiMT Dataset" \
  --ckpt_2d checkpoints/best_waveco_bti_seg.pth \
  --ckpt_25d checkpoints/best_waveco_bti_coseg_waveattn.pth \
  --ckpt_cls_3d checkpoints/best_contextual_3d_cls_128.pth
```

### 5. Smoke Test Verification

```bash
python tests/test_smoke.py
```

---

## Citation

```bibtex
@article{Le2026WaveCoBTIMTL,
  title={WaveCo-BTI-MTL: Uncertainty-Gated 2.5D--3D Multi-Task Learning with Empty-Slice Suppression for Volumetric Liver and Focal Lesion Segmentation and Characterization on LiMT},
  author={Le, Thanh-Hai and Nguyen, Giau Nhat-Nhat and Phan, Quoc-Hung and Le, Ngoc-Bich and Pham, Thi-Thu-Hien},
  year={2026}
}
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
