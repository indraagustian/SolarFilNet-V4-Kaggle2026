# SolarFilNet-V4: An Efficient Multi-Scale Transformer with Curvilinear Strip Convolutions for Full-Disk Solar Filament Segmentation

Official Code, Weights, and Unified Benchmark Repository for **SolarFilNet-V4** on the **MAGFiLO 1.0 Benchmark** (*Kaggle Solar Filament Segmentation Challenge 2026*, sponsored by NSF / National Solar Observatory).

[![arXiv](https://img.shields.io/badge/arXiv-2611.32193-b31b1b.svg)](https://arxiv.org/abs/2611.32193)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Fold-0 Val PQ](https://img.shields.io/badge/Fold--0%20Val%20PQ-0.4340-success.svg)](#unified-fold-0-benchmark-tesla-t4-fp16)
[![Kaggle Private LB](https://img.shields.io/badge/Private%20LB-0.36%20(Rank%20291)-brightgreen.svg)](https://www.kaggle.com/competitions/filament-segmentation-2026)

---

## Overview

**SolarFilNet-V4** is an efficient single-model segmentation architecture designed for full-disk GONG H-alpha observations ($2048 \times 2048$ pixels) without relying on oversized general-purpose foundation models or multi-model ensembles:

1. **Multi-Scale Transformer Encoder (`PVT-v2-B1`)**: Extracts hierarchical full-disk context at $1024 \times 1024$ input scale with 36.7% fewer parameters than a ResNet-34 U-Net.
2. **Depthwise Curvilinear Strip Convolutions (`k=15`)**: Parallel $1\times k$ and $k\times 1$ depthwise strip paths capture elongated, meandering solar filament ribbons.
3. **Gated Dual-Frequency Feed-Forward Blocks (`DFFN`)**: Combines standard and dilated ($d=2$) depthwise $3\times 3$ convolutions to jointly model thin central spines and broader filament envelopes.
4. **Shallow Full-Resolution Bypass Branch (`F0`, 2,800 params)**: Operates directly at $1024 \times 1024$ to preserve delicate lateral barbs blurred by Stage-1 patch downsampling.
5. **8-Fold Dihedral ($D_4$) Test-Time Augmentation**: Exploits orientation invariance of full-disk solar imagery, providing the primary inference-time Panoptic Quality gain (+0.0181 to +0.0258 PQ).

---

## Unified Fold-0 Benchmark (Tesla T4, FP16)

All checkpoints below were evaluated on the exact same **142 Fold-0 held-out observations** using the official Panoptic Quality evaluation protocol (`benchmark/SolarFilNet_V4_Unified_Benchmark_Colab.ipynb`):

| Model & Configuration | Input | TTA | SQ | RQ | TP / FP / FN | Val PQ | E2E (s/img) | Pub / Priv LB* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline U-Net (ResNet-34, tuned PP) | 2048 | 1x | 0.6774 | 0.5740 | 1034 / 959 / 576 | 0.3888 | 0.541 | -- |
| Baseline U-Net (ResNet-34, tuned PP) | 2048 | 8x | 0.6744 | 0.6226 | 1064 / 744 / 546 | 0.4199 | 1.661 | 0.36 / 0.34 |
| SolarFilNet-V3 (PVT-v2-B1, single j=5) | 1024 | 1x | 0.6693 | 0.6087 | 1039 / 765 / 571 | 0.4074 | 0.401 | -- |
| SolarFilNet-V3 (PVT-v2-B1, single j=5) | 1024 | 8x | 0.6738 | 0.6427 | 1029 / 563 / 581 | 0.4330 | 1.402 | 0.37 / 0.35 |
| SolarFilNet-V4 (Mask-Only, single j=5) | 1024 | 1x | 0.6725 | 0.6184 | 1000 / 624 / 610 | 0.4159 | 0.550 | -- |
| SolarFilNet-V4 (Mask-Only, single j=5) | 1024 | 8x | 0.6789 | 0.6392 | 948 / 408 / 662 | **0.4340** | 1.560 | 0.37 / 0.35 |
| SolarFilNet-V4 (Mask-Only, dual j=7/9, sub.) | 1024 | 8x | 0.6785 | 0.6396 | 945 / 400 / 665 | **0.4340** | 1.556 | **0.38 / 0.36** |
| SolarFilNet-V4 (Multi-Head Fusion, j=5) | 1024 | 8x | 0.6730 | 0.6449 | 988 / 466 / 622 | **0.4340** | 1.416 | -- |

*\*Kaggle Public / Private Leaderboard PQ (reported to 2 decimals); `--` denotes local ablations not submitted to Kaggle. On the final Private Leaderboard, single-model SolarFilNet-V4 ranked **291st** (+85 places from Public LB) and matched our multi-model PVT-v2 + ResNet-34 ensembles (0.38 Public / 0.36 Private) using a single 59.12 MB checkpoint.*

### Computational Efficiency Profile (Tesla T4, FP16, THOP)

| Metric | U-Net R34 (2048) | U-Net R34 (1024) | SolarFilNet-V3 (1024) | **SolarFilNet-V4 (1024)** |
| :--- | :---: | :---: | :---: | :---: |
| Total Parameters | 24.44M | 24.44M | 15.05M | **15.46M (-36.7%)** |
| Checkpoint Size | 93.40 MB | 93.40 MB | 57.55 MB | **59.12 MB (-34.28 MB)** |
| GFLOPs (1x forward) | 1,047.05 | 261.76 | 168.11 | **169.91 (-83.8% vs. 2048)** |
| Forward Latency (1x / 8x, ms) | 145.80 / 1,169.67 | 38.25 / 306.28 | 133.46 / 1,077.35 | **137.40 / 1,107.21** |
| Peak VRAM (GB) | 3.14 | 1.14 | 1.01 | **1.02 (-67.6%)** |

> **Audit Note on Dual-Regime Post-Processing:** Controlled ablations on Fold 0 show that 95.8% of observations (136/142, and 172/180 test disks) exceed the 0.65% plage cutoff, so dual-regime `j=7/9` yields identical Fold-0 PQ to fixed `j=9` (0.4340). The primary inference gain comes from 8-fold $D_4$ TTA.

---

## Repository Structure

```text
SolarFilNet-V4-Kaggle2026/
├── README.md                                        # Documentation & verified benchmark results
├── requirements.txt                                 # Dependencies
├── LICENSE                                          # MIT License
├── reproduce_submission.ipynb                       # Reproduces official Kaggle test submission
│
├── src/                                             # Modular source code
│   ├── __init__.py
│   ├── model.py                                     # SolarFilNetV4 (PVT-v2-B1 + CSCB + DFFN + F0)
│   ├── config.py                                    # Model & training hyperparameters
│   └── postproc.py                                  # Chromospheric preprocessing, decoding & PQ eval
│
├── weights/                                         # Trained checkpoint & post-processing config
│   ├── ckpt_solarfilnet_v4.pt                       # Official checkpoint (59.12 MB)
│   └── best_postproc_adaptive.json                  # Post-processing hyperparameters
│
├── benchmark/                                       # Unified GPU benchmark artifacts (arXiv v2)
│   ├── SolarFilNet_V4_Unified_Benchmark_Colab.ipynb # Colab GPU benchmark notebook
│   ├── unified_benchmark_results.json               # Full Tesla T4 profiling & validation log
│   └── unified_benchmark_table.csv                  # Summary benchmark table
│
└── output/
    └── submission_solarfilnet_v4_adaptive.csv       # Final competition submission file
```

---

## Quickstart

```bash
git clone https://github.com/indraagustian/SolarFilNet-V4-Kaggle2026.git
cd SolarFilNet-V4-Kaggle2026
pip install -r requirements.txt
jupyter notebook reproduce_submission.ipynb
```

---

## Citation

If you find this work useful, please cite our arXiv paper:

```bibtex
@misc{agustian2026solarfilnetv4,
  title         = {SolarFilNet-V4: An Efficient Multi-Scale Transformer with Curvilinear Strip Convolutions for Full-Disk Solar Filament Segmentation},
  author        = {Indra Agustian and Ruvita Faurina},
  year          = {2026},
  eprint        = {2611.32193},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.32193}
}
```

## License

This project is released under the [MIT License](LICENSE).
