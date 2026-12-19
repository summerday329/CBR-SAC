<div align="center">

<h1>CBR-SAC: Backpropagation-Free Dual-Path Test-Time Adaptation for Hard Real-Time Edge Bearing Fault Diagnosis</h1>

<p>
  <strong>Tian Xia</strong><sup>1,*</sup> &nbsp;&middot;&nbsp;
  <strong>Lanju Zhou</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Lihong Quan</strong><sup>2</sup>
</p>

<p>
  <sup>1</sup>School of Intelligent Manufacturing, Tianjin Electronic Information College, Tianjin, China<br>
  <sup>2</sup>Tianjin Bonus Robotics Technology Co., Ltd, Tianjin, China
</p>

<p>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10-2B5B84?style=flat-square&logo=python&logoColor=white" alt="Python 3.10"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5-B7410E?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.5"></a>
  <a href="https://developer.nvidia.com/tensorrt"><img src="https://img.shields.io/badge/TensorRT-10.7-5A8F29?style=flat-square&logo=nvidia&logoColor=white" alt="TensorRT 10.7"></a>
  <a href="https://developer.nvidia.com/embedded/jetson-orin"><img src="https://img.shields.io/badge/Edge-Jetson%20Orin%20Nano%20Super-1F4E79?style=flat-square&logo=nvidia&logoColor=white" alt="Jetson Orin Nano Super"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Paper-Under%20Review%20(IMechE%20Part%20B)-455A64?style=flat-square" alt="Paper Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-37474F?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="#key-results">Key Results</a> &nbsp;|&nbsp;
  <a href="#repository-structure">Repository</a> &nbsp;|&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;|&nbsp;
  <a href="#reproduction">Reproduction</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

> [!IMPORTANT]
> **Core Takeaway:** On an **NVIDIA Jetson Orin Nano 8GB Super** running pure TensorRT with **zero PyTorch / autograd dependencies**, **CBR-SAC v2** adapts to temporally correlated (Non-i.i.d.) bearing vibration streams in **1.471 ms/window at 7 W** (well within the 32 ms real-time deadline)—delivering **128.7&times; speedup**, **149.6&times; energy reduction**, and **47.4% lower peak RSS memory** over RoTTA while beating RoTTA by **+8.45% to +15.17%** in Non-i.i.d. accuracy across three public benchmarks with zero hyperparameter retuning.

---

## Overview

Rolling bearings in industrial machinery frequently experience abrupt speed, load, and torque shifts. Deploying online Test-Time Adaptation (TTA) directly onto embedded manufacturing edge nodes faces two coupled bottlenecks:

1. **Collapse on temporally correlated (Non-i.i.d.) streams:** Stateless batch normalization adaptation (BN-Adapt, TENT, SAR) estimates moments from single-class mini-batches under sustained fault states, causing accuracy to collapse toward random guessing.
2. **Hard real-time & memory violations:** Gradient-based Non-i.i.d. TTA methods (e.g., RoTTA) keep PyTorch autograd graphs and teacher–student networks resident on the device, exceeding millisecond-level sampling deadlines (e.g., 32 ms per 2048-sample window at 64 kHz).

**CBR-SAC** resolves both limitations through a **100% backpropagation-free, dual-path TTA architecture**:

* **Class-Balanced Reservoir (CBR):** Fixed-memory slot pools ($M = 192$ on Paderborn, $\approx 1.50\text{ MB}$; $M = 200$ on CWRU & Ottawa, $\approx 1.56\text{ MB}$) with probability-floored replacement ($p_{\min} = 0.05$) preserve multi-class diversity and prevent single-bearing variance collapse.
* **Source-Anchored Bayesian Statistical Completion (SAC):** Purely forward-only sequential layer-wise calibration shrinks observed class moments toward lightweight source class priors ($38.5\text{ KB/model}$ on Paderborn, strictly source-free), fills missing classes via conservative shift transfer without extrapolation, and aggregates total variance via the law of total variance.
* **Decoupled TensorRT FP16/FP32 Dual Engines:** Dynamic-batch **FP16 Hot Engine** (`1.5 MB`) handles strictly causal inference while a periodic fixed-batch **FP32 Cold Engine** (`3.2 MB`) refreshes a **10.75 KB** sideband BN affine parameter buffer ($2 \times 1376$ FP32 values)—achieving $1.91 \times 10^{-6}$ numerical equivalence error relative to PyTorch with zero runtime PyTorch dependency.

---

## Architecture

<div align="center">
  <img src="assets/fig1_cbr_sac_architecture.png" alt="CBR-SAC Dual-Path Architecture" width="98%">
  <p><em>Figure 1. Overview of the CBR-SAC dual-path TTA framework: TensorRT FP16 hot path for hard real-time causal inference and periodic TensorRT FP32 cold path for backpropagation-free statistical calibration via a 10.75 KB affine sideband buffer.</em></p>
</div>

---

## Key Results

### 1. Multi-Dataset 5-Seed Cross-Condition Benchmarks (Zero Hyperparameter Retuning)

All 6 methods are aligned under identical `EdgeResNet1D` (509,379 params) weights and equal memory budgets across **5 independent random seeds** (`[42, 100, 2024, 2025, 2026]`) and **36 cross-condition tasks** (180 runs per protocol per method). Hyperparameters tuned on Paderborn ($K=256$, $n_0=16$, $m=0.5$, $\rho=1.0$, fast warm-up) are frozen verbatim for CWRU and Ottawa.

| Dataset | Method | Backprop? | i.i.d. Acc (%) | Non-i.i.d. Acc (%) | Non-i.i.d. F1 (%) | Sig. vs. Ours ($t_5$ \| $W_{60}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Paderborn (PU)**<br>*(3-cls, 12 tasks)* | Source-Only | No | 74.44 &plusmn; 0.68 | 74.44 &plusmn; 0.68 | 71.82 &plusmn; 0.94 | `0.0007` (\*\*\*) \| `2.9e-07` (\*\*\*) |
| | BN-Adapt | No | 84.42 &plusmn; 0.58 | 34.58 &plusmn; 0.38 | 33.78 &plusmn; 0.41 | `4.6e-07` (\*\*\*) \| `1.6e-11` (\*\*\*) |
| | TENT | Yes | **84.92 &plusmn; 0.63** | 34.55 &plusmn; 1.23 | 32.23 &plusmn; 1.39 | `2.2e-06` (\*\*\*) \| `1.6e-11` (\*\*\*) |
| | T3A | No | 75.76 &plusmn; 0.66 | 75.36 &plusmn; 1.04 | 73.42 &plusmn; 1.22 | `0.0016` (\*\*) \| `1.4e-09` (\*\*\*) |
| | RoTTA | Yes | 82.30 &plusmn; 0.69 | 72.68 &plusmn; 3.34 | 72.36 &plusmn; 3.20 | `0.0008` (\*\*\*) \| `1.4e-10` (\*\*\*) |
| | **CBR-SAC v2 (Ours)** | **No** | 83.80 &plusmn; 0.65 | **81.13 &plusmn; 1.88** | **80.65 &plusmn; 1.83** | **Reference** |
| **CWRU**<br>*(10-cls, 12 loads)* | Source-Only | No | 89.56 &plusmn; 1.20 | 89.56 &plusmn; 1.20 | 87.09 &plusmn; 1.54 | `0.0039` (\*\*) \| `1.2e-05` (\*\*\*) |
| | BN-Adapt | No | 95.67 &plusmn; 0.65 | 13.56 &plusmn; 0.54 | 13.13 &plusmn; 0.46 | `2.5e-09` (\*\*\*) \| `1.6e-11` (\*\*\*) |
| | TENT | Yes | **96.00 &plusmn; 0.65** | 13.68 &plusmn; 0.80 | 12.79 &plusmn; 0.61 | `9.1e-09` (\*\*\*) \| `1.6e-11` (\*\*\*) |
| | T3A | No | 93.06 &plusmn; 1.13 | 91.00 &plusmn; 1.05 | 89.14 &plusmn; 1.33 | `0.0208` (\*) \| `0.0005` (\*\*\*) |
| | RoTTA | Yes | 93.71 &plusmn; 0.98 | 82.62 &plusmn; 7.77 | 79.94 &plusmn; 9.25 | `0.0572` (ns) \| `5.0e-10` (\*\*\*) |
| | **CBR-SAC v2 (Ours)** | **No** | 93.12 &plusmn; 0.50 | **92.19 &plusmn; 0.48** | **90.35 &plusmn; 0.66** | **Reference** |
| **Ottawa v2**<br>*(5-cls, var. speed)* | Source-Only | No | 98.38 &plusmn; 0.12 | 98.38 &plusmn; 0.12 | 98.30 &plusmn; 0.12 | `0.6257` (ns) \| `0.2869` (ns) |
| | BN-Adapt | No | 98.64 &plusmn; 0.18 | 22.66 &plusmn; 0.37 | 21.86 &plusmn; 0.54 | `2.6e-10` (\*\*\*) \| `1.6e-11` (\*\*\*) |
| | TENT | Yes | **98.70 &plusmn; 0.17** | 22.54 &plusmn; 0.45 | 21.47 &plusmn; 0.76 | `5.2e-10` (\*\*\*) \| `1.6e-11` (\*\*\*) |
| | T3A | No | 98.45 &plusmn; 0.14 | 98.07 &plusmn; 0.11 | 97.98 &plusmn; 0.12 | `0.0007` (\*\*\*) \| `8.4e-09` (\*\*\*) |
| | RoTTA | Yes | 98.39 &plusmn; 0.19 | 83.25 &plusmn; 5.09 | 81.62 &plusmn; 5.60 | `0.0025` (\*\*) \| `1.6e-11` (\*\*\*) |
| | **CBR-SAC v2 (Ours)** | **No** | 98.54 &plusmn; 0.09 | **98.42 &plusmn; 0.08** | **98.35 &plusmn; 0.09** | **Reference** |

<details>
<summary><b>Click to expand: Paderborn 5-Seed Component Ablation (A0–A6)</b></summary>
<br>

| ID | Configuration | Non-i.i.d. Acc (%) | &Delta; vs. Previous |
| :---: | :--- | :---: | :---: |
| A0 | Source-Only (baseline) | 74.44 | &mdash; |
| A1 | + BN-Adapt (stateless) | 34.58 | -39.86 |
| A2 | + FIFO queue | 40.54 | +5.96 |
| A3 | + CBR (balanced reservoir) | 76.12 | +35.58 |
| A4 | + SAC (CBR-SAC v1) | 81.01 | +4.89 |
| **A5** | **+ FullVar & Warmup (CBR-SAC v2)** | **81.13** | **+0.12** |
| A6 | + Depth-aware scaling | 80.91 | -0.22 |

</details>

### 2. Real-Device Profiling on NVIDIA Jetson Orin Nano 8GB Super

Benchmarked on Paderborn `D0 -> D1` Non-i.i.d. stream (`64 kHz`, `L = 2048`, **hard real-time deadline = 32.0 ms/window**) using **TensorRT 10.7.0** vs. PyTorch 2.5.0 (`nv24.08`) with onboard INA3221 `VDD_IN` power telemetry.

| Power Mode | BS | CBR-SAC v2 (TRT) | RoTTA (PyTorch) | TENT (PT) | Energy: TRT vs. RoTTA (mJ/win) | vs. RoTTA (Speed / Energy) | Peak RSS (TRT vs. RoTTA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7W** | 1 | **1.471 ms** (`PASS`) | 189.401 ms (`FAIL`) | 19.428 ms | **8.188** vs. 1224.686 | **128.7&times; / 149.6&times;** | **809** vs. 1537 MB (`-47.4%`) |
| **15W** | 1 | **0.919 ms** (`PASS`) | 88.097 ms (`FAIL`) | 19.590 ms | **7.263** vs. 878.240 | **95.8&times; / 120.9&times;** | **675** vs. 1198 MB (`-43.7%`) |
| **25W** | 1 | **1.020 ms** (`PASS`) | 80.320 ms (`FAIL`) | 16.566 ms | **7.810** vs. 844.071 | **78.8&times; / 108.1&times;** | **675** vs. 1196 MB (`-43.6%`) |
| **MAXN_SUPER** | 1 | **0.791 ms** (`PASS`) | 66.185 ms (`FAIL`) | 9.068 ms | **7.074** vs. 821.888 | **83.7&times; / 116.2&times;** | **676** vs. 1197 MB (`-43.5%`) |

<details>
<summary><b>Click to expand: Batched Execution (BS = 64) & Hardware Figure</b></summary>
<br>

| Power Mode | BS | CBR-SAC v2 (TRT) | RoTTA (PyTorch) | TENT (PT) | Energy: TRT vs. RoTTA (mJ/win) | vs. RoTTA (Speed / Energy) | Peak RSS (TRT vs. RoTTA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7W** | 64 | **0.341 ms** (`PASS`) | 4.781 ms (`PASS`) | 0.527 ms | **2.396** vs. 31.368 | **14.0&times; / 13.1&times;** | **807** vs. 1413 MB |
| **15W** | 64 | **0.143 ms** (`PASS`) | 1.936 ms (`PASS`) | 0.299 ms | **1.674** vs. 20.550 | **13.5&times; / 12.3&times;** | **673** vs. 1092 MB |
| **25W** | 64 | **0.107 ms** (`PASS`) | 1.400 ms (`PASS`) | 0.277 ms | **1.522** vs. 18.111 | **13.1&times; / 11.9&times;** | **673** vs. 1085 MB |
| **MAXN_SUPER** | 64 | **0.089 ms** (`PASS`) | 1.217 ms (`PASS`) | 0.167 ms | **1.467** vs. 17.986 | **13.7&times; / 12.3&times;** | **673** vs. 1095 MB |

<div align="center">
  <img src="assets/fig_orin_4modes_benchmark.png" alt="Jetson Orin Nano 4-Mode Benchmark" width="96%">
</div>

</details>

---

## Repository Structure

```text
CBR-SAC/
├── src/
│   ├── models.py                          # EdgeResNet1D backbone (509,379 params, feat_dim=256)
│   ├── prepare_pu_dataset.py              # Paderborn (PU) zero-overlap vibration slicing
│   ├── train_source.py                    # Source-domain pre-training & offline prior extraction
│   ├── exp10_paderborn_5seed_ablation.py  # Paderborn 5-seed benchmark, A0–A6 ablation & sensitivity
│   ├── exp11_cwru_10class_5seed.py        # CWRU 10-class 5-seed cross-load benchmark
│   ├── exp12_ottawa_5class_5seed.py       # Ottawa 5-class continuous variable-speed benchmark
│   ├── exp13_align_t3a_and_fix_fig.py     # T3A alignment on Paderborn & plot refinement
│   ├── export_edge_onnx.py                # Dual-path FP16/FP32 ONNX export & numerical verification
│   ├── exp09_orin_analysis_and_plot.py    # Jetson Orin Nano 4-power-mode profiling analysis
│   ├── plot_fig1_architecture.py          # Architecture diagram generator (Figure 1)
│   └── polish_all_figures.py              # Publication-grade figure generator
├── scripts/
│   └── download_cwru.py                   # Automated CWRU 12k DE dataset downloader
├── edge_deploy/                           # Pure TensorRT runtime scripts for Jetson Orin Nano
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/summerday329/CBR-SAC.git
cd CBR-SAC

conda create -n cbr_sac python=3.10 -y
conda activate cbr_sac
pip install -r requirements.txt
```

> [!TIP]
> For on-device edge benchmarking on **Jetson Orin Nano 8GB Super**, the pure TensorRT hot/cold runtime inside `edge_deploy/` requires only `tensorrt >= 10.7` and `numpy` (no PyTorch dependency needed at inference time).

### 2. Dataset Preparation

Download and place the raw public benchmark datasets under `data/`:

| Dataset | Local Directory | Source / Automated Download |
| :--- | :--- | :--- |
| **Paderborn (PU)** | `data/PU_raw/` | Download real-damage bearing sets (15 bearings, 4 conditions) from [KAt-DataCenter, Paderborn University](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter) |
| **CWRU (12k DE, 10-class)** | `data/CWRU_raw/` | Run `python scripts/download_cwru.py` (automatically downloads and organizes 0–3 HP `.mat` files) |
| **Ottawa (v2, 60 files)** | `data/Ottawa_raw/` | Download from Mendeley Data (`v43hmbwxpm/2`, 5 classes across 4 time-varying speed profiles) |

---

## Reproduction

### Step 1: Data Preprocessing & Source Pre-Training

```bash
python src/prepare_pu_dataset.py
python src/train_source.py
```

### Step 2: 5-Seed Multi-Dataset Benchmarks, Ablation & Sensitivity

```bash
# Paderborn (PU): 5 seeds × 12 pairs, A0–A6 ablation, and M / K / n0 sensitivity
python src/exp10_paderborn_5seed_ablation.py
python src/exp13_align_t3a_and_fix_fig.py

# Zero-retuning cross-dataset generalization (CWRU 10-class & Ottawa 5-class)
python src/exp11_cwru_10class_5seed.py
python src/exp12_ottawa_5class_5seed.py
```

### Step 3: Dual-Path ONNX Export & Edge Deployment

```bash
# Export FP16 hot engine & FP32 cold engine ONNX models + equivalence check (err < 1e-5)
python src/export_edge_onnx.py

# Analyze Jetson Orin Nano 4-power-mode logs & regenerate publication figures
python src/exp09_orin_analysis_and_plot.py
python src/polish_all_figures.py
```

Copy the generated `orin_deploy_pack/` directory and the runtime scripts in `edge_deploy/` to your Jetson Orin Nano Super to compile the TensorRT engines and reproduce the four-power-mode (`7W`, `15W`, `25W`, `MAXN_SUPER`) INA3221 profiling results.

---

## Citation

If you find this repository or paper helpful in your research, please consider citing:

```bibtex
@article{xia2026cbrsac,
  title   = {CBR-SAC: Backpropagation-Free Dual-Path Test-Time Adaptation for Hard Real-Time Edge Bearing Fault Diagnosis},
  author  = {Xia, Tian and Zhou, Lanju and Quan, Lihong},
  journal = {Proceedings of the Institution of Mechanical Engineers, Part B: Journal of Engineering Manufacture},
  year    = {2026},
  note    = {Under Review}
}
```

---

## Funding & Acknowledgements

This research was funded by the **Natural Science Research Project for Higher Education Institutions of the Tianjin Municipal Education Commission** (Grant No. `2025KJ226`). We thank the maintainers of the Paderborn University, Case Western Reserve University, and University of Ottawa bearing fault diagnosis datasets for making their benchmark recordings publicly available.

## License & Contact

Released under the [MIT License](LICENSE). For questions or collaboration inquiries, please contact **Tian Xia** at `tian.xia@tjdz.edu.cn` or open an issue in this repository.
