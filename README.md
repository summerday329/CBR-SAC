# CBR-SAC: Backpropagation-Free Dual-Path Test-Time Adaptation for Edge Bearing Fault Diagnosis

Official implementation of **CBR-SAC**, a backpropagation-free, dual-path test-time adaptation framework for hard real-time bearing fault diagnosis under non-stationary (Non-i.i.d.) vibration streams.

## Repository Structure

```text
.
├── src/
│   ├── models.py                          # EdgeResNet1D backbone (0.51M params)
│   ├── prepare_pu_dataset.py              # Paderborn preprocessing
│   ├── train_source.py                    # Source domain pre-training
│   ├── exp10_paderborn_5seed_ablation.py  # Paderborn 5-seed benchmark, ablation & sensitivity
│   ├── exp11_cwru_10class_5seed.py        # CWRU 10-class 5-seed cross-load benchmark
│   ├── exp12_ottawa_5class_5seed.py       # Ottawa 5-class continuous time-varying speed benchmark
│   ├── exp13_align_t3a_and_fix_fig.py     # T3A alignment on Paderborn
│   ├── export_edge_onnx.py                # Dual-path FP16/FP32 ONNX export
│   ├── exp09_orin_analysis_and_plot.py    # Jetson Orin Nano 4-mode profiling analysis
│   ├── plot_fig1_architecture.py          # Architecture diagram generator
│   └── polish_all_figures.py              # Publication-grade figure generator
├── scripts/
│   └── download_cwru.py                   # Automated CWRU 12k DE dataset downloader
└── edge_deploy/                           # Pure TensorRT runtime scripts for Jetson Orin Nano
```

## Environment Setup

```bash
conda create -n cbr_sac python=3.10 -y
conda activate cbr_sac
pip install -r requirements.txt
```

## Datasets

Place raw datasets under `data/` before running the benchmarks:
- **Paderborn (PU):** `data/PU_raw/` (from KAt-DataCenter, Paderborn University)
- **CWRU (12k DE, 10-class):** Run `python scripts/download_cwru.py` -> saved to `data/CWRU_raw/`
- **Ottawa (v2, 60 files):** `data/Ottawa_raw/` (Mendeley Data `v43hmbwxpm/2`)

## Reproduction

```bash
python src/prepare_pu_dataset.py
python src/exp10_paderborn_5seed_ablation.py
python src/exp13_align_t3a_and_fix_fig.py
python src/exp11_cwru_10class_5seed.py
python src/exp12_ottawa_5class_5seed.py
python src/export_edge_onnx.py
python src/polish_all_figures.py
```
