# Self-Supervised Visual Traversability and Scene Understanding for Data-Efficient Autonomous Robots

This repository contains the complete implementation for data-efficient off-road robotics scene understanding and traversability estimation, investigating **DINOv2 Self-Supervised representations** under progressively reduced task-specific labeled data regimes (**100%**, **25%**, **10%**, and **5%**).

---

## 🚀 Key Features

- **RELLIS-3D Off-Road Dataset Pipeline**:
  - Full support for 20 semantic classes and automated 3-class navigation traversability affordance mapping (*Traversable*, *Non-Traversable*, *Uncertain/Risk*).
  - Sequence-stratified data splitting generating exact 100%, 25%, 10%, and 5% data regimes.
  - Built-in synthetic sample generator for rapid testing and offline pipeline verification.
- **Model Architectures**:
  - **Proposed Pipeline**: Meta's DINOv2 (`dinov2_vits14` and `dinov2_vitb14`) foundation models with frozen feature representations and lightweight dense prediction decoders (Linear Probe & All-MLP).
  - **Supervised Baselines**: ResNet-50 DeepLabV3+ with ImageNet pretraining.
  - **Risk-Aware Traversability Head**: Direct predictive entropy estimation for high-hazard regions (deep mud, puddles, tall grass).
- **Evaluation & Benchmarks**:
  - Pixel Accuracy (PA), Mean IoU (mIoU), Per-class IoU.
  - Traversability Precision, Recall, and F1-score.
  - Automated generation of label-efficiency degradation curves and per-class retention graphs.

---

## 📁 Repository Structure

```
.
├── configs/
│   ├── base_config.yaml             # Paths, device, resolution, and data fractions
│   ├── dinov2_ssl.yaml              # DINOv2 model and training hyperparameters
│   └── supervised_baseline.yaml     # DeepLabV3+ ResNet50 baseline configuration
├── src/
│   ├── data/
│   │   ├── class_mapping.py         # RELLIS-3D 20-class & 3-class traversability maps
│   │   ├── rellis3d_dataset.py      # PyTorch Dataset + synthetic generator
│   │   ├── split_generator.py       # Sequence-stratified 100/25/10/5% split builder
│   │   └── transforms.py            # Spatial & photometric augmentations
│   ├── models/
│   │   ├── dinov2_extractor.py      # DINOv2 feature extractor with patch unflattening
│   │   ├── decoders.py              # Linear probe and MLP segmentation heads
│   │   ├── baseline_deeplabv3.py    # Supervised DeepLabV3+ ResNet50 baseline
│   │   └── traversability_head.py   # Multi-task & predictive entropy risk head
│   ├── training/
│   │   ├── losses.py                # Combined Cross-Entropy + Soft Dice Loss
│   │   └── trainer.py               # Complete PyTorch training engine
│   ├── evaluation/
│   │   └── metrics.py               # mIoU, per-class IoU, traversability F1 metrics
│   └── visualization/
│       ├── overlay.py               # OpenCV 2x2 robotics dashboard overlay
│       └── plot_curves.py           # Publication-quality benchmark degradation curves
├── notebooks/
│   └── 02_colab_gpu_runner.ipynb    # Google Colab GPU notebook for cloud training
├── tests/
│   ├── test_data_pipeline.py        # Unit tests for data loaders and splits
│   └── test_models.py               # Unit tests for models, heads, and metrics
├── splits/                          # Generated split manifests (100%, 25%, 10%, 5%)
├── requirements.txt
└── run_experiments.py               # Master CLI entrypoint
```

---

## 🛠️ Quickstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
python -m pytest tests/ -v
```

### 3. Run Verification Experiment (with Synthetic Off-Road Scenes)
```bash
python run_experiments.py --create-synthetic --generate-splits --model dinov2 --fraction 100 --epochs 2 --batch-size 4
```

### 4. Run With Full RELLIS-3D Dataset
Place the RELLIS-3D sequences (`00000`, `00001`, `00002`, `00003`, `00004`) in `data/rellis3d/` and run:
```bash
# Generate splits
python run_experiments.py --data-root data/rellis3d --generate-splits

# Train Proposed DINOv2 on 10% data regime
python run_experiments.py --data-root data/rellis3d --model dinov2 --fraction 10 --epochs 20 --batch-size 8

# Train Supervised Baseline on 10% data regime
python run_experiments.py --data-root data/rellis3d --model supervised --fraction 10 --epochs 20 --batch-size 8
```
