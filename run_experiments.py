"""
Master CLI Runner for Self-Supervised Traversability & Scene Understanding Experiments.
Supports synthetic data generation, split generation, training, and benchmarking.
"""

import os
import argparse
import yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.data import (
    Rellis3DDataset,
    generate_data_efficiency_splits,
    RELLIS3D_CLASSES,
    IGNORE_INDEX
)
from src.models import (
    DINOv2Segmentor,
    SupervisedDeepLabV3
)
from src.training import (
    CombinedSegmentationLoss,
    SegmentationTrainer
)
from src.visualization import (
    plot_label_efficiency_curve,
    create_dashboard_panel
)


def load_yaml(file_path: str):
    with open(file_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Self-Supervised Traversability & Scene Understanding Runner")
    parser.add_argument("--create-synthetic", action="store_true", help="Generate synthetic sample dataset for testing")
    parser.add_argument("--generate-splits", action="store_true", help="Generate 100%, 25%, 10%, 5% splits")
    parser.add_argument("--model", type=str, choices=["dinov2", "supervised"], default="dinov2", help="Model to train")
    parser.add_argument("--fraction", type=int, choices=[100, 25, 10, 5], default=100, help="Data fraction percentage")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cpu', 'cuda', 'auto')")
    parser.add_argument("--data-root", type=str, default="data/rellis3d", help="Dataset root path")
    args = parser.parse_args()

    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"[*] Execution device: {device.upper()}")

    # 1. Synthetic dataset creation
    if args.create_synthetic or not Path(args.data_root).exists():
        print(f"[*] Setting up synthetic sample dataset at {args.data_root}...")
        Rellis3DDataset.create_synthetic_dataset(output_dir=args.data_root, num_samples=16)

    # 2. Split generation
    if args.generate_splits or not Path("splits/test.txt").exists():
        print("[*] Generating data-efficiency splits (100%, 25%, 10%, 5%)...")
        generate_data_efficiency_splits(dataset_root=args.data_root, output_dir="splits")

    # 3. Model & Data preparation
    train_split = f"splits/train_{args.fraction:03d}.txt"
    test_split = "splits/test.txt"

    print(f"[*] Loading training split: {train_split}")
    train_dataset = Rellis3DDataset(root_dir=args.data_root, split_file=train_split, is_training=True)
    val_dataset = Rellis3DDataset(root_dir=args.data_root, split_file=test_split, is_training=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=(len(train_dataset) > args.batch_size)
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialize selected model
    if args.model == "dinov2":
        print("[*] Instantiating Proposed Model: DINOv2 (Frozen Backbone + MLP Decoder)...")
        model = DINOv2Segmentor(model_name="dinov2_vits14", num_classes=20, decoder_type="mlp", freeze_backbone=True)
    else:
        print("[*] Instantiating Supervised Baseline: DeepLabV3+ (ResNet-50)...")
        model = SupervisedDeepLabV3(num_classes=20, pretrained=False)

    criterion = CombinedSegmentationLoss(num_classes=20, dice_weight=0.5, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    output_dir = f"runs/exp_{args.model}_{args.fraction:03d}pct"
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        output_dir=output_dir,
        num_classes=20
    )

    trainer.fit(num_epochs=args.epochs)
    print(f"[SUCCESS] Experiment complete. Checkpoints and history saved to: {output_dir}")


if __name__ == "__main__":
    main()
