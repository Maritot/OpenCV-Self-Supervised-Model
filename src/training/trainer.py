"""
PyTorch Training Engine for Semantic Segmentation and Traversability Models.
Includes mixed-precision (AMP), learning rate scheduling, validation metrics, and checkpointing.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import SegmentationMetrics, TraversabilityMetrics
from src.data.class_mapping import RELLIS3D_CLASSES, semantic_to_traversability, IGNORE_INDEX


class SegmentationTrainer:
    """
    Standardized trainer supporting both supervised and self-supervised architectures.
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[Any] = None,
        device: str = "cpu",
        output_dir: str = "runs/exp_default",
        num_classes: int = 20
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_classes = num_classes

        self.seg_metrics = SegmentationMetrics(num_classes=num_classes, class_names=RELLIS3D_CLASSES, ignore_index=IGNORE_INDEX)
        self.trav_metrics = TraversabilityMetrics(ignore_index=IGNORE_INDEX)

        self.history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "val_mIoU": [],
            "val_pixel_acc": [],
            "val_trav_f1": []
        }
        self.best_miou = 0.0

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]", leave=False)

        for batch in pbar:
            images = batch["image"].to(self.device)
            targets = batch["semantic_mask"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        avg_loss = total_loss / max(1, len(self.train_loader))
        return avg_loss

    @torch.no_grad()
    def evaluate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        self.seg_metrics.reset()
        self.trav_metrics.reset()
        total_loss = 0.0

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            targets = batch["semantic_mask"].to(self.device)
            trav_targets = batch["traversability_mask"].cpu().numpy()

            logits = self.model(images)
            loss = self.criterion(logits, targets)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            targets_np = targets.cpu().numpy()

            self.seg_metrics.update(preds, targets_np)

            # Compute traversability affordance from semantic predictions
            trav_preds = semantic_to_traversability(preds)
            self.trav_metrics.update(trav_preds, trav_targets)

        results = self.seg_metrics.compute()
        trav_results = self.trav_metrics.compute()
        results.update(trav_results)
        results["val_loss"] = total_loss / max(1, len(self.val_loader))

        return results

    def fit(self, num_epochs: int) -> Dict[str, list]:
        """Runs complete training and evaluation lifecycle."""
        print(f"\n[Trainer] Starting training for {num_epochs} epochs on device: {self.device}")

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            eval_results = self.evaluate(epoch)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(eval_results["val_loss"])
            self.history["val_mIoU"].append(eval_results["mIoU"])
            self.history["val_pixel_acc"].append(eval_results["Pixel_Accuracy"])
            self.history["val_trav_f1"].append(eval_results["Mean_Traversability_F1"])

            current_lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {eval_results['val_loss']:.4f} | "
                f"mIoU: {eval_results['mIoU']*100:.2f}% | "
                f"Trav F1: {eval_results['Mean_Traversability_F1']*100:.2f}% | "
                f"LR: {current_lr:.6f}"
            )

            # Save checkpoint
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "eval_results": eval_results,
                "history": self.history
            }
            torch.save(checkpoint, self.output_dir / "last_checkpoint.pth")

            if eval_results["mIoU"] > self.best_miou:
                self.best_miou = eval_results["mIoU"]
                torch.save(checkpoint, self.output_dir / "best_model.pth")
                print(f"  >>> Best model saved! (mIoU: {self.best_miou*100:.2f}%)")

        # Save metrics log
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history
