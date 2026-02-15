"""Medical SLM fine-tuning trainer implementing Algorithm 1 from the paper.

Procedure:
1. Load pretrained model and tokenizer
2. Deidentify and preprocess dataset
3. Split data (stratified, patient-level)
4. Initialize: lr=2e-5, batch_size=16, epochs=3
5. Train with warmup, gradient clipping, class-weighted loss
6. Evaluate on val set each epoch (MCC, F1, AUPRC)
7. Early stopping
8. Final evaluation on held-out test set
"""

from __future__ import annotations

import os
import time
import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup
from typing import Any

from src.utils.config import TrainingConfig
from src.utils.logger import get_logger
from src.evaluation.metrics import MedicalMetrics

logger = get_logger(__name__)


class MedicalTrainer:
    """Trainer for fine-tuning medical SLMs following the paper's Algorithm 1."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainingConfig,
        train_dataset: Dataset,
        val_dataset: Dataset,
        test_dataset: Dataset | None = None,
        output_dir: str = "outputs/models",
        device: str | None = None,
    ):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.metrics = MedicalMetrics()
        self.best_metric = -float("inf")
        self.patience_counter = 0
        self.training_history: list[dict[str, Any]] = []

    def train(self) -> dict[str, Any]:
        """Execute full training procedure (Algorithm 1).

        Returns:
            Dictionary with training history and final test results.
        """
        logger.info("Starting medical SLM fine-tuning (Algorithm 1)")
        logger.info(f"Device: {self.device}")
        logger.info(f"Config: lr={self.config.learning_rate}, "
                     f"batch_size={self.config.batch_size}, "
                     f"epochs={self.config.epochs}")

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=False,
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        # Step 4: Initialize optimizer and scheduler
        optimizer = self._create_optimizer()
        total_steps = len(train_loader) * self.config.epochs // self.config.gradient_accumulation_steps
        warmup_steps = int(self.config.warmup_ratio * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        scaler = GradScaler() if self.config.fp16 and self.device.type == "cuda" else None
        logger.info(f"Total steps: {total_steps}, warmup: {warmup_steps}")

        # Step 6: Training loop
        global_step = 0
        for epoch in range(1, self.config.epochs + 1):
            logger.info(f"=== Epoch {epoch}/{self.config.epochs} ===")
            train_loss = self._train_epoch(
                train_loader, optimizer, scheduler, scaler, epoch
            )
            global_step += len(train_loader)

            # Step 13: Evaluate on validation set
            val_results = self._evaluate(val_loader, prefix="val")

            epoch_record = {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"val_{k}": v for k, v in val_results.items()},
            }
            self.training_history.append(epoch_record)

            logger.info(
                f"Epoch {epoch}: train_loss={train_loss:.4f}, "
                f"val_f1={val_results.get('f1', 0):.4f}, "
                f"val_mcc={val_results.get('mcc', 0):.4f}"
            )

            # Step 14-16: Early stopping check
            current_metric = val_results.get(self.config.early_stopping_metric, 0)
            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_results)
                logger.info(f"New best {self.config.early_stopping_metric}: {current_metric:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        # Step 18: Final evaluation on test set
        final_results = {"training_history": self.training_history}
        if self.test_dataset is not None:
            test_loader = DataLoader(
                self.test_dataset,
                batch_size=self.config.batch_size * 2,
                shuffle=False,
            )
            test_results = self._evaluate(test_loader, prefix="test")
            final_results["test_results"] = test_results
            logger.info(f"Test results: {test_results}")

        self._save_training_log(final_results)
        return final_results

    def _train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: GradScaler | None,
        epoch: int,
    ) -> float:
        """Train for one epoch with gradient clipping and mixed precision."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Step 8-9: Forward pass with optional mixed precision
            if scaler is not None:
                with autocast():
                    outputs = self.model(**batch)
                    loss = outputs["loss"] / self.config.gradient_accumulation_steps

                # Step 10: Backward pass
                scaler.scale(loss).backward()

                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
            else:
                outputs = self.model(**batch)
                loss = outputs["loss"] / self.config.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            num_batches += 1

            if step % 100 == 0:
                logger.info(
                    f"Epoch {epoch}, Step {step}/{len(train_loader)}, "
                    f"Loss: {loss.item() * self.config.gradient_accumulation_steps:.4f}"
                )

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _evaluate(
        self, data_loader: DataLoader, prefix: str = "val"
    ) -> dict[str, float]:
        """Evaluate model and compute medical metrics (MCC, F1, AUPRC)."""
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0.0
        num_batches = 0

        for batch in data_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)

            logits = outputs["logits"]
            if "loss" in outputs:
                total_loss += outputs["loss"].item()
            num_batches += 1

            # Handle NER (3D logits) vs classification (2D logits)
            if logits.dim() == 3:
                # NER: (batch, seq_len, num_labels)
                preds = torch.argmax(logits, dim=-1)
                labels = batch["labels"]
                mask = labels != -100

                for pred_seq, label_seq, m in zip(preds, labels, mask):
                    valid_preds = pred_seq[m].cpu().tolist()
                    valid_labels = label_seq[m].cpu().tolist()
                    all_preds.extend(valid_preds)
                    all_labels.extend(valid_labels)
            else:
                # Classification: (batch, num_labels)
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=-1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(batch["labels"].cpu().tolist())
                all_probs.extend(probs.cpu().numpy().tolist())

        results = {"loss": total_loss / max(num_batches, 1)}

        if all_preds:
            computed = self.metrics.compute_all(
                y_true=np.array(all_labels),
                y_pred=np.array(all_preds),
                y_prob=np.array(all_probs) if all_probs else None,
            )
            results.update(computed)

        return results

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create AdamW optimizer with weight decay (excluding bias/LayerNorm)."""
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        return AdamW(
            optimizer_grouped_parameters,
            lr=self.config.learning_rate,
            betas=self.config.adam_betas,
            eps=self.config.adam_epsilon,
        )

    def _save_checkpoint(self, epoch: int, metrics: dict):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / f"checkpoint-epoch-{epoch}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(self.model, "model"):
            self.model.model.save_pretrained(str(checkpoint_dir))
            if hasattr(self.model, "tokenizer"):
                self.model.tokenizer.save_pretrained(str(checkpoint_dir))
        else:
            torch.save(self.model.state_dict(), checkpoint_dir / "model.pt")

        with open(checkpoint_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        logger.info(f"Checkpoint saved to {checkpoint_dir}")

    def _save_training_log(self, results: dict):
        """Save training log to JSON."""
        log_path = self.output_dir / "training_log.json"
        with open(log_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Training log saved to {log_path}")
