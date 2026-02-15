#!/usr/bin/env python3
"""Train a medical NER model following Algorithm 1 from the paper.

Usage:
    python scripts/train_ner.py --config configs/default.yaml
    python scripts/train_ner.py --model pubmedbert --dataset ncbi_disease
    python scripts/train_ner.py --model clinicalbert --dataset bc5cdr
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config, ModelConfig, TrainingConfig
from src.utils.logger import get_logger
from src.models.medical_ner import MedicalNERModel, MEDICAL_NER_LABELS
from src.models.trainer import MedicalTrainer
from src.data.dataset_loader import MedicalDatasetLoader, NERDataset

logger = get_logger("train_ner")


def main():
    parser = argparse.ArgumentParser(description="Train Medical NER Model")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--model", type=str, default="pubmedbert",
                        choices=["pubmedbert", "clinicalbert", "biobert"],
                        help="Pretrained model name")
    parser.add_argument("--dataset", type=str, default="ncbi_disease",
                        choices=["ncbi_disease", "bc5cdr", "custom"],
                        help="Dataset to train on")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to custom CoNLL dataset")
    parser.add_argument("--output_dir", type=str, default="outputs/models/ner")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Override with CLI args
    if args.epochs:
        config.training.epochs = args.epochs
    if args.lr:
        config.training.learning_rate = args.lr
    if args.batch_size:
        config.training.batch_size = args.batch_size

    logger.info(f"Training NER model: {args.model} on {args.dataset}")
    logger.info(f"Config: lr={config.training.learning_rate}, "
                f"batch_size={config.training.batch_size}, "
                f"epochs={config.training.epochs}")

    # Step 1: Load pretrained model and tokenizer
    model = MedicalNERModel(model_name=args.model, labels=MEDICAL_NER_LABELS)

    # Step 2-3: Load and split dataset
    if args.dataset == "ncbi_disease":
        data_splits = MedicalDatasetLoader.load_ncbi_disease()
        label2id = model.label2id
    elif args.dataset == "bc5cdr":
        data_splits = MedicalDatasetLoader.load_bc5cdr()
        label2id = model.label2id
    elif args.dataset == "custom" and args.data_path:
        samples = MedicalDatasetLoader.load_conll(args.data_path)
        train, val, test = MedicalDatasetLoader.stratified_patient_split(samples)
        data_splits = {"train": train, "validation": val, "test": test}
        label2id = model.label2id
    else:
        raise ValueError("Provide --data_path for custom dataset")

    # Create PyTorch datasets
    train_dataset = NERDataset(
        data_splits["train"], model.tokenizer, label2id,
        max_length=config.model.max_seq_length,
    )
    val_dataset = NERDataset(
        data_splits["validation"], model.tokenizer, label2id,
        max_length=config.model.max_seq_length,
    )
    test_dataset = NERDataset(
        data_splits["test"], model.tokenizer, label2id,
        max_length=config.model.max_seq_length,
    )

    logger.info(f"Dataset: train={len(train_dataset)}, "
                f"val={len(val_dataset)}, test={len(test_dataset)}")

    # Steps 4-18: Train
    trainer = MedicalTrainer(
        model=model,
        config=config.training,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        output_dir=args.output_dir,
        device=args.device,
    )

    results = trainer.train()

    # Report final metrics
    if "test_results" in results:
        test = results["test_results"]
        logger.info("=" * 50)
        logger.info("FINAL TEST RESULTS:")
        logger.info(f"  F1: {test.get('f1', 'N/A')}")
        logger.info(f"  MCC: {test.get('mcc', 'N/A')}")
        logger.info(f"  Sensitivity: {test.get('sensitivity', 'N/A')}")
        logger.info(f"  Specificity: {test.get('specificity', 'N/A')}")
        logger.info("=" * 50)


if __name__ == "__main__":
    main()
