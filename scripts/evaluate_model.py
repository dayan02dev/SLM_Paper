#!/usr/bin/env python3
"""Evaluate a medical SLM against clinical deployment thresholds.

Performs clinical validation following STARD-AI guidelines and
generates a comprehensive report.

Usage:
    python scripts/evaluate_model.py --model outputs/models/ner/checkpoint-epoch-3 \
        --dataset ncbi_disease --context clinical_diagnosis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.evaluation.clinical_validator import ClinicalValidator
from src.evaluation.metrics import MedicalMetrics

logger = get_logger("evaluate")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Medical SLM")
    parser.add_argument("--model", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--dataset", type=str, default="ncbi_disease")
    parser.add_argument("--context", type=str, default="clinical_diagnosis",
                        choices=[
                            "clinical_diagnosis", "insurance_claims",
                            "research_extraction", "critical_care_screening",
                            "ocr_printed", "ocr_handwritten",
                        ])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default="outputs/results/evaluation.json")
    args = parser.parse_args()

    config = load_config(args.config)
    validator = ClinicalValidator()
    metrics = MedicalMetrics()

    logger.info(f"Evaluating model: {args.model}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Deployment context: {args.context}")

    # Load model and run predictions
    from src.models.medical_ner import MedicalNERModel
    from src.data.dataset_loader import MedicalDatasetLoader, NERDataset
    from torch.utils.data import DataLoader
    import torch

    model = MedicalNERModel(model_name=args.model)

    if args.dataset == "ncbi_disease":
        data = MedicalDatasetLoader.load_ncbi_disease()
        test_samples = data["test"]
    elif args.dataset == "bc5cdr":
        data = MedicalDatasetLoader.load_bc5cdr()
        test_samples = data["test"]
    else:
        test_samples = MedicalDatasetLoader.load_conll(args.dataset)

    test_dataset = NERDataset(
        test_samples, model.tokenizer, model.label2id,
        max_length=config.model.max_seq_length,
    )

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Collect predictions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs["logits"]
            preds = torch.argmax(logits, dim=-1)
            labels = batch["labels"]
            mask = labels != -100

            for pred_seq, label_seq, m in zip(preds, labels, mask):
                all_preds.extend(pred_seq[m].cpu().tolist())
                all_labels.extend(label_seq[m].cpu().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    # Clinical validation
    result = validator.validate(
        y_true, y_pred,
        deployment_context=args.context,
    )

    # Generate STARD-AI report
    report = validator.generate_stard_ai_report(
        result,
        model_info={"model_path": args.model, "dataset": args.dataset},
    )

    # Log results
    logger.info("=" * 60)
    logger.info(f"VALIDATION: {'PASSED' if result.passed else 'FAILED'}")
    logger.info(f"Metrics:")
    for k, v in sorted(result.metrics.items()):
        logger.info(f"  {k}: {v:.4f}")
    if result.failures:
        logger.info("Failures:")
        for f in result.failures:
            logger.info(f"  - {f}")
    if result.warnings:
        logger.info("Warnings:")
        for w in result.warnings:
            logger.info(f"  - {w}")
    logger.info("=" * 60)

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
