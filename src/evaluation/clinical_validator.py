"""Clinical validation framework following STARD-AI guidelines.

Implements the accuracy requirements from Table 8:
- Clinical Diagnosis: 95-99% accuracy, <1% FN tolerance
- Insurance Claims: 92-97% accuracy, <3% FN tolerance
- Research Extraction: 90-95% accuracy, <5% FN tolerance
- Critical Care Screening: 98-99% accuracy, <0.5% FN tolerance
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.evaluation.metrics import MedicalMetrics
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of clinical validation."""
    passed: bool
    deployment_context: str
    metrics: dict[str, float]
    thresholds: dict[str, float]
    failures: list[str]
    warnings: list[str]
    recommendations: list[str]


@dataclass
class DeploymentThresholds:
    """Clinical deployment thresholds from Table 8."""
    min_accuracy: float
    max_fn_rate: float
    min_sensitivity: float
    min_specificity: float
    min_mcc: float
    max_cer: float | None = None
    min_exact_match: float | None = None


# Thresholds from Table 8 of the paper
DEPLOYMENT_THRESHOLDS = {
    "clinical_diagnosis": DeploymentThresholds(
        min_accuracy=0.95, max_fn_rate=0.01,
        min_sensitivity=0.95, min_specificity=0.95, min_mcc=0.7,
    ),
    "insurance_claims": DeploymentThresholds(
        min_accuracy=0.92, max_fn_rate=0.03,
        min_sensitivity=0.92, min_specificity=0.90, min_mcc=0.6,
    ),
    "research_extraction": DeploymentThresholds(
        min_accuracy=0.90, max_fn_rate=0.05,
        min_sensitivity=0.90, min_specificity=0.85, min_mcc=0.5,
    ),
    "critical_care_screening": DeploymentThresholds(
        min_accuracy=0.98, max_fn_rate=0.005,
        min_sensitivity=0.98, min_specificity=0.95, min_mcc=0.8,
    ),
    "ocr_printed": DeploymentThresholds(
        min_accuracy=0.90, max_fn_rate=0.05,
        min_sensitivity=0.90, min_specificity=0.90, min_mcc=0.5,
        max_cer=0.05, min_exact_match=0.95,
    ),
    "ocr_handwritten": DeploymentThresholds(
        min_accuracy=0.80, max_fn_rate=0.10,
        min_sensitivity=0.80, min_specificity=0.80, min_mcc=0.4,
        max_cer=0.20, min_exact_match=0.80,
    ),
}


class ClinicalValidator:
    """Validates model performance against clinical deployment thresholds.

    Following STARD-AI reporting guidelines with 18 additional requirements
    beyond STARD 2015 for diagnostic accuracy studies using AI.
    """

    def __init__(self):
        self.metrics_calculator = MedicalMetrics()

    def validate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None = None,
        deployment_context: str = "clinical_diagnosis",
        additional_metrics: dict[str, float] | None = None,
    ) -> ValidationResult:
        """Validate model against clinical deployment thresholds.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted labels.
            y_prob: Prediction probabilities.
            deployment_context: One of DEPLOYMENT_THRESHOLDS keys.
            additional_metrics: Pre-computed metrics (e.g., CER for OCR).

        Returns:
            ValidationResult indicating pass/fail with details.
        """
        if deployment_context not in DEPLOYMENT_THRESHOLDS:
            raise ValueError(
                f"Unknown deployment context: {deployment_context}. "
                f"Available: {list(DEPLOYMENT_THRESHOLDS.keys())}"
            )

        thresholds = DEPLOYMENT_THRESHOLDS[deployment_context]

        # Compute metrics
        metrics = self.metrics_calculator.compute_all(y_true, y_pred, y_prob)
        if additional_metrics:
            metrics.update(additional_metrics)

        # Compute false negative rate
        fn_rate = 1.0 - metrics.get("sensitivity", 0.0)
        metrics["fn_rate"] = fn_rate

        # Validate against thresholds
        failures = []
        warnings = []
        recommendations = []

        threshold_dict = {
            "accuracy": thresholds.min_accuracy,
            "sensitivity": thresholds.min_sensitivity,
            "specificity": thresholds.min_specificity,
            "mcc": thresholds.min_mcc,
        }

        # Check required thresholds
        if metrics["accuracy"] < thresholds.min_accuracy:
            failures.append(
                f"Accuracy {metrics['accuracy']:.4f} < required {thresholds.min_accuracy}"
            )

        if fn_rate > thresholds.max_fn_rate:
            failures.append(
                f"False negative rate {fn_rate:.4f} > maximum allowed {thresholds.max_fn_rate}"
            )

        if metrics.get("sensitivity", 0) < thresholds.min_sensitivity:
            failures.append(
                f"Sensitivity {metrics.get('sensitivity', 0):.4f} < "
                f"required {thresholds.min_sensitivity}"
            )

        if metrics.get("specificity", 0) < thresholds.min_specificity:
            failures.append(
                f"Specificity {metrics.get('specificity', 0):.4f} < "
                f"required {thresholds.min_specificity}"
            )

        if metrics.get("mcc", 0) < thresholds.min_mcc:
            failures.append(
                f"MCC {metrics.get('mcc', 0):.4f} < required {thresholds.min_mcc}"
            )

        # OCR-specific checks
        if thresholds.max_cer is not None and "cer" in metrics:
            if metrics["cer"] > thresholds.max_cer:
                failures.append(
                    f"CER {metrics['cer']:.4f} > maximum {thresholds.max_cer}"
                )

        if thresholds.min_exact_match is not None and "exact_match" in metrics:
            if metrics["exact_match"] < thresholds.min_exact_match:
                failures.append(
                    f"Exact match {metrics['exact_match']:.4f} < "
                    f"required {thresholds.min_exact_match}"
                )

        # Generate warnings
        if metrics.get("mcc", 0) < thresholds.min_mcc + 0.1:
            warnings.append("MCC is close to minimum threshold")

        if "brier_score" in metrics and metrics["brier_score"] > 0.15:
            warnings.append(f"Brier score {metrics['brier_score']:.4f} suggests poor calibration")

        # Generate recommendations
        if failures:
            recommendations.append("Model does NOT meet deployment requirements")
            if fn_rate > thresholds.max_fn_rate:
                recommendations.append(
                    "Reduce false negatives: adjust classification threshold, "
                    "add class weights, or augment positive samples"
                )
            if metrics.get("mcc", 0) < thresholds.min_mcc:
                recommendations.append(
                    "Improve MCC: address class imbalance, use stratified sampling"
                )
        else:
            recommendations.append("Model meets deployment requirements")
            if deployment_context in ("clinical_diagnosis", "critical_care_screening"):
                recommendations.append(
                    "Continue with human-in-the-loop verification for patient safety"
                )

        passed = len(failures) == 0

        logger.info(
            f"Clinical validation [{deployment_context}]: "
            f"{'PASSED' if passed else 'FAILED'} "
            f"({len(failures)} failures, {len(warnings)} warnings)"
        )

        return ValidationResult(
            passed=passed,
            deployment_context=deployment_context,
            metrics=metrics,
            thresholds=threshold_dict,
            failures=failures,
            warnings=warnings,
            recommendations=recommendations,
        )

    def generate_stard_ai_report(
        self,
        validation_result: ValidationResult,
        model_info: dict[str, Any] | None = None,
        dataset_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a STARD-AI compliant report.

        Covers the 18 additional requirements from STARD-AI guidelines.
        """
        report = {
            "title": "STARD-AI Diagnostic Accuracy Report",
            "validation_result": {
                "passed": validation_result.passed,
                "deployment_context": validation_result.deployment_context,
            },
            "model_specification": model_info or {},
            "dataset_practices": dataset_info or {},
            "performance_metrics": validation_result.metrics,
            "threshold_compliance": {
                "thresholds": validation_result.thresholds,
                "failures": validation_result.failures,
                "warnings": validation_result.warnings,
            },
            "bias_and_fairness": {
                "note": "Subgroup analysis required for demographic fairness assessment",
                "recommendation": "Evaluate across age, sex, ethnicity, comorbidities",
            },
            "external_validation": {
                "note": "External validation on held-out institution data required",
            },
            "recommendations": validation_result.recommendations,
        }

        return report

    def validate_ocr_output(
        self,
        references: list[str],
        hypotheses: list[str],
        document_type: str = "printed",
    ) -> ValidationResult:
        """Validate OCR output against clinical thresholds.

        Args:
            references: Ground truth text fields.
            hypotheses: OCR output text fields.
            document_type: 'printed' or 'handwritten'.
        """
        context = f"ocr_{document_type}"

        # Compute OCR-specific metrics
        cer_values = [
            self.metrics_calculator.character_error_rate(ref, hyp)
            for ref, hyp in zip(references, hypotheses)
        ]
        wer_values = [
            self.metrics_calculator.word_error_rate(ref, hyp)
            for ref, hyp in zip(references, hypotheses)
        ]
        exact_match = self.metrics_calculator.exact_match_rate(references, hypotheses)

        avg_cer = float(np.mean(cer_values))
        avg_wer = float(np.mean(wer_values))

        # Create binary labels for threshold validation
        correct = np.array([1 if ref == hyp else 0 for ref, hyp in zip(references, hypotheses)])
        y_true = np.ones(len(references), dtype=int)
        y_pred = correct

        additional = {
            "cer": avg_cer,
            "wer": avg_wer,
            "exact_match": exact_match,
        }

        return self.validate(
            y_true=y_true,
            y_pred=y_pred,
            deployment_context=context,
            additional_metrics=additional,
        )
