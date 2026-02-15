"""Medical evaluation metrics following the paper's Table 7.

Implements all recommended metrics by task type:
- Disease Screening: Sensitivity, AUPRC (>95% sensitivity)
- Confirmatory Diagnosis: Specificity, PPV (>95% specificity)
- Risk Prediction: Brier Score, Calibration (Brier <0.15)
- Multi-class Classification: MCC, Macro-F1 (MCC >0.7)
- OCR Field Extraction: Exact Match Rate (>95% critical fields)
- OCR Character Recognition: CER, WER (<5% CER printed, <20% handwritten)
"""

from __future__ import annotations

import numpy as np
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


class MedicalMetrics:
    """Comprehensive medical evaluation metrics.

    The paper emphasizes that accuracy alone is dangerously misleading
    on imbalanced medical datasets. MCC is the most informative single
    metric for medical applications (Equation 1).
    """

    def compute_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray | None = None,
        average: str = "macro",
    ) -> dict[str, float]:
        """Compute all medical metrics.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted labels.
            y_prob: Prediction probabilities (for AUPRC, AUROC, Brier).
            average: Averaging method for multi-class ('macro', 'micro', 'weighted').

        Returns:
            Dictionary of metric name -> value.
        """
        results: dict[str, float] = {}

        # Core classification metrics
        results["accuracy"] = self.accuracy(y_true, y_pred)
        results["precision"] = self.precision(y_true, y_pred, average=average)
        results["recall"] = self.recall(y_true, y_pred, average=average)
        results["f1"] = self.f1_score(y_true, y_pred, average=average)
        results["sensitivity"] = self.sensitivity(y_true, y_pred)
        results["specificity"] = self.specificity(y_true, y_pred)

        # MCC: Most informative single metric (Equation 1)
        results["mcc"] = self.matthews_correlation_coefficient(y_true, y_pred)

        # Probability-based metrics
        if y_prob is not None:
            try:
                results["auprc"] = self.auprc(y_true, y_prob)
            except Exception:
                pass
            try:
                results["auroc"] = self.auroc(y_true, y_prob)
            except Exception:
                pass
            try:
                results["brier_score"] = self.brier_score(y_true, y_prob)
            except Exception:
                pass

        return results

    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Simple accuracy (WARNING: misleading on imbalanced data)."""
        return float(np.mean(y_true == y_pred))

    @staticmethod
    def precision(
        y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro"
    ) -> float:
        """Precision (Positive Predictive Value)."""
        from sklearn.metrics import precision_score
        return float(precision_score(y_true, y_pred, average=average, zero_division=0))

    @staticmethod
    def recall(
        y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro"
    ) -> float:
        """Recall (Sensitivity / True Positive Rate)."""
        from sklearn.metrics import recall_score
        return float(recall_score(y_true, y_pred, average=average, zero_division=0))

    @staticmethod
    def f1_score(
        y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro"
    ) -> float:
        """F1-Score (harmonic mean of precision and recall)."""
        from sklearn.metrics import f1_score
        return float(f1_score(y_true, y_pred, average=average, zero_division=0))

    @staticmethod
    def sensitivity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Sensitivity (Recall / True Positive Rate).

        Paramount for clinical safety: false negatives can be fatal.
        Clinical requirement: >95% for diagnosis, >98% for screening.
        """
        # For binary: sensitivity = TP / (TP + FN)
        unique_classes = np.unique(y_true)
        if len(unique_classes) <= 2:
            tp = np.sum((y_pred == 1) & (y_true == 1))
            fn = np.sum((y_pred == 0) & (y_true == 1))
            return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        else:
            # Macro-averaged sensitivity for multi-class
            sensitivities = []
            for cls in unique_classes:
                tp = np.sum((y_pred == cls) & (y_true == cls))
                fn = np.sum((y_pred != cls) & (y_true == cls))
                sensitivities.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            return float(np.mean(sensitivities))

    @staticmethod
    def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Specificity (True Negative Rate).

        Clinical requirement: >95% for confirmatory diagnosis.
        """
        unique_classes = np.unique(y_true)
        if len(unique_classes) <= 2:
            tn = np.sum((y_pred == 0) & (y_true == 0))
            fp = np.sum((y_pred == 1) & (y_true == 0))
            return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        else:
            specificities = []
            for cls in unique_classes:
                tn = np.sum((y_pred != cls) & (y_true != cls))
                fp = np.sum((y_pred == cls) & (y_true != cls))
                specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
            return float(np.mean(specificities))

    @staticmethod
    def matthews_correlation_coefficient(
        y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """Matthews Correlation Coefficient (Equation 1 from the paper).

        MCC = (TP * TN - FP * FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))

        Most informative single metric for medical applications.
        Range: [-1, 1], where 1 = perfect, 0 = random, -1 = inverse.
        Clinical threshold: MCC > 0.7 for multi-class classification.
        """
        from sklearn.metrics import matthews_corrcoef
        return float(matthews_corrcoef(y_true, y_pred))

    @staticmethod
    def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Area Under Precision-Recall Curve.

        Superior to AUROC for imbalanced datasets typical in disease screening.
        """
        from sklearn.metrics import average_precision_score

        if y_prob.ndim == 2:
            if y_prob.shape[1] == 2:
                return float(average_precision_score(y_true, y_prob[:, 1]))
            else:
                # Multi-class: macro average
                from sklearn.preprocessing import label_binarize
                classes = np.unique(y_true)
                y_true_bin = label_binarize(y_true, classes=classes)
                return float(average_precision_score(
                    y_true_bin, y_prob, average="macro"
                ))
        return float(average_precision_score(y_true, y_prob))

    @staticmethod
    def auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Area Under ROC Curve."""
        from sklearn.metrics import roc_auc_score

        if y_prob.ndim == 2:
            if y_prob.shape[1] == 2:
                return float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                return float(roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average="macro"
                ))
        return float(roc_auc_score(y_true, y_prob))

    @staticmethod
    def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Brier Score for calibration assessment.

        Clinical threshold: Brier < 0.15 for risk prediction.
        Lower is better. Range: [0, 1].
        """
        from sklearn.metrics import brier_score_loss

        if y_prob.ndim == 2:
            y_prob = y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob.max(axis=1)
        return float(brier_score_loss(y_true, y_prob))

    @staticmethod
    def character_error_rate(reference: str, hypothesis: str) -> float:
        """Character Error Rate (CER) for OCR evaluation.

        CER = (S + D + I) / N
        where S=substitutions, D=deletions, I=insertions, N=reference length.

        Clinical threshold: <5% for printed, <20% for handwritten.
        """
        if not reference:
            return 0.0 if not hypothesis else 1.0

        ref = list(reference)
        hyp = list(hypothesis)
        d = _edit_distance(ref, hyp)
        return d / len(ref)

    @staticmethod
    def word_error_rate(reference: str, hypothesis: str) -> float:
        """Word Error Rate (WER) for OCR evaluation."""
        if not reference:
            return 0.0 if not hypothesis else 1.0

        ref = reference.split()
        hyp = hypothesis.split()
        d = _edit_distance(ref, hyp)
        return d / len(ref)

    @staticmethod
    def exact_match_rate(
        references: list[str], hypotheses: list[str]
    ) -> float:
        """Exact Match Rate for OCR field extraction.

        Clinical threshold: >95% for critical fields.
        """
        if not references:
            return 0.0
        matches = sum(
            1 for ref, hyp in zip(references, hypotheses)
            if ref.strip() == hyp.strip()
        )
        return matches / len(references)

    @staticmethod
    def entity_level_f1(
        true_entities: list[list[tuple[str, int, int]]],
        pred_entities: list[list[tuple[str, int, int]]],
    ) -> dict[str, float]:
        """Entity-level F1 for NER evaluation (strict matching).

        Entities must match both type and exact span boundaries.
        """
        tp = 0
        fp = 0
        fn = 0

        for true_ents, pred_ents in zip(true_entities, pred_entities):
            true_set = set(true_ents)
            pred_set = set(pred_ents)
            tp += len(true_set & pred_set)
            fp += len(pred_set - true_set)
            fn += len(true_set - pred_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {"precision": precision, "recall": recall, "f1": f1}


def _edit_distance(ref: list, hyp: list) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    n = len(ref)
    m = len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1],  # substitution
                )

    return dp[n][m]
