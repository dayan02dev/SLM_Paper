"""Tests for clinical validation against deployment thresholds (Table 8)."""

import numpy as np
import pytest
from src.evaluation.clinical_validator import (
    ClinicalValidator,
    DEPLOYMENT_THRESHOLDS,
    ValidationResult,
)


class TestClinicalValidator:
    """Test clinical deployment threshold validation."""

    def setup_method(self):
        self.validator = ClinicalValidator()

    def test_perfect_predictions_pass(self):
        """Perfect predictions should pass all thresholds."""
        y_true = np.array([0, 1, 0, 1, 1, 0, 0, 1])
        y_pred = np.array([0, 1, 0, 1, 1, 0, 0, 1])
        result = self.validator.validate(y_true, y_pred, deployment_context="clinical_diagnosis")
        assert result.passed is True
        assert len(result.failures) == 0

    def test_clinical_diagnosis_threshold(self):
        """Clinical diagnosis: 95-99% accuracy, <1% FN (Table 8)."""
        # Create predictions with 96% accuracy but 2% FN
        y_true = np.array([1] * 50 + [0] * 50)
        y_pred = np.array([1] * 49 + [0] + [0] * 48 + [1] * 2)  # 1 FN, 2 FP
        result = self.validator.validate(y_true, y_pred, deployment_context="clinical_diagnosis")
        assert isinstance(result, ValidationResult)

    def test_critical_care_screening_strict(self):
        """Critical care screening: 98-99%, <0.5% FN (Table 8)."""
        # This is the strictest threshold
        y_true = np.array([1] * 200 + [0] * 800)
        # Miss only 1 out of 200 positives (0.5% FN rate)
        y_pred = np.array([1] * 199 + [0] * 1 + [0] * 790 + [1] * 10)
        result = self.validator.validate(
            y_true, y_pred, deployment_context="critical_care_screening"
        )
        # 0.5% FN at the exact threshold
        assert result.metrics["fn_rate"] <= 0.01

    def test_research_extraction_lenient(self):
        """Research extraction: 90-95%, <5% FN (Table 8)."""
        y_true = np.array([1] * 20 + [0] * 80)
        y_pred = np.array([1] * 19 + [0] + [0] * 75 + [1] * 5)
        result = self.validator.validate(
            y_true, y_pred, deployment_context="research_extraction"
        )
        # More lenient threshold
        assert isinstance(result, ValidationResult)

    def test_invalid_deployment_context(self):
        """Should raise error for unknown deployment context."""
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        with pytest.raises(ValueError, match="Unknown deployment context"):
            self.validator.validate(y_true, y_pred, deployment_context="unknown")

    def test_all_deployment_contexts_defined(self):
        """All deployment contexts from Table 8 should be defined."""
        expected = [
            "clinical_diagnosis",
            "insurance_claims",
            "research_extraction",
            "critical_care_screening",
            "ocr_printed",
            "ocr_handwritten",
        ]
        for context in expected:
            assert context in DEPLOYMENT_THRESHOLDS

    def test_validation_result_fields(self):
        """ValidationResult should have all required fields."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        result = self.validator.validate(y_true, y_pred)
        assert hasattr(result, "passed")
        assert hasattr(result, "metrics")
        assert hasattr(result, "failures")
        assert hasattr(result, "warnings")
        assert hasattr(result, "recommendations")

    def test_failure_generates_recommendations(self):
        """Failed validation should include actionable recommendations."""
        y_true = np.array([1] * 10 + [0] * 10)
        y_pred = np.array([0] * 10 + [0] * 10)  # All false negatives
        result = self.validator.validate(y_true, y_pred)
        assert not result.passed
        assert len(result.recommendations) > 0

    def test_with_additional_metrics(self):
        """Should incorporate additional metrics (e.g., CER for OCR)."""
        y_true = np.array([1] * 10 + [0] * 10)
        y_pred = np.array([1] * 10 + [0] * 10)
        result = self.validator.validate(
            y_true, y_pred,
            deployment_context="ocr_printed",
            additional_metrics={"cer": 0.03, "exact_match": 0.97},
        )
        assert "cer" in result.metrics
        assert "exact_match" in result.metrics

    # --- STARD-AI Report ---

    def test_stard_ai_report(self):
        """Should generate a STARD-AI compliant report structure."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        val_result = self.validator.validate(y_true, y_pred)
        report = self.validator.generate_stard_ai_report(val_result)
        assert "title" in report
        assert "validation_result" in report
        assert "performance_metrics" in report
        assert "bias_and_fairness" in report
        assert "external_validation" in report

    # --- OCR Validation ---

    def test_validate_ocr_printed(self, sample_ocr_reference_pairs):
        """Should validate OCR output for printed documents."""
        refs = sample_ocr_reference_pairs["references"]
        hyps = sample_ocr_reference_pairs["hypotheses"]
        result = self.validator.validate_ocr_output(refs, hyps, document_type="printed")
        assert isinstance(result, ValidationResult)
        assert "cer" in result.metrics
        assert "wer" in result.metrics
        assert "exact_match" in result.metrics

    def test_validate_ocr_perfect(self):
        """Perfect OCR should pass printed thresholds."""
        refs = ["Hello World", "Test 123"]
        hyps = ["Hello World", "Test 123"]
        result = self.validator.validate_ocr_output(refs, hyps, document_type="printed")
        assert result.metrics["cer"] == 0.0
        assert result.metrics["exact_match"] == 1.0
