"""Comprehensive tests for medical evaluation metrics.

Tests all metrics from Table 7 of the paper:
- MCC (Matthews Correlation Coefficient, Equation 1)
- Sensitivity/Specificity
- AUPRC/AUROC
- Brier Score
- CER/WER
- Exact Match Rate
- Entity-level F1
"""

import numpy as np
import pytest
from src.evaluation.metrics import MedicalMetrics, _edit_distance


class TestMedicalMetrics:
    """Test core medical evaluation metrics."""

    def setup_method(self):
        self.metrics = MedicalMetrics()

    # --- MCC Tests (Equation 1) ---

    def test_mcc_perfect_prediction(self):
        """MCC should be 1.0 for perfect predictions."""
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 1, 0])
        assert self.metrics.matthews_correlation_coefficient(y_true, y_pred) == pytest.approx(1.0)

    def test_mcc_random_prediction(self):
        """MCC should be near 0 for random predictions on balanced data."""
        np.random.seed(42)
        y_true = np.array([0, 1] * 500)
        y_pred = np.random.randint(0, 2, size=1000)
        mcc = self.metrics.matthews_correlation_coefficient(y_true, y_pred)
        assert abs(mcc) < 0.15  # Should be close to 0

    def test_mcc_inverse_prediction(self):
        """MCC should be -1.0 for perfectly inverse predictions."""
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([1, 0, 1, 0, 0, 1])
        assert self.metrics.matthews_correlation_coefficient(y_true, y_pred) == pytest.approx(-1.0)

    def test_mcc_imbalanced_dataset(self):
        """MCC should handle imbalanced datasets (common in medical data)."""
        # 95% negative, 5% positive (typical disease screening)
        y_true = np.array([0] * 95 + [1] * 5)
        y_pred = np.array([0] * 100)  # Always predicts negative
        mcc = self.metrics.matthews_correlation_coefficient(y_true, y_pred)
        assert mcc == 0.0  # MCC correctly identifies this as uninformative

    def test_mcc_clinical_threshold(self):
        """Verify MCC > 0.7 threshold from Table 7."""
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
        y_pred = np.array([0, 1, 1, 0, 1, 0, 1, 0, 0, 0])
        mcc = self.metrics.matthews_correlation_coefficient(y_true, y_pred)
        assert mcc > 0.7

    # --- Sensitivity/Specificity Tests ---

    def test_sensitivity_perfect(self):
        """Sensitivity should be 1.0 when all positives are detected."""
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 1])  # FP is ok for sensitivity
        assert self.metrics.sensitivity(y_true, y_pred) == 1.0

    def test_sensitivity_zero(self):
        """Sensitivity should be 0 when no positives are detected."""
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0])
        assert self.metrics.sensitivity(y_true, y_pred) == 0.0

    def test_specificity_perfect(self):
        """Specificity should be 1.0 when all negatives are correct."""
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 0, 0, 1, 0])  # FN is ok for specificity
        assert self.metrics.specificity(y_true, y_pred) == 1.0

    def test_sensitivity_clinical_screening_threshold(self):
        """Critical care screening needs >98% sensitivity (Table 8)."""
        y_true = np.array([1] * 100 + [0] * 900)
        y_pred = np.array([1] * 99 + [0] + [0] * 880 + [1] * 20)
        sens = self.metrics.sensitivity(y_true, y_pred)
        assert sens >= 0.98  # Must not miss more than 2 positives per 100

    def test_sensitivity_multiclass(self):
        """Sensitivity should handle multi-class data."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        assert self.metrics.sensitivity(y_true, y_pred) == 1.0

    # --- AUPRC/AUROC Tests ---

    def test_auprc_perfect(self):
        """AUPRC should be 1.0 for perfect probability predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.9, 0.95])
        assert self.metrics.auprc(y_true, y_prob) == pytest.approx(1.0)

    def test_auprc_with_2d_probs(self):
        """AUPRC should handle 2D probability arrays."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.05, 0.95]])
        auprc = self.metrics.auprc(y_true, y_prob)
        assert auprc == pytest.approx(1.0)

    def test_auroc_random(self):
        """AUROC should be ~0.5 for random predictions."""
        np.random.seed(42)
        y_true = np.array([0, 1] * 100)
        y_prob = np.random.random(200)
        auroc = self.metrics.auroc(y_true, y_prob)
        assert 0.35 < auroc < 0.65

    # --- Brier Score Tests ---

    def test_brier_score_perfect(self):
        """Brier score should be 0 for perfect probability predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
        assert self.metrics.brier_score(y_true, y_prob) == pytest.approx(0.0)

    def test_brier_score_threshold(self):
        """Brier < 0.15 for risk prediction (Table 7)."""
        y_true = np.array([1, 0, 1, 0, 1, 1, 0, 0])
        y_prob = np.array([
            [0.1, 0.9], [0.85, 0.15], [0.2, 0.8], [0.9, 0.1],
            [0.15, 0.85], [0.25, 0.75], [0.8, 0.2], [0.7, 0.3],
        ])
        brier = self.metrics.brier_score(y_true, y_prob)
        assert brier < 0.15

    # --- Compute All Tests ---

    def test_compute_all_returns_all_metrics(self, binary_classification_data):
        """compute_all should return all expected metric keys."""
        y_true, y_pred, y_prob = binary_classification_data
        results = self.metrics.compute_all(y_true, y_pred, y_prob)

        expected_keys = [
            "accuracy", "precision", "recall", "f1",
            "sensitivity", "specificity", "mcc",
        ]
        for key in expected_keys:
            assert key in results, f"Missing metric: {key}"

    def test_compute_all_without_probs(self):
        """compute_all should work without probability predictions."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        results = self.metrics.compute_all(y_true, y_pred)
        assert "f1" in results
        assert "auprc" not in results


class TestOCRMetrics:
    """Test OCR evaluation metrics (CER, WER, Exact Match)."""

    def setup_method(self):
        self.metrics = MedicalMetrics()

    # --- CER Tests ---

    def test_cer_identical(self):
        """CER should be 0 for identical strings."""
        assert self.metrics.character_error_rate("hello", "hello") == 0.0

    def test_cer_completely_wrong(self):
        """CER should be 1.0+ for completely different strings."""
        cer = self.metrics.character_error_rate("abc", "xyz")
        assert cer == 1.0

    def test_cer_empty_reference(self):
        """CER should be 0 for empty reference and hypothesis."""
        assert self.metrics.character_error_rate("", "") == 0.0

    def test_cer_empty_reference_nonempty_hyp(self):
        """CER should be 1.0 for empty reference, non-empty hypothesis."""
        assert self.metrics.character_error_rate("", "abc") == 1.0

    def test_cer_medical_ocr_printed(self):
        """CER for printed medical text should be <5% (Table 7)."""
        reference = "Metformin 500 mg twice daily"
        hypothesis = "Metformin 500 mg twice daily"
        cer = self.metrics.character_error_rate(reference, hypothesis)
        assert cer < 0.05

    def test_cer_medical_ocr_with_errors(self):
        """Typical OCR errors: character substitutions."""
        reference = "Metformin 500 mg"
        hypothesis = "Metforrnin 5O0 mg"  # rn→m, O→0
        cer = self.metrics.character_error_rate(reference, hypothesis)
        assert 0 < cer < 0.20

    def test_cer_handwritten_threshold(self):
        """Handwritten CER threshold is <20% (Table 7)."""
        reference = "Amoxicillin 250 mg capsule"
        hypothesis = "Arnoxicillin 250 rng capsule"  # m→rn, mg→rng
        cer = self.metrics.character_error_rate(reference, hypothesis)
        assert cer < 0.20

    # --- WER Tests ---

    def test_wer_identical(self):
        assert self.metrics.word_error_rate("hello world", "hello world") == 0.0

    def test_wer_all_wrong(self):
        wer = self.metrics.word_error_rate("hello world", "foo bar")
        assert wer == 1.0

    def test_wer_partial_error(self):
        wer = self.metrics.word_error_rate("the cat sat", "the cat mat")
        assert wer == pytest.approx(1 / 3)

    # --- Exact Match Tests ---

    def test_exact_match_all_correct(self):
        refs = ["hello", "world"]
        hyps = ["hello", "world"]
        assert self.metrics.exact_match_rate(refs, hyps) == 1.0

    def test_exact_match_none_correct(self):
        refs = ["hello", "world"]
        hyps = ["helo", "wrld"]
        assert self.metrics.exact_match_rate(refs, hyps) == 0.0

    def test_exact_match_partial(self, sample_ocr_reference_pairs):
        """Test exact match with realistic OCR output."""
        refs = sample_ocr_reference_pairs["references"]
        hyps = sample_ocr_reference_pairs["hypotheses"]
        emr = self.metrics.exact_match_rate(refs, hyps)
        assert 0 < emr < 1.0

    def test_exact_match_empty(self):
        assert self.metrics.exact_match_rate([], []) == 0.0

    def test_exact_match_whitespace_handling(self):
        """Exact match should handle trailing whitespace."""
        refs = ["hello ", " world"]
        hyps = ["hello", "world"]
        emr = self.metrics.exact_match_rate(refs, hyps)
        assert emr == 1.0  # strip() is applied


class TestEntityF1:
    """Test entity-level F1 computation."""

    def setup_method(self):
        self.metrics = MedicalMetrics()

    def test_entity_f1_perfect(self):
        true = [[("Disease", 0, 5), ("Drug", 10, 15)]]
        pred = [[("Disease", 0, 5), ("Drug", 10, 15)]]
        result = self.metrics.entity_level_f1(true, pred)
        assert result["f1"] == 1.0

    def test_entity_f1_no_predictions(self):
        true = [[("Disease", 0, 5)]]
        pred = [[]]
        result = self.metrics.entity_level_f1(true, pred)
        assert result["recall"] == 0.0

    def test_entity_f1_wrong_type(self):
        """Different entity type should not match."""
        true = [[("Disease", 0, 5)]]
        pred = [[("Drug", 0, 5)]]
        result = self.metrics.entity_level_f1(true, pred)
        assert result["f1"] == 0.0

    def test_entity_f1_wrong_span(self):
        """Different span boundaries should not match."""
        true = [[("Disease", 0, 5)]]
        pred = [[("Disease", 0, 6)]]
        result = self.metrics.entity_level_f1(true, pred)
        assert result["f1"] == 0.0

    def test_entity_f1_partial_match(self):
        true = [[("Disease", 0, 5), ("Drug", 10, 15)]]
        pred = [[("Disease", 0, 5)]]
        result = self.metrics.entity_level_f1(true, pred)
        assert result["precision"] == 1.0
        assert result["recall"] == 0.5


class TestEditDistance:
    """Test Levenshtein edit distance."""

    def test_identical(self):
        assert _edit_distance(list("abc"), list("abc")) == 0

    def test_single_insertion(self):
        assert _edit_distance(list("abc"), list("abcd")) == 1

    def test_single_deletion(self):
        assert _edit_distance(list("abcd"), list("abc")) == 1

    def test_single_substitution(self):
        assert _edit_distance(list("abc"), list("axc")) == 1

    def test_empty_strings(self):
        assert _edit_distance([], []) == 0

    def test_one_empty(self):
        assert _edit_distance(list("abc"), []) == 3
        assert _edit_distance([], list("abc")) == 3
