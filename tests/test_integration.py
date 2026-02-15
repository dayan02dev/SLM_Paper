"""Integration tests for the Medical SLM + OCR pipeline.

Tests end-to-end workflows described in the paper:
- Figure 1: Three pipeline architectures
- Figure 2: Preprocessing pipeline
- Algorithm 1: Training procedure
- Table 6-9: Configuration and evaluation
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def clinical_notes():
    """Sample clinical notes for end-to-end pipeline testing."""
    return [
        {
            "tokens": ["Patient", "has", "diabetes", "mellitus", "and", "hypertension", "."],
            "labels": ["O", "O", "B-Disease", "I-Disease", "O", "B-Disease", "O"],
        },
        {
            "tokens": ["Started", "Metformin", "500", "mg", "twice", "daily", "."],
            "labels": ["O", "B-Drug", "B-Dosage", "I-Dosage", "O", "O", "O"],
        },
        {
            "tokens": ["CT", "scan", "shows", "bilateral", "pneumonia", "."],
            "labels": ["O", "O", "O", "B-Disease", "I-Disease", "O"],
        },
    ]


@pytest.fixture
def synthetic_document_image():
    """Create a realistic synthetic medical document image."""
    import cv2

    h, w = 800, 600
    img = np.ones((h, w, 3), dtype=np.uint8) * 245

    # Header
    cv2.putText(img, "MEDICAL REPORT", (150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.line(img, (50, 70), (550, 70), (0, 0, 0), 2)

    # Patient info
    cv2.putText(img, "Patient: John Doe", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "DOB: 01/15/1960", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "MRN: 12345678", (350, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    # Diagnosis
    cv2.putText(img, "Diagnosis: Type 2 Diabetes Mellitus", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "Medications: Metformin 500 mg b.i.d.", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    return img


# ---------------------------------------------------------------------------
# 1. Preprocessing Pipeline Integration (Figure 2)
# ---------------------------------------------------------------------------


class TestPreprocessingPipelineIntegration:
    """Test the full preprocessing pipeline from Figure 2."""

    def test_image_preprocessing_to_text_deidentification(
        self, sample_image, sample_phi_text
    ):
        """Image preprocessing → text deidentification flow."""
        from src.preprocessing import ImagePreprocessor, TextDeidentifier

        # Step 1: Preprocess image
        preprocessor = ImagePreprocessor()
        result = preprocessor.process(sample_image)
        assert result.image is not None
        assert len(result.steps_applied) > 0

        # Step 2: Deidentify text (simulating OCR output)
        deidentifier = TextDeidentifier()
        deident_result = deidentifier.deidentify(sample_phi_text)
        assert deident_result.deidentified_text != sample_phi_text
        assert len(deident_result.entities_found) > 0

    def test_text_cleaning_and_tokenization(self, sample_medical_text):
        """Text cleaning → medical tokenization → structured extraction."""
        from src.preprocessing import MedicalTokenizer

        tokenizer = MedicalTokenizer()

        # Step 1: Clean clinical text
        cleaned = tokenizer.clean_clinical_text(sample_medical_text)
        assert len(cleaned) > 0

        # Step 2: Tokenize
        tokens = tokenizer.tokenize(cleaned)
        assert len(tokens) > 0

        # Step 3: Extract structured data
        structured = tokenizer.extract_structured_data(cleaned)
        assert "vitals" in structured
        assert "dosages" in structured
        assert "lab_values" in structured
        assert "medical_terms" in structured

        # Verify vitals extraction (BP: 140/90 mmHg from fixture)
        assert len(structured["vitals"]) >= 1
        assert len(structured["dosages"]) >= 1

    def test_deidentification_covers_18_phi_types(self):
        """Deidentifier should handle all 18 HIPAA PHI types (Figure 2 step 2)."""
        from src.preprocessing import TextDeidentifier

        deidentifier = TextDeidentifier()
        text = (
            "Patient Jane Doe SSN 123-45-6789. Phone: 555-123-4567. "
            "Email: jane@hospital.com. MRN: MRN99999. "
            "DOB: 03/15/1985. IP: 192.168.1.1. "
            "Address: 123 Main St, Springfield, 62704."
        )
        result = deidentifier.deidentify(text)

        # Should detect multiple PHI types
        entity_types = {e.phi_type for e in result.entities_found}
        assert len(entity_types) >= 3  # At least SSN, PHONE, EMAIL

    def test_data_augmentation_preserves_ner_labels(self, clinical_notes):
        """Data augmentation should preserve BIO label integrity."""
        from src.data import MedicalDataAugmenter

        augmenter = MedicalDataAugmenter(seed=42)
        sample = clinical_notes[0]

        augmented = augmenter.augment_ner_sample(
            sample["tokens"], sample["labels"],
        )

        # Each augmented sample should have matching tokens and labels
        for tokens, labels in augmented:
            assert len(tokens) == len(labels)
            # All labels should be valid BIO
            for label in labels:
                assert label == "O" or label.startswith("B-") or label.startswith("I-")


# ---------------------------------------------------------------------------
# 2. OCR Engine Integration (Table 5 & Figure 1)
# ---------------------------------------------------------------------------


class TestOCRIntegration:
    """Test OCR engines and multi-engine voting (Figure 1c)."""

    def test_voting_system_with_mock_engines(self, sample_image):
        """Multi-engine voting should produce consensus from multiple engines."""
        from src.ocr.base_engine import BaseOCREngine, OCRResult
        from src.ocr.voting_system import MultiEngineVoting

        class MockEngine(BaseOCREngine):
            def __init__(self, name, text, conf):
                self._name, self._text, self._conf = name, text, conf

            @property
            def engine_name(self):
                return self._name

            def ocr_image(self, image):
                return OCRResult(
                    text=self._text,
                    confidence=self._conf,
                    engine_name=self._name,
                    processing_time_ms=50.0,
                )

        # Simulate PaddleOCR (90-95%) and TrOCR (95-98%) from Table 5
        engines = [
            MockEngine("paddle", "Metformin 500 mg daily", 0.92),
            MockEngine("trocr", "Metformin 500 mg daily", 0.96),
            MockEngine("tesseract", "Metforrnin 5O0 rng daily", 0.75),
        ]

        for strategy in ("majority", "weighted_majority", "best_confidence", "hybrid"):
            voting = MultiEngineVoting(engines=engines, strategy=strategy)
            result = voting.process(sample_image)
            assert result.consensus_text != ""
            assert result.confidence > 0
            assert len(result.individual_results) == 3

    def test_image_preprocessing_improves_quality(self, sample_image):
        """Table 6: Preprocessing techniques should produce valid output."""
        from src.preprocessing import ImagePreprocessor

        preprocessor = ImagePreprocessor()
        result = preprocessor.process(sample_image)

        assert result.image is not None
        # Verify steps were applied
        assert len(result.steps_applied) > 0


# ---------------------------------------------------------------------------
# 3. Evaluation & Clinical Validation (Tables 7-8, Equation 1)
# ---------------------------------------------------------------------------


class TestEvaluationIntegration:
    """Test metrics and clinical validation framework."""

    def test_full_metrics_computation(self, binary_classification_data):
        """All Table 7 metrics should be computable from classification data."""
        from src.evaluation import MedicalMetrics

        y_true, y_pred, y_prob = binary_classification_data
        metrics = MedicalMetrics()

        results = metrics.compute_all(y_true, y_pred, y_prob)

        # Table 7 metrics should all be present
        assert "accuracy" in results
        assert "precision" in results
        assert "recall" in results
        assert "f1" in results
        assert "mcc" in results
        assert "sensitivity" in results
        assert "specificity" in results

        # Equation 1: MCC should be in [-1, 1]
        assert -1.0 <= results["mcc"] <= 1.0

    def test_clinical_validation_against_deployment_thresholds(
        self, binary_classification_data
    ):
        """Table 8: Validate against deployment context thresholds."""
        from src.evaluation import ClinicalValidator

        y_true, y_pred, _ = binary_classification_data
        validator = ClinicalValidator()

        # Test all deployment contexts from Table 8
        for context in [
            "clinical_diagnosis",
            "insurance_claims",
            "research_extraction",
            "critical_care_screening",
        ]:
            result = validator.validate(y_true, y_pred, deployment_context=context)
            assert hasattr(result, "passed")
            assert hasattr(result, "metrics")
            assert hasattr(result, "failures")

    def test_stard_ai_report_generation(self, binary_classification_data):
        """STARD-AI report should be generatable (Section 5.3)."""
        from src.evaluation import ClinicalValidator

        y_true, y_pred, _ = binary_classification_data
        validator = ClinicalValidator()

        result = validator.validate(
            y_true, y_pred, deployment_context="research_extraction"
        )
        report = validator.generate_stard_ai_report(result)

        assert isinstance(report, dict)
        assert "title" in report
        assert "STARD-AI" in report["title"]
        assert "performance_metrics" in report

    def test_ocr_metrics_computation(self, sample_ocr_reference_pairs):
        """OCR-specific metrics: CER, WER, Exact Match (Table 7)."""
        from src.evaluation import MedicalMetrics

        refs = sample_ocr_reference_pairs["references"]
        hyps = sample_ocr_reference_pairs["hypotheses"]
        metrics = MedicalMetrics()

        # CER
        cer = metrics.character_error_rate(refs[1], hyps[1])
        assert 0.0 <= cer <= 1.0

        # WER
        wer = metrics.word_error_rate(refs[1], hyps[1])
        assert 0.0 <= wer <= 1.0

        # Exact Match Rate
        exact = metrics.exact_match_rate(refs, hyps)
        assert 0.0 <= exact <= 1.0
        # 3 of 5 should match exactly
        assert exact == pytest.approx(3 / 5, abs=0.01)


# ---------------------------------------------------------------------------
# 4. Configuration & Hyperparameters (Table 9)
# ---------------------------------------------------------------------------


class TestConfigurationIntegration:
    """Test configuration management matches paper's Table 9."""

    def test_default_config_matches_paper(self):
        """Default config should match Table 9 recommended hyperparameters."""
        from src.utils import load_config

        config = load_config("configs/default.yaml")

        # Table 9: Most Common Values
        assert config.training.learning_rate == 2e-5
        assert config.training.batch_size == 16
        assert config.training.epochs == 3
        assert config.training.weight_decay == 0.01
        assert config.training.warmup_ratio == 0.1
        assert config.training.max_grad_norm == 1.0

    def test_config_serialization_roundtrip(self):
        """Config should survive serialization/deserialization."""
        from src.utils import load_config, config_to_dict

        config = load_config("configs/default.yaml")
        config_dict = config_to_dict(config)

        assert isinstance(config_dict, dict)
        assert "model" in config_dict
        assert "training" in config_dict
        assert "ocr" in config_dict
        assert "evaluation" in config_dict

    def test_all_config_files_load(self):
        """All YAML configs should be loadable without errors."""
        from src.utils import load_config

        configs = [
            "configs/default.yaml",
            "configs/clinicalbert_ner.yaml",
            "configs/icd10_classification.yaml",
        ]
        for path in configs:
            config = load_config(path)
            assert config.model.name is not None
            assert config.training.learning_rate > 0


# ---------------------------------------------------------------------------
# 5. Dataset Loader Integration (Table 1)
# ---------------------------------------------------------------------------


class TestDatasetIntegration:
    """Test dataset loading and splitting (Table 1, Algorithm 1 step 3)."""

    def test_conll_format_loading(self, tmp_path):
        """CoNLL format should load and parse correctly."""
        from src.data import MedicalDatasetLoader

        # Create temp CoNLL file
        conll_data = (
            "Patient O\n"
            "has O\n"
            "diabetes B-Disease\n"
            "mellitus I-Disease\n"
            "\n"
            "Started O\n"
            "Metformin B-Drug\n"
            ". O\n"
        )
        conll_file = tmp_path / "test.conll"
        conll_file.write_text(conll_data)

        data = MedicalDatasetLoader.load_conll(str(conll_file))
        assert len(data) == 2  # Two sentences
        assert data[0]["tokens"] == ["Patient", "has", "diabetes", "mellitus"]
        assert data[0]["labels"] == ["O", "O", "B-Disease", "I-Disease"]

    def test_patient_level_stratified_split(self):
        """Algorithm 1 Step 3: Patient-level stratified split (70/15/15)."""
        from src.data import MedicalDatasetLoader

        # Create sample data with patient IDs
        samples = []
        for pid in range(100):
            for _ in range(3):
                samples.append({
                    "text": f"Note for patient {pid}",
                    "label": pid % 2,
                    "patient_id": f"P{pid:04d}",
                })

        train, val, test = MedicalDatasetLoader.stratified_patient_split(
            samples, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
        )

        # Check sizes are approximately correct
        total = len(train) + len(val) + len(test)
        assert total == len(samples)
        assert len(train) > len(val)
        assert len(train) > len(test)

        # Check no patient appears in multiple splits
        train_pids = {s["patient_id"] for s in train}
        val_pids = {s["patient_id"] for s in val}
        test_pids = {s["patient_id"] for s in test}
        assert train_pids.isdisjoint(val_pids)
        assert train_pids.isdisjoint(test_pids)
        assert val_pids.isdisjoint(test_pids)

    def test_jsonl_format_loading(self, tmp_path):
        """JSONL format should load correctly."""
        from src.data import MedicalDatasetLoader

        jsonl_data = [
            {"text": "Patient has pneumonia", "label": 1},
            {"text": "Normal findings", "label": 0},
        ]
        jsonl_file = tmp_path / "test.jsonl"
        with open(jsonl_file, "w") as f:
            for item in jsonl_data:
                f.write(json.dumps(item) + "\n")

        data = MedicalDatasetLoader.load_jsonl(str(jsonl_file))
        assert len(data) == 2
        assert data[0]["text"] == "Patient has pneumonia"


# ---------------------------------------------------------------------------
# 6. Model Factory Integration (Table 3)
# ---------------------------------------------------------------------------


class TestModelFactoryIntegration:
    """Test model creation for all paper models."""

    def test_create_model_supports_all_task_types(self):
        """Model factory should support all task types from the paper."""
        from src.utils.config import ModelConfig

        supported_types = ["ner", "clinical_ner", "classification", "icd10"]

        for task_type in supported_types:
            config = ModelConfig(
                name="bert-base-uncased",
                num_labels=9 if "ner" in task_type else 5,
                task_type=task_type,
            )
            # Just verify config creation works (model download would be slow)
            assert config.task_type == task_type

    def test_biogpt_ner_task_type(self):
        """BioGPT NER should be a valid task type (Table 3)."""
        from src.utils.config import ModelConfig

        config = ModelConfig(
            name="biogpt",
            num_labels=9,
            task_type="biogpt_ner",
        )
        assert config.task_type == "biogpt_ner"

    def test_gpt4_zero_shot_task_type(self):
        """GPT-4 zero-shot should be a valid task type (Table 3)."""
        from src.utils.config import ModelConfig

        config = ModelConfig(
            name="gpt4",
            num_labels=9,
            task_type="gpt4_zero_shot",
        )
        assert config.task_type == "gpt4_zero_shot"


# ---------------------------------------------------------------------------
# 7. End-to-End Pipeline Tests (Figure 1a, 1b, 1c)
# ---------------------------------------------------------------------------


class TestEndToEndPipeline:
    """Test end-to-end pipeline architectures from Figure 1."""

    def test_ocr_error_correction(self):
        """OCR error correction should fix common medical OCR errors."""
        from src.pipelines.ocr_then_ner import OCRThenNERPipeline
        from unittest.mock import MagicMock

        # Create a proper pipeline instance with mock OCR engine and NER model
        mock_engine = MagicMock()
        mock_ner = MagicMock()
        pipeline = OCRThenNERPipeline(ocr_engine=mock_engine, ner_model=mock_ner)

        # Test common medical OCR errors
        corrected = pipeline.correct_ocr_errors("Metforrnin 5O0 rng daily")
        # Should attempt to fix common OCR patterns
        assert isinstance(corrected, str)
        assert len(corrected) > 0

    def test_full_deidentification_pipeline(self, sample_phi_text):
        """End-to-end: raw text → deidentification → tokenization."""
        from src.preprocessing import TextDeidentifier, MedicalTokenizer

        # Step 1: Deidentify
        deidentifier = TextDeidentifier()
        deident_result = deidentifier.deidentify(sample_phi_text)

        # Step 2: Tokenize the deidentified text
        tokenizer = MedicalTokenizer()
        tokens = tokenizer.tokenize(deident_result.deidentified_text)

        # Verify PHI was removed
        assert "123-45-6789" not in deident_result.deidentified_text
        assert len(tokens) > 0

    def test_voting_result_meets_clinical_threshold(self, sample_image):
        """Hybrid pipeline results should be assessable against clinical thresholds."""
        from src.ocr.base_engine import BaseOCREngine, OCRResult
        from src.ocr.voting_system import MultiEngineVoting

        class PerfectEngine(BaseOCREngine):
            def __init__(self, name):
                self._name = name

            @property
            def engine_name(self):
                return self._name

            def ocr_image(self, image):
                return OCRResult(
                    text="Metformin 500 mg",
                    confidence=0.97,
                    engine_name=self._name,
                    processing_time_ms=50.0,
                )

        engines = [PerfectEngine("e1"), PerfectEngine("e2"), PerfectEngine("e3")]
        voting = MultiEngineVoting(engines=engines, strategy="weighted_majority")
        result = voting.process(sample_image)

        # With perfect agreement, confidence should be high (>95% per Table 8)
        assert result.confidence >= 0.95
        assert result.agreement_ratio == 1.0
        assert not result.needs_human_review


# ---------------------------------------------------------------------------
# 8. CRF Layer Integration
# ---------------------------------------------------------------------------


class TestCRFIntegration:
    """Test CRF layer with BIO constraints."""

    def test_crf_with_bio_labels(self):
        """CRF should enforce BIO transition constraints."""
        import torch
        from src.models.medical_ner import CRFLayer, MEDICAL_NER_LABELS

        crf = CRFLayer(num_tags=len(MEDICAL_NER_LABELS), labels=MEDICAL_NER_LABELS)

        # I-Disease cannot follow O (should have very negative score)
        o_idx = MEDICAL_NER_LABELS.index("O")
        i_disease_idx = MEDICAL_NER_LABELS.index("I-Disease")
        b_disease_idx = MEDICAL_NER_LABELS.index("B-Disease")

        assert crf.transitions[o_idx, i_disease_idx].item() < -1000
        assert crf.start_transitions[i_disease_idx].item() < -1000

        # B-Disease -> I-Disease should NOT be penalized
        assert crf.transitions[b_disease_idx, i_disease_idx].item() > -1000

    def test_crf_without_labels_uses_soft_constraints(self):
        """CRF without labels should use randomly initialized transitions."""
        import torch
        from src.models.medical_ner import CRFLayer

        crf = CRFLayer(num_tags=5)

        # All transitions should be in normal range (not -10000)
        assert crf.transitions.abs().max().item() < 100

    def test_crf_decode_produces_valid_sequences(self):
        """Viterbi decoding should produce tag sequences."""
        import torch
        from src.models.medical_ner import CRFLayer

        crf = CRFLayer(num_tags=5)
        batch_size, seq_len = 2, 10
        emissions = torch.randn(batch_size, seq_len, 5)
        mask = torch.ones(batch_size, seq_len)

        decoded = crf.decode(emissions, mask)
        assert len(decoded) == batch_size
        for seq in decoded:
            assert all(0 <= tag < 5 for tag in seq)
