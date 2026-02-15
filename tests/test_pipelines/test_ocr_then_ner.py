"""Tests for the OCR-then-NER pipeline (Figure 1a)."""

import numpy as np
import pytest
from unittest.mock import MagicMock

from src.ocr.base_engine import OCRResult
from src.pipelines.ocr_then_ner import (
    OCRThenNERPipeline,
    PipelineResult,
    MEDICAL_OCR_CORRECTIONS,
    MEDICAL_TERMS,
)


class MockEngine:
    """Mock OCR engine for pipeline testing."""

    def __init__(self, text: str = "Patient Name: John Smith", confidence: float = 0.9):
        self.engine_name = "mock"
        self._text = text
        self._confidence = confidence

    def ocr_image(self, image):
        return OCRResult(
            text=self._text,
            confidence=self._confidence,
            engine_name="mock",
            processing_time_ms=50.0,
        )


class TestOCRThenNERPipeline:
    """Test traditional OCR-then-NER pipeline."""

    def _create_image(self):
        return np.ones((200, 300, 3), dtype=np.uint8) * 255

    def test_basic_pipeline_execution(self):
        """Pipeline should process image and return PipelineResult."""
        engine = MockEngine()
        pipeline = OCRThenNERPipeline(ocr_engine=engine, ner_model=None)
        result = pipeline.process(self._create_image())
        assert isinstance(result, PipelineResult)
        assert result.pipeline_type == "ocr_then_ner"
        assert result.processing_time_ms > 0

    def test_pipeline_with_ocr_output(self):
        """Should contain OCR text in result."""
        engine = MockEngine(text="Metformin 500 mg")
        pipeline = OCRThenNERPipeline(ocr_engine=engine)
        result = pipeline.process(self._create_image())
        assert "Metformin" in result.raw_ocr_text
        assert result.ocr_confidence == 0.9

    def test_pipeline_with_ner_model(self):
        """Should run NER on OCR output when model is provided."""
        engine = MockEngine(text="Patient has pneumonia")
        mock_ner = MagicMock()
        mock_ner.predict.return_value = [
            [{"entity": "Disease", "word": "pneumonia", "start": 12, "end": 21, "score": 0.95}]
        ]
        pipeline = OCRThenNERPipeline(ocr_engine=engine, ner_model=mock_ner)
        result = pipeline.process(self._create_image())
        assert len(result.extracted_entities) == 1
        assert result.extracted_entities[0]["entity"] == "Disease"

    # --- Error Correction Tests ---

    def test_error_correction_enabled(self):
        """Should apply error correction when enabled."""
        engine = MockEngine(text="Metforrnin 5O0 rng")
        pipeline = OCRThenNERPipeline(
            ocr_engine=engine, enable_error_correction=True
        )
        result = pipeline.process(self._create_image())
        assert result.corrected_text != result.raw_ocr_text

    def test_error_correction_disabled(self):
        """Should skip error correction when disabled."""
        engine = MockEngine(text="Metforrnin 5O0 rng")
        pipeline = OCRThenNERPipeline(
            ocr_engine=engine, enable_error_correction=False
        )
        result = pipeline.process(self._create_image())
        assert result.corrected_text == result.raw_ocr_text

    def test_numeric_context_correction(self):
        """Should fix O→0 in numeric context."""
        engine = MockEngine(text="Dosage: 5O0 mg")
        pipeline = OCRThenNERPipeline(ocr_engine=engine)
        corrected = pipeline.correct_ocr_errors("5O0")
        assert "500" in corrected

    def test_numeric_context_l_to_1(self):
        """Should fix l→1 in numeric context."""
        pipeline = OCRThenNERPipeline(ocr_engine=MockEngine())
        corrected = pipeline.correct_ocr_errors("1l0")
        assert "110" in corrected

    def test_custom_corrections(self):
        """Should apply custom correction patterns."""
        engine = MockEngine(text="custom_error_text")
        pipeline = OCRThenNERPipeline(
            ocr_engine=engine,
            custom_corrections={"custom_error_text": "corrected_text"},
        )
        result = pipeline.process(self._create_image())
        assert "corrected_text" in result.corrected_text

    # --- Medical Field Extraction ---

    def test_extract_patient_name(self):
        """Should extract patient name field."""
        pipeline = OCRThenNERPipeline(ocr_engine=MockEngine())
        text = "Patient Name: John Smith\nDate: 01/15/2025"
        fields = pipeline.extract_medical_fields(text)
        assert "patient_name" in fields
        assert "John Smith" in fields["patient_name"]

    def test_extract_medication(self):
        """Should extract medication field."""
        pipeline = OCRThenNERPipeline(ocr_engine=MockEngine())
        text = "Medication: Metformin 500 mg\nFrequency: twice daily"
        fields = pipeline.extract_medical_fields(text)
        assert "medication" in fields
        assert "Metformin" in fields["medication"]

    def test_extract_diagnosis(self):
        """Should extract diagnosis field."""
        pipeline = OCRThenNERPipeline(ocr_engine=MockEngine())
        text = "Diagnosis: Type 2 Diabetes Mellitus"
        fields = pipeline.extract_medical_fields(text)
        assert "diagnosis" in fields

    def test_extract_no_fields(self):
        """Should return empty dict when no fields match."""
        pipeline = OCRThenNERPipeline(ocr_engine=MockEngine())
        text = "Some random text without structured fields"
        fields = pipeline.extract_medical_fields(text)
        assert len(fields) == 0

    # --- Edge Cases ---

    def test_empty_ocr_output(self):
        """Should handle empty OCR output."""
        engine = MockEngine(text="", confidence=0.0)
        pipeline = OCRThenNERPipeline(ocr_engine=engine)
        result = pipeline.process(self._create_image())
        assert result.raw_ocr_text == ""
        assert result.extracted_entities == []

    def test_ner_failure_graceful(self):
        """Should handle NER model failure gracefully."""
        engine = MockEngine(text="test text")
        mock_ner = MagicMock()
        mock_ner.predict.side_effect = RuntimeError("NER failed")
        pipeline = OCRThenNERPipeline(ocr_engine=engine, ner_model=mock_ner)
        result = pipeline.process(self._create_image())
        assert result.extracted_entities == []

    def test_metadata_contains_engine_info(self):
        """Result metadata should contain OCR engine information."""
        engine = MockEngine()
        pipeline = OCRThenNERPipeline(ocr_engine=engine)
        result = pipeline.process(self._create_image())
        assert "ocr_engine" in result.metadata
        assert result.metadata["ocr_engine"] == "mock"

    def test_medical_corrections_dict(self):
        """Medical OCR corrections should be non-empty."""
        assert len(MEDICAL_OCR_CORRECTIONS) > 0

    def test_medical_terms_dict(self):
        """Medical terms dictionary should contain key drugs/conditions."""
        assert "metformin" in MEDICAL_TERMS
        assert "hypertension" in MEDICAL_TERMS
        assert "aspirin" in MEDICAL_TERMS
