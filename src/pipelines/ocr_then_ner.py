"""Pipeline Architecture (a): Traditional OCR-then-NER with error correction.

From Figure 1(a): Image → Preprocessing → OCR → Error Correction → NER → Output
Achieves 95-99% effective accuracy in 1-3 seconds total latency.
"""

from __future__ import annotations

import time
import re
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

import numpy as np

from src.ocr.base_engine import BaseOCREngine, OCRResult
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """End-to-end pipeline output."""
    extracted_entities: list[dict[str, Any]]
    raw_ocr_text: str
    corrected_text: str
    ocr_confidence: float
    ner_predictions: list[dict[str, Any]]
    processing_time_ms: float
    pipeline_type: str = "ocr_then_ner"
    metadata: dict[str, Any] = field(default_factory=dict)


# Common OCR error patterns in medical text
MEDICAL_OCR_CORRECTIONS = {
    # Common character confusions
    r"\bl\b": "1",          # lowercase L → 1 in numeric context
    r"\bO\b": "0",          # capital O → 0 in numeric context
    r"rng": "mg",           # mg misread
    r"rnl": "ml",           # ml misread
    r"lU": "IU",            # IU misread
    r"mcq": "mcg",          # mcg misread
    r"tahlet": "tablet",
    r"tabl et": "tablet",
    r"cap sule": "capsule",
    r"prescri ption": "prescription",
}

# Medical term dictionary for spell checking
MEDICAL_TERMS = {
    "acetaminophen", "ibuprofen", "amoxicillin", "metformin",
    "lisinopril", "atorvastatin", "omeprazole", "metoprolol",
    "amlodipine", "losartan", "gabapentin", "hydrochlorothiazide",
    "sertraline", "prednisone", "furosemide", "pantoprazole",
    "escitalopram", "tamsulosin", "montelukast", "clopidogrel",
    "aspirin", "warfarin", "insulin", "levothyroxine",
    "albuterol", "fluticasone", "duloxetine", "trazodone",
    "diagnosis", "prognosis", "prescription", "medication",
    "dosage", "frequency", "route", "tablet", "capsule",
    "injection", "intravenous", "intramuscular", "subcutaneous",
    "oral", "topical", "inhaled", "sublingual",
    "hypertension", "diabetes", "pneumonia", "bronchitis",
    "arthritis", "anemia", "asthma", "infection",
}


class OCRThenNERPipeline:
    """Traditional OCR-then-NER pipeline (Figure 1a).

    Pipeline stages:
    1. Image preprocessing (DPI, binarization, deskew, CLAHE)
    2. OCR extraction
    3. OCR error correction (medical dictionary + pattern matching)
    4. NER entity extraction
    """

    def __init__(
        self,
        ocr_engine: BaseOCREngine,
        ner_model: Any = None,
        preprocessor: ImagePreprocessor | None = None,
        enable_error_correction: bool = True,
        custom_corrections: dict[str, str] | None = None,
    ):
        self.ocr_engine = ocr_engine
        self.ner_model = ner_model
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.enable_error_correction = enable_error_correction
        self.custom_corrections = custom_corrections or {}

    def process(
        self,
        image: np.ndarray,
        source_dpi: int | None = None,
    ) -> PipelineResult:
        """Run the full OCR-then-NER pipeline on an image.

        Args:
            image: Input image (BGR numpy array).
            source_dpi: Original DPI for preprocessing.

        Returns:
            PipelineResult with entities, text, and metrics.
        """
        start_time = time.time()

        # Stage 1: Image preprocessing
        preprocessed = self.preprocessor.process(image, source_dpi=source_dpi)
        logger.info(f"Preprocessing: {preprocessed.steps_applied}")

        # Stage 2: OCR extraction
        ocr_result = self.ocr_engine.ocr_image(preprocessed.image)
        raw_text = ocr_result.text
        logger.info(
            f"OCR ({self.ocr_engine.engine_name}): "
            f"conf={ocr_result.confidence:.3f}, "
            f"{ocr_result.processing_time_ms:.1f}ms"
        )

        # Stage 3: Error correction
        if self.enable_error_correction:
            corrected_text = self.correct_ocr_errors(raw_text)
        else:
            corrected_text = raw_text

        # Stage 4: NER extraction
        entities = []
        ner_predictions = []
        if self.ner_model is not None:
            try:
                ner_predictions = self.ner_model.predict([corrected_text])
                if ner_predictions:
                    entities = ner_predictions[0]
            except Exception as e:
                logger.warning(f"NER prediction failed: {e}")

        elapsed_ms = (time.time() - start_time) * 1000

        return PipelineResult(
            extracted_entities=entities,
            raw_ocr_text=raw_text,
            corrected_text=corrected_text,
            ocr_confidence=ocr_result.confidence,
            ner_predictions=ner_predictions,
            processing_time_ms=elapsed_ms,
            metadata={
                "ocr_engine": self.ocr_engine.engine_name,
                "preprocessing_steps": preprocessed.steps_applied,
                "error_correction": self.enable_error_correction,
            },
        )

    def process_file(
        self, image_path: str | Path, source_dpi: int | None = None
    ) -> PipelineResult:
        """Process an image file through the pipeline."""
        import cv2
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read: {image_path}")
        return self.process(image, source_dpi=source_dpi)

    def correct_ocr_errors(self, text: str) -> str:
        """Apply medical OCR error correction.

        Uses a combination of:
        1. Common OCR error pattern replacement
        2. Medical dictionary spell checking
        3. Context-aware corrections (e.g., numeric vs text context)
        """
        corrected = text

        # Apply standard OCR corrections
        for pattern, replacement in MEDICAL_OCR_CORRECTIONS.items():
            corrected = re.sub(pattern, replacement, corrected)

        # Apply custom corrections
        for pattern, replacement in self.custom_corrections.items():
            corrected = corrected.replace(pattern, replacement)

        # Fix common spacing issues in medical terms
        corrected = self._fix_medical_spacing(corrected)

        # Fix numeric context errors (O→0, l→1)
        corrected = self._fix_numeric_context(corrected)

        return corrected

    @staticmethod
    def _fix_medical_spacing(text: str) -> str:
        """Fix common spacing issues from OCR in medical terms."""
        # Remove spaces within known medical terms
        for term in MEDICAL_TERMS:
            # Find approximate matches with extra spaces
            spaced = r"\s+".join(term)
            pattern = re.compile(spaced, re.IGNORECASE)
            match = pattern.search(text)
            if match:
                text = text[:match.start()] + term + text[match.end():]
        return text

    @staticmethod
    def _fix_numeric_context(text: str) -> str:
        """Fix character confusion in numeric contexts."""
        # O → 0 when surrounded by digits
        text = re.sub(r"(\d)O(\d)", r"\g<1>0\g<2>", text)
        text = re.sub(r"(\d)O\b", r"\g<1>0", text)
        text = re.sub(r"\bO(\d)", r"0\1", text)

        # l → 1 when surrounded by digits
        text = re.sub(r"(\d)l(\d)", r"\g<1>1\g<2>", text)
        text = re.sub(r"(\d)l\b", r"\g<1>1", text)

        return text

    def extract_medical_fields(self, text: str) -> dict[str, str]:
        """Extract structured medical fields from OCR text.

        Looks for common patterns like:
        - Patient Name: ...
        - Date of Birth: ...
        - Medication: ...
        - Dosage: ...
        """
        fields = {}
        patterns = {
            "patient_name": r"(?i)(?:patient\s*name|name)\s*[:]\s*(.+?)(?:\n|$)",
            "date_of_birth": r"(?i)(?:DOB|date\s*of\s*birth|birth\s*date)\s*[:]\s*(.+?)(?:\n|$)",
            "date": r"(?i)(?:date)\s*[:]\s*(.+?)(?:\n|$)",
            "medication": r"(?i)(?:medication|medicine|drug|rx)\s*[:]\s*(.+?)(?:\n|$)",
            "dosage": r"(?i)(?:dosage|dose)\s*[:]\s*(.+?)(?:\n|$)",
            "frequency": r"(?i)(?:frequency|freq)\s*[:]\s*(.+?)(?:\n|$)",
            "diagnosis": r"(?i)(?:diagnosis|dx)\s*[:]\s*(.+?)(?:\n|$)",
            "doctor": r"(?i)(?:physician|doctor|dr\.?)\s*[:]\s*(.+?)(?:\n|$)",
            "mrn": r"(?i)(?:MRN|medical\s*record)\s*[:]\s*(.+?)(?:\n|$)",
        }

        for field_name, pattern in patterns.items():
            match = re.search(pattern, text)
            if match:
                fields[field_name] = match.group(1).strip()

        return fields
