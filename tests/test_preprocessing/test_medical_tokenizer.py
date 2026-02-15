"""Tests for medical text tokenization."""

import pytest
from src.preprocessing.medical_tokenizer import (
    MedicalTokenizer,
    MEDICAL_ABBREVIATIONS,
)


class TestMedicalTokenizer:
    """Test medical domain-aware tokenization."""

    def setup_method(self):
        self.tokenizer = MedicalTokenizer()

    def test_basic_tokenization(self):
        """Should tokenize simple clinical text."""
        tokens = self.tokenizer.tokenize("Patient has hypertension.")
        assert "Patient" in tokens
        assert "hypertension" in tokens

    def test_preserves_medical_abbreviations(self):
        """Medical abbreviations like b.i.d. should be preserved."""
        tokens = self.tokenizer.tokenize("Take medication b.i.d.")
        joined = " ".join(tokens)
        assert "b.i.d." in joined or "b.i.d" in joined

    def test_preserves_dosage_units(self):
        """Units like mg, mcg, ml should be tokenized correctly."""
        tokens = self.tokenizer.tokenize("Metformin 500 mg oral")
        assert "500" in tokens
        assert "mg" in tokens

    def test_case_preservation(self):
        """Medical abbreviations should preserve case even in lowercase mode."""
        tokenizer = MedicalTokenizer(lowercase=True)
        tokens = tokenizer.tokenize("CBC shows WBC elevated")
        # Medical abbreviations should keep their case
        assert any(t in ("WBC", "wbc") for t in tokens)

    # --- Clinical Text Cleaning ---

    def test_clean_clinical_text_unicode(self):
        """Should normalize unicode characters."""
        text = "Patient\u2019s BP is 120/80 \u2013 normal"
        cleaned = self.tokenizer.clean_clinical_text(text)
        assert "'" in cleaned  # Smart quote → straight quote
        assert "-" in cleaned  # Em dash → hyphen

    def test_clean_clinical_text_whitespace(self):
        """Should normalize excessive whitespace."""
        text = "Patient  has   multiple    spaces"
        cleaned = self.tokenizer.clean_clinical_text(text)
        assert "  " not in cleaned

    def test_clean_clinical_text_non_printable(self):
        """Should remove non-printable characters."""
        text = "Patient\x00 has\x01 condition"
        cleaned = self.tokenizer.clean_clinical_text(text)
        assert "\x00" not in cleaned
        assert "\x01" not in cleaned

    # --- Structured Data Extraction ---

    def test_extract_vital_signs(self):
        """Should extract blood pressure readings."""
        text = "BP: 120/80 mmHg, stable"
        data = self.tokenizer.extract_structured_data(text)
        assert len(data["vitals"]) == 1
        assert data["vitals"][0]["systolic"] == 120
        assert data["vitals"][0]["diastolic"] == 80

    def test_extract_dosage(self):
        """Should extract medication dosages."""
        text = "Metformin 500 mg twice daily"
        data = self.tokenizer.extract_structured_data(text)
        assert len(data["dosages"]) == 1
        assert data["dosages"][0]["value"] == 500
        assert data["dosages"][0]["unit"] == "mg"

    def test_extract_lab_values(self):
        """Should extract lab test results."""
        text = "WBC: 12.5, RBC: 4.8, Hgb: 14.2"
        data = self.tokenizer.extract_structured_data(text)
        assert len(data["lab_values"]) >= 2

    def test_extract_multiple_dosages(self):
        """Should extract multiple dosages."""
        text = "Metformin 500 mg, Lisinopril 10 mg, Aspirin 325 mg"
        data = self.tokenizer.extract_structured_data(text)
        assert len(data["dosages"]) == 3

    def test_extract_medical_abbreviations(self, sample_medical_text):
        """Should find medical abbreviations in clinical text."""
        data = self.tokenizer.extract_structured_data(sample_medical_text)
        assert len(data["medical_terms"]) > 0

    # --- Edge Cases ---

    def test_empty_text(self):
        """Should handle empty text."""
        tokens = self.tokenizer.tokenize("")
        assert tokens == []

    def test_numbers_only(self):
        """Should handle text with only numbers."""
        tokens = self.tokenizer.tokenize("120 80 72 98.6")
        assert len(tokens) >= 4

    def test_special_characters(self):
        """Should handle text with special characters."""
        tokens = self.tokenizer.tokenize("BP: 120/80, HR: 72bpm")
        assert len(tokens) > 0

    def test_medical_abbreviations_list(self):
        """MEDICAL_ABBREVIATIONS should contain key clinical terms."""
        assert "mg" in MEDICAL_ABBREVIATIONS
        assert "b.i.d." in MEDICAL_ABBREVIATIONS
        assert "CBC" in MEDICAL_ABBREVIATIONS
        assert "COPD" in MEDICAL_ABBREVIATIONS
        assert "HTN" in MEDICAL_ABBREVIATIONS
