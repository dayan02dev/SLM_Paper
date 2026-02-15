"""Tests for text deidentification (18 HIPAA identifier types)."""

import pytest
from src.preprocessing.text_deidentifier import (
    TextDeidentifier,
    DeidentificationResult,
    PHI_REPLACEMENT_TOKENS,
)


class TestTextDeidentifier:
    """Test PHI detection and removal for all 18 HIPAA types."""

    def setup_method(self):
        self.deidentifier = TextDeidentifier(
            replacement_strategy="token",
            use_ner=False,
        )

    def test_returns_result(self, sample_phi_text):
        """Should return a DeidentificationResult."""
        result = self.deidentifier.deidentify(sample_phi_text)
        assert isinstance(result, DeidentificationResult)

    def test_ssn_detection(self):
        """Should detect and replace SSN (HIPAA type)."""
        text = "Patient SSN: 123-45-6789"
        result = self.deidentifier.deidentify(text)
        assert "[SSN]" in result.deidentified_text
        assert "123-45-6789" not in result.deidentified_text

    def test_phone_detection(self):
        """Should detect phone numbers."""
        text = "Call 555-123-4567 for appointment"
        result = self.deidentifier.deidentify(text)
        assert "[PHONE]" in result.deidentified_text
        assert "555-123-4567" not in result.deidentified_text

    def test_phone_with_area_code(self):
        """Should detect phone with parenthesized area code."""
        text = "Contact: (555) 123-4567"
        result = self.deidentifier.deidentify(text)
        assert "123-4567" not in result.deidentified_text

    def test_email_detection(self):
        """Should detect email addresses."""
        text = "Email: patient@hospital.com for records"
        result = self.deidentifier.deidentify(text)
        assert "[EMAIL]" in result.deidentified_text
        assert "patient@hospital.com" not in result.deidentified_text

    def test_date_detection_slash(self):
        """Should detect dates in MM/DD/YYYY format."""
        text = "DOB: 03/15/1985"
        result = self.deidentifier.deidentify(text)
        assert "[DATE]" in result.deidentified_text
        assert "03/15/1985" not in result.deidentified_text

    def test_date_detection_text(self):
        """Should detect dates in text format (January 15, 2025)."""
        text = "Follow-up on January 15, 2025"
        result = self.deidentifier.deidentify(text)
        assert "[DATE]" in result.deidentified_text

    def test_date_detection_iso(self):
        """Should detect dates in YYYY-MM-DD format."""
        text = "Admitted 2024-01-15"
        result = self.deidentifier.deidentify(text)
        assert "[DATE]" in result.deidentified_text

    def test_mrn_detection(self):
        """Should detect Medical Record Numbers."""
        text = "MRN: ABC12345"
        result = self.deidentifier.deidentify(text)
        assert "[MRN]" in result.deidentified_text

    def test_url_detection(self):
        """Should detect URLs."""
        text = "Results at https://hospital.com/results"
        result = self.deidentifier.deidentify(text)
        assert "[URL]" in result.deidentified_text

    def test_ip_address_detection(self):
        """Should detect IP addresses."""
        text = "Logged from 192.168.1.100"
        result = self.deidentifier.deidentify(text)
        assert "[IP]" in result.deidentified_text

    def test_age_detection(self):
        """Should detect age over 89 (HIPAA identifier)."""
        text = "Patient, 92 years old"
        result = self.deidentifier.deidentify(text)
        assert "[AGE]" in result.deidentified_text

    def test_zip_code_detection(self):
        """Should detect ZIP codes."""
        text = "Address ends with zip 62704"
        result = self.deidentifier.deidentify(text)
        assert "[ZIP]" in result.deidentified_text

    def test_name_detection(self):
        """Should detect names after known prefixes (Dr., Patient, etc.)."""
        text = "Dr. Johnson examined the patient"
        result = self.deidentifier.deidentify(text)
        assert "[NAME]" in result.deidentified_text

    def test_account_detection(self):
        """Should detect account numbers."""
        text = "Account: 1234567890"
        result = self.deidentifier.deidentify(text)
        assert "[ACCOUNT]" in result.deidentified_text

    def test_multiple_phi_types(self, sample_phi_text):
        """Should detect multiple PHI types in a single text."""
        result = self.deidentifier.deidentify(sample_phi_text)
        assert len(result.phi_types_found) >= 3
        assert result.num_replacements >= 3

    # --- Replacement Strategy Tests ---

    def test_token_replacement(self):
        """Token strategy should use [TYPE] format."""
        deid = TextDeidentifier(replacement_strategy="token", use_ner=False)
        result = deid.deidentify("SSN: 123-45-6789")
        assert "[SSN]" in result.deidentified_text

    def test_redact_replacement(self):
        """Redact strategy should use XXXXX format."""
        deid = TextDeidentifier(replacement_strategy="redact", use_ner=False)
        result = deid.deidentify("SSN: 123-45-6789")
        assert "XXXXX" in result.deidentified_text

    def test_synthetic_replacement(self):
        """Synthetic strategy should replace with realistic data."""
        deid = TextDeidentifier(replacement_strategy="synthetic", use_ner=False)
        result = deid.deidentify("SSN: 123-45-6789")
        assert "123-45-6789" not in result.deidentified_text

    # --- Edge Cases ---

    def test_empty_text(self):
        """Should handle empty text."""
        result = self.deidentifier.deidentify("")
        assert result.deidentified_text == ""
        assert result.num_replacements == 0

    def test_no_phi(self):
        """Should not modify text without PHI."""
        text = "The patient has a mild cough and runny nose."
        result = self.deidentifier.deidentify(text)
        assert result.deidentified_text == text
        assert result.num_replacements == 0

    def test_medical_text_preserved(self):
        """Medical terms should NOT be removed (only PHI)."""
        text = "Diagnosed with pneumonia. Started Amoxicillin 500 mg TID."
        result = self.deidentifier.deidentify(text)
        assert "pneumonia" in result.deidentified_text
        assert "Amoxicillin" in result.deidentified_text

    def test_overlapping_entities(self):
        """Should handle overlapping detections gracefully."""
        text = "Dr. Jane Doe called 555-123-4567"
        result = self.deidentifier.deidentify(text)
        assert result.num_replacements >= 2

    def test_phi_types_filter(self):
        """Should only detect specified PHI types when filtered."""
        deid = TextDeidentifier(
            phi_types=["SSN", "EMAIL"],
            use_ner=False,
        )
        text = "SSN: 123-45-6789, Phone: 555-123-4567, email: a@b.com"
        result = deid.deidentify(text)
        assert "[SSN]" in result.deidentified_text
        assert "[EMAIL]" in result.deidentified_text
        assert "555-123-4567" in result.deidentified_text  # Phone not filtered

    def test_all_18_phi_types_covered(self):
        """All 18 HIPAA types should have replacement tokens."""
        expected_types = [
            "NAME", "DATE", "PHONE", "FAX", "EMAIL", "SSN", "MRN",
            "ACCOUNT", "LICENSE", "VEHICLE", "DEVICE", "URL", "IP",
            "BIOMETRIC", "PHOTO", "AGE", "LOCATION", "ZIP",
        ]
        for phi_type in expected_types:
            assert phi_type in PHI_REPLACEMENT_TOKENS
