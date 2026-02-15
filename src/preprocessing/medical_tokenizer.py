"""Medical text tokenization with domain vocabulary handling.

Implements Step 3 of the preprocessing pipeline (Figure 2):
Tokenization with medical vocabulary, including handling of
medical abbreviations, drug names, and clinical terminology.
"""

from __future__ import annotations

import re
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Common medical abbreviations that should not be split
MEDICAL_ABBREVIATIONS = {
    "b.i.d.", "t.i.d.", "q.i.d.", "q.d.", "p.r.n.", "p.o.", "i.v.",
    "i.m.", "s.c.", "s.l.", "q.h.", "q.4h.", "q.6h.", "q.8h.",
    "a.c.", "p.c.", "h.s.", "stat", "mg", "mcg", "ml", "cc",
    "mmHg", "bpm", "kg", "lb", "oz", "hr", "min", "sec",
    "WBC", "RBC", "Hgb", "Hct", "BUN", "Cr", "Na", "K",
    "Ca", "Mg", "Cl", "HCO3", "BNP", "CRP", "ESR", "LDH",
    "AST", "ALT", "ALP", "GGT", "INR", "PT", "PTT", "aPTT",
    "CT", "MRI", "ECG", "EKG", "CXR", "ABG", "CBC", "CMP",
    "BMP", "UA", "CSF", "EEG", "EMG", "PFT", "BMI",
    "COPD", "CHF", "CAD", "MI", "CVA", "TIA", "DVT", "PE",
    "UTI", "GERD", "DM", "HTN", "HLD", "CKD", "ESRD",
}

# Drug name patterns (common suffixes)
DRUG_SUFFIXES = [
    "mab", "nib", "zumab", "ximab", "olol", "pril", "sartan",
    "statin", "prazole", "tidine", "cillin", "mycin", "cycline",
    "floxacin", "azole", "pine", "dipine", "pamil", "olam",
    "azepam", "barbital", "morph", "codone", "fentanil",
]


class MedicalTokenizer:
    """Medical-domain-aware text tokenizer.

    Handles clinical abbreviations, drug names, lab values, and
    structured medical text (vital signs, dosages, etc.).
    """

    def __init__(
        self,
        lowercase: bool = False,
        preserve_medical_terms: bool = True,
        max_length: int = 256,
    ):
        self.lowercase = lowercase
        self.preserve_medical_terms = preserve_medical_terms
        self.max_length = max_length

        # Build regex for medical terms
        self._med_abbrev_pattern = re.compile(
            r"\b(" + "|".join(re.escape(a) for a in MEDICAL_ABBREVIATIONS) + r")\b",
            re.IGNORECASE,
        )

        # Patterns for structured medical data
        self._vital_pattern = re.compile(
            r"\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*(?:mmHg)?\b"
        )
        self._dosage_pattern = re.compile(
            r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|ml|cc|g|units?|IU)\b",
            re.IGNORECASE,
        )
        self._lab_value_pattern = re.compile(
            r"\b([A-Za-z]+)\s*[:=]\s*(\d+(?:\.\d+)?)\s*([A-Za-z/%]*)\b"
        )

    def tokenize(self, text: str) -> list[str]:
        """Tokenize medical text preserving domain-specific terms."""
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text.strip())

        if self.preserve_medical_terms:
            text = self._protect_medical_terms(text)

        # Standard word tokenization
        tokens = self._word_tokenize(text)

        if self.lowercase:
            tokens = [
                t if self._is_medical_abbreviation(t) else t.lower()
                for t in tokens
            ]

        return tokens

    def prepare_for_transformer(
        self,
        text: str,
        tokenizer: Any,
        max_length: int | None = None,
    ) -> dict[str, Any]:
        """Prepare text for transformer input with medical preprocessing.

        Args:
            text: Raw clinical text.
            tokenizer: HuggingFace tokenizer instance.
            max_length: Override max sequence length.

        Returns:
            Dictionary with input_ids, attention_mask, etc.
        """
        max_length = max_length or self.max_length

        # Clean and normalize
        cleaned = self.clean_clinical_text(text)

        encoding = tokenizer(
            cleaned,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        return encoding

    def clean_clinical_text(self, text: str) -> str:
        """Clean clinical text while preserving medical meaning."""
        # Normalize unicode characters
        text = text.replace("\u2013", "-").replace("\u2014", "-")
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")

        # Normalize whitespace but preserve newlines for structure
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove non-printable characters
        text = re.sub(r"[^\x20-\x7E\n\r\t]", "", text)

        # Standardize common medical notation
        text = re.sub(r"(\d+)\s*x\s*(\d+)", r"\1x\2", text)  # "3 x 5" -> "3x5"

        return text.strip()

    def extract_structured_data(self, text: str) -> dict[str, Any]:
        """Extract structured medical data from clinical text.

        Extracts vitals, dosages, and lab values into structured format.
        """
        result: dict[str, Any] = {
            "vitals": [],
            "dosages": [],
            "lab_values": [],
            "medical_terms": [],
        }

        # Extract vital signs (e.g., "120/80 mmHg")
        for match in self._vital_pattern.finditer(text):
            result["vitals"].append({
                "systolic": float(match.group(1)),
                "diastolic": float(match.group(2)),
                "raw": match.group(0),
            })

        # Extract dosages (e.g., "500 mg")
        for match in self._dosage_pattern.finditer(text):
            result["dosages"].append({
                "value": float(match.group(1)),
                "unit": match.group(2),
                "raw": match.group(0),
            })

        # Extract lab values (e.g., "WBC: 12.5")
        for match in self._lab_value_pattern.finditer(text):
            result["lab_values"].append({
                "test": match.group(1),
                "value": float(match.group(2)),
                "unit": match.group(3) if match.group(3) else "",
                "raw": match.group(0),
            })

        # Extract medical abbreviations
        for match in self._med_abbrev_pattern.finditer(text):
            result["medical_terms"].append(match.group(0))

        return result

    def _protect_medical_terms(self, text: str) -> str:
        """Replace dots in medical abbreviations with DOT to prevent splitting."""
        protected = text
        for abbrev in sorted(MEDICAL_ABBREVIATIONS, key=len, reverse=True):
            # Only protect abbreviations that contain dots (e.g., "b.i.d.")
            # Non-dotted terms (e.g., "mg", "CBC") are already tokenized correctly
            if "." not in abbrev:
                continue
            pattern = re.compile(r"\b" + re.escape(abbrev) + r"\b", re.IGNORECASE)
            protected = pattern.sub(abbrev.replace(".", "DOT"), protected)
        return protected

    @staticmethod
    def _word_tokenize(text: str) -> list[str]:
        """Basic word tokenization preserving medical notation."""
        tokens = re.findall(
            r"\b[\w.]+(?:DOT[\w.]+)*\b|[^\s\w]",
            text,
        )
        # Restore dots in medical abbreviations
        return [t.replace("DOT", ".") for t in tokens if t.strip()]

    @staticmethod
    def _is_medical_abbreviation(token: str) -> bool:
        """Check if a token is a known medical abbreviation."""
        return token.upper() in {a.upper() for a in MEDICAL_ABBREVIATIONS}
