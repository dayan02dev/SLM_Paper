"""Shared test fixtures for the medical SLM test suite."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sample_medical_text():
    """Sample clinical note for testing."""
    return (
        "Patient John Smith, age 65 y/o, presented with chest pain and dyspnea. "
        "History of hypertension (HTN) and diabetes mellitus type 2 (DM2). "
        "Current medications: Metformin 500 mg b.i.d., Lisinopril 10 mg daily. "
        "BP: 140/90 mmHg, HR: 88 bpm. "
        "Assessment: Acute coronary syndrome. Plan: Admit to CCU, "
        "start Aspirin 325 mg, Heparin drip per protocol."
    )


@pytest.fixture
def sample_ner_tokens():
    """Sample tokenized NER input."""
    return {
        "tokens": [
            "Patient", "presented", "with", "chest", "pain", "and",
            "hypertension", ".", "Started", "Metformin", "500", "mg", "."
        ],
        "labels": [
            "O", "O", "O", "B-Symptom", "I-Symptom", "O",
            "B-Disease", "O", "O", "B-Drug", "B-Dosage", "I-Dosage", "O"
        ],
    }


@pytest.fixture
def sample_classification_data():
    """Sample classification dataset."""
    return [
        {"text": "Patient has severe pneumonia with bilateral infiltrates", "label": 1},
        {"text": "Normal chest X-ray, no acute findings", "label": 0},
        {"text": "Acute myocardial infarction with ST elevation", "label": 1},
        {"text": "Routine follow-up, all labs within normal limits", "label": 0},
        {"text": "Diabetic ketoacidosis requiring ICU admission", "label": 1},
        {"text": "Mild upper respiratory infection, discharged home", "label": 0},
    ]


@pytest.fixture
def sample_image():
    """Create a sample medical document image (synthetic)."""
    # Create a 300 DPI A4-like image with white background and black text
    height, width = 600, 400
    image = np.ones((height, width, 3), dtype=np.uint8) * 255

    # Add some synthetic text-like patterns (horizontal lines)
    for y in range(50, 500, 30):
        line_width = np.random.randint(100, 350)
        image[y : y + 2, 30 : 30 + line_width] = 0

    return image


@pytest.fixture
def sample_grayscale_image():
    """Create a grayscale version of sample image."""
    height, width = 400, 300
    image = np.ones((height, width), dtype=np.uint8) * 255
    for y in range(40, 350, 25):
        line_width = np.random.randint(80, 250)
        image[y : y + 2, 20 : 20 + line_width] = 0
    return image


@pytest.fixture
def sample_skewed_image():
    """Create a skewed image for deskewing tests."""
    import cv2
    height, width = 400, 300
    image = np.ones((height, width), dtype=np.uint8) * 255

    for y in range(40, 350, 25):
        image[y : y + 2, 20:260] = 0

    # Apply rotation to create skew
    center = (width // 2, height // 2)
    M = cv2.getRotationMatrix2D(center, 5.0, 1.0)
    skewed = cv2.warpAffine(image, M, (width, height), borderValue=255)
    return skewed


@pytest.fixture
def sample_phi_text():
    """Sample text with multiple PHI types for deidentification testing."""
    return (
        "Dr. Smith treated patient Jane Doe (DOB: 03/15/1985) at "
        "City General Hospital. MRN: MRN12345. "
        "Contact: 555-123-4567, email jane.doe@email.com. "
        "SSN: 123-45-6789. Address: 123 Main St, Springfield, 62704. "
        "Follow-up scheduled for January 15, 2025."
    )


@pytest.fixture
def sample_ocr_reference_pairs():
    """Sample reference/hypothesis pairs for OCR evaluation."""
    return {
        "references": [
            "Metformin 500 mg",
            "Lisinopril 10 mg daily",
            "Patient Name: John Smith",
            "Date of Birth: 01/15/1960",
            "Diagnosis: Hypertension",
        ],
        "hypotheses": [
            "Metformin 500 mg",
            "Lisinopril 1O mg daily",   # O instead of 0
            "Patient Name: John Srnith",  # m→rn
            "Date of Birth: 01/15/1960",
            "Diagnosis: Hypertension",
        ],
    }


@pytest.fixture
def binary_classification_data():
    """Binary classification ground truth and predictions."""
    y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    y_prob = np.array([
        [0.1, 0.9], [0.8, 0.2], [0.2, 0.8], [0.6, 0.4], [0.9, 0.1],
        [0.3, 0.7], [0.4, 0.6], [0.7, 0.3], [0.1, 0.9], [0.2, 0.8],
        [0.85, 0.15], [0.55, 0.45], [0.15, 0.85], [0.75, 0.25], [0.9, 0.1],
        [0.2, 0.8], [0.8, 0.2], [0.3, 0.7], [0.65, 0.35], [0.7, 0.3],
    ])
    return y_true, y_pred, y_prob
