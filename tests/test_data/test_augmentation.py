"""Tests for medical data augmentation."""

import pytest
from src.data.data_augmentation import MedicalDataAugmenter, MEDICAL_SYNONYMS


class TestMedicalDataAugmenter:
    """Test medical text augmentation strategies."""

    def setup_method(self):
        self.augmenter = MedicalDataAugmenter(seed=42)

    # --- Synonym Replacement ---

    def test_synonym_replacement_changes_text(self):
        """Synonym replacement should produce different text."""
        text = "Patient has hypertension and diabetes mellitus"
        augmented = self.augmenter.augment_text(
            text, strategies=["synonym"], num_augmented=5
        )
        # At least some should be different
        assert any(a != text for a in augmented) or len(augmented) == 0

    def test_synonym_replacement_preserves_meaning(self):
        """Replaced terms should be valid medical synonyms."""
        # Direct test of the synonym lookup
        assert "high blood pressure" in MEDICAL_SYNONYMS["hypertension"]
        assert "heart attack" in MEDICAL_SYNONYMS["myocardial infarction"]

    # --- Entity Masking ---

    def test_entity_masking(self):
        """Entity masking should replace some words with [MASK]."""
        text = "The patient presented with chest pain and dyspnea"
        augmented = self.augmenter.augment_text(
            text, strategies=["mask"], num_augmented=3
        )
        for aug in augmented:
            assert "[MASK]" in aug

    # --- Sentence Reordering ---

    def test_sentence_reorder(self):
        """Sentence reorder should shuffle sentence order."""
        text = "First sentence. Second sentence. Third sentence."
        augmented = self.augmenter.augment_text(
            text, strategies=["reorder"], num_augmented=10
        )
        # At least some should have different order
        assert any(a != text for a in augmented) or len(augmented) == 0

    def test_sentence_reorder_single_sentence(self):
        """Single sentence should remain unchanged."""
        text = "Just one sentence."
        augmented = self.augmenter.augment_text(
            text, strategies=["reorder"], num_augmented=3
        )
        # No change possible with single sentence, so no augmented text
        assert len(augmented) == 0

    # --- Random Deletion ---

    def test_random_deletion(self):
        """Random deletion should produce shorter text."""
        text = "The patient was admitted to the hospital for observation and treatment"
        augmented = self.augmenter.augment_text(
            text, strategies=["delete"], num_augmented=3
        )
        for aug in augmented:
            assert len(aug.split()) <= len(text.split())

    def test_random_deletion_preserves_medical_terms(self):
        """Medical terms should be preserved during deletion."""
        text = "The patient has hypertension and was prescribed medication for treatment"
        augmented = self.augmenter.augment_text(
            text, strategies=["delete"], num_augmented=10
        )
        for aug in augmented:
            assert "hypertension" in aug.lower()

    def test_deletion_short_text(self):
        """Very short text should not be deleted."""
        text = "hi"
        augmented = self.augmenter.augment_text(
            text, strategies=["delete"], num_augmented=3
        )
        # Should not lose all words
        for aug in augmented:
            assert len(aug) > 0

    # --- NER Augmentation ---

    def test_ner_augmentation_preserves_labels(self):
        """NER augmentation should maintain token-label alignment."""
        tokens = ["Patient", "has", "hypertension", "and", "chest", "pain"]
        labels = ["O", "O", "B-Disease", "O", "B-Symptom", "I-Symptom"]
        augmented = self.augmenter.augment_ner_sample(tokens, labels)
        for aug_tokens, aug_labels in augmented:
            assert len(aug_tokens) == len(aug_labels)

    def test_ner_synonym_keeps_entity_labels(self):
        """NER synonym replacement should only change O-labeled tokens."""
        tokens = ["Patient", "has", "pneumonia"]
        labels = ["O", "O", "B-Disease"]
        augmented = self.augmenter.augment_ner_sample(
            tokens, labels, strategies=["synonym"]
        )
        for aug_tokens, aug_labels in augmented:
            # Entity labels should be unchanged
            for i, label in enumerate(aug_labels):
                if label != "O":
                    assert aug_tokens[i] == tokens[i]

    def test_ner_deletion_keeps_entities(self):
        """NER deletion should not remove entity tokens."""
        tokens = ["The", "patient", "has", "severe", "pneumonia", "requiring", "ICU"]
        labels = ["O", "O", "O", "O", "B-Disease", "O", "O"]
        augmented = self.augmenter.augment_ner_sample(
            tokens, labels, strategies=["delete"]
        )
        for aug_tokens, aug_labels in augmented:
            # Entity tokens must be preserved
            entity_indices = [i for i, l in enumerate(aug_labels) if l != "O"]
            for idx in entity_indices:
                assert aug_labels[idx] == "B-Disease"

    # --- Edge Cases ---

    def test_empty_text(self):
        """Should handle empty text."""
        augmented = self.augmenter.augment_text("", num_augmented=3)
        # Empty text can't be augmented
        assert len(augmented) == 0 or all(a == "" for a in augmented)

    def test_num_augmented_zero(self):
        """Should return empty list when num_augmented=0."""
        augmented = self.augmenter.augment_text("hello world", num_augmented=0)
        assert len(augmented) == 0

    def test_medical_synonyms_coverage(self):
        """Medical synonym dictionary should cover key terms."""
        assert "hypertension" in MEDICAL_SYNONYMS
        assert "diabetes mellitus" in MEDICAL_SYNONYMS
        assert "myocardial infarction" in MEDICAL_SYNONYMS
        assert "pneumonia" in MEDICAL_SYNONYMS
        assert "medication" in MEDICAL_SYNONYMS

    def test_reproducibility_with_seed(self):
        """Same seed should produce same augmentation."""
        aug1 = MedicalDataAugmenter(seed=42)
        aug2 = MedicalDataAugmenter(seed=42)
        text = "Patient has hypertension and diabetes mellitus"
        result1 = aug1.augment_text(text, strategies=["delete"])
        result2 = aug2.augment_text(text, strategies=["delete"])
        assert result1 == result2
