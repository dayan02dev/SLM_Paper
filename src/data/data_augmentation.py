"""Medical text data augmentation (Step 4 of preprocessing pipeline, Figure 2).

Implements augmentation strategies specifically designed for medical NLP:
- Synonym replacement using medical ontologies
- Random entity masking
- Sentence reordering for clinical notes
- Back-translation augmentation
"""

from __future__ import annotations

import random
import re
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Medical synonym groups for augmentation
MEDICAL_SYNONYMS = {
    "hypertension": ["high blood pressure", "HTN", "elevated BP"],
    "diabetes mellitus": ["diabetes", "DM", "sugar disease"],
    "myocardial infarction": ["heart attack", "MI", "cardiac infarction"],
    "cerebrovascular accident": ["stroke", "CVA", "brain attack"],
    "pneumonia": ["lung infection", "pulmonary infection"],
    "fracture": ["broken bone", "fx"],
    "hemorrhage": ["bleeding", "blood loss"],
    "edema": ["swelling", "fluid retention"],
    "dyspnea": ["shortness of breath", "SOB", "breathlessness"],
    "tachycardia": ["rapid heart rate", "fast pulse"],
    "bradycardia": ["slow heart rate"],
    "hypotension": ["low blood pressure"],
    "fever": ["pyrexia", "elevated temperature"],
    "nausea": ["queasiness", "feeling sick"],
    "headache": ["cephalalgia", "head pain"],
    "chest pain": ["thoracic pain", "precordial pain"],
    "abdominal pain": ["belly pain", "stomach ache"],
    "medication": ["drug", "medicine", "pharmaceutical"],
    "patient": ["pt", "individual", "subject"],
    "physician": ["doctor", "clinician", "provider"],
    "diagnosis": ["dx", "finding", "impression"],
    "prescription": ["rx", "order"],
    "tablet": ["tab", "pill"],
    "capsule": ["cap"],
    "milligrams": ["mg"],
    "twice daily": ["b.i.d.", "BID", "two times a day"],
    "three times daily": ["t.i.d.", "TID", "three times a day"],
    "as needed": ["p.r.n.", "PRN"],
    "by mouth": ["p.o.", "PO", "orally"],
}


class MedicalDataAugmenter:
    """Data augmentation for medical NLP datasets.

    Augmentation is critical for medical datasets which are often small
    and class-imbalanced.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._build_synonym_lookup()

    def _build_synonym_lookup(self):
        """Build reverse lookup from any synonym to all equivalents."""
        self._synonym_lookup: dict[str, list[str]] = {}
        for primary, synonyms in MEDICAL_SYNONYMS.items():
            all_forms = [primary] + synonyms
            for form in all_forms:
                self._synonym_lookup[form.lower()] = [
                    f for f in all_forms if f.lower() != form.lower()
                ]

    def augment_text(
        self,
        text: str,
        strategies: list[str] | None = None,
        num_augmented: int = 1,
    ) -> list[str]:
        """Apply augmentation strategies to generate new samples.

        Args:
            text: Original clinical text.
            strategies: List of strategies to apply. Options:
                - 'synonym': Replace medical terms with synonyms
                - 'mask': Randomly mask entities
                - 'reorder': Shuffle sentence order
                - 'delete': Random word deletion
            num_augmented: Number of augmented samples to generate.

        Returns:
            List of augmented text strings.
        """
        if strategies is None:
            strategies = ["synonym", "delete"]

        augmented = []
        for _ in range(num_augmented):
            result = text
            strategy = self.rng.choice(strategies)

            if strategy == "synonym":
                result = self._synonym_replacement(result)
            elif strategy == "mask":
                result = self._entity_masking(result)
            elif strategy == "reorder":
                result = self._sentence_reorder(result)
            elif strategy == "delete":
                result = self._random_deletion(result)

            if result != text:
                augmented.append(result)

        return augmented

    def augment_ner_sample(
        self,
        tokens: list[str],
        labels: list[str],
        strategies: list[str] | None = None,
    ) -> list[tuple[list[str], list[str]]]:
        """Augment a NER sample preserving BIO label alignment.

        This is more careful than text augmentation since we must
        maintain token-label correspondence.
        """
        if strategies is None:
            strategies = ["synonym", "delete"]

        augmented = []
        strategy = self.rng.choice(strategies)

        if strategy == "synonym":
            new_tokens, new_labels = self._ner_synonym_replacement(tokens, labels)
            augmented.append((new_tokens, new_labels))
        elif strategy == "delete":
            new_tokens, new_labels = self._ner_random_deletion(tokens, labels)
            augmented.append((new_tokens, new_labels))

        return augmented

    def _synonym_replacement(self, text: str, replace_ratio: float = 0.2) -> str:
        """Replace medical terms with synonyms."""
        result = text
        words = text.lower().split()
        num_replacements = max(1, int(len(words) * replace_ratio))

        replacements_made = 0
        for term, synonyms in self._synonym_lookup.items():
            if replacements_made >= num_replacements:
                break
            if term in result.lower():
                synonym = self.rng.choice(synonyms)
                pattern = re.compile(re.escape(term), re.IGNORECASE)
                result = pattern.sub(synonym, result, count=1)
                replacements_made += 1

        return result

    def _entity_masking(self, text: str, mask_ratio: float = 0.15) -> str:
        """Randomly mask medical entities with [MASK] token."""
        words = text.split()
        num_mask = max(1, int(len(words) * mask_ratio))
        mask_indices = self.rng.sample(range(len(words)), min(num_mask, len(words)))

        for idx in mask_indices:
            words[idx] = "[MASK]"

        return " ".join(words)

    def _sentence_reorder(self, text: str) -> str:
        """Shuffle sentence order (useful for clinical notes)."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) <= 1:
            return text
        self.rng.shuffle(sentences)
        return " ".join(sentences)

    def _random_deletion(self, text: str, delete_ratio: float = 0.1) -> str:
        """Randomly delete words (excluding medical terms)."""
        words = text.split()
        if len(words) <= 3:
            return text

        new_words = []
        for word in words:
            if word.lower() in self._synonym_lookup:
                new_words.append(word)  # Keep medical terms
            elif self.rng.random() > delete_ratio:
                new_words.append(word)

        return " ".join(new_words) if new_words else text

    def _ner_synonym_replacement(
        self, tokens: list[str], labels: list[str]
    ) -> tuple[list[str], list[str]]:
        """Replace tokens with synonyms maintaining BIO labels."""
        new_tokens = list(tokens)
        new_labels = list(labels)

        for i, (token, label) in enumerate(zip(tokens, labels)):
            if label == "O" and token.lower() in self._synonym_lookup:
                synonyms = self._synonym_lookup[token.lower()]
                single_word_synonyms = [s for s in synonyms if " " not in s]
                if single_word_synonyms and self.rng.random() < 0.3:
                    new_tokens[i] = self.rng.choice(single_word_synonyms)

        return new_tokens, new_labels

    def _ner_random_deletion(
        self, tokens: list[str], labels: list[str]
    ) -> tuple[list[str], list[str]]:
        """Randomly delete non-entity tokens from NER sample."""
        if len(tokens) <= 5:
            return tokens, labels

        new_tokens = []
        new_labels = []

        for token, label in zip(tokens, labels):
            if label != "O":
                new_tokens.append(token)
                new_labels.append(label)
            elif self.rng.random() > 0.1:
                new_tokens.append(token)
                new_labels.append(label)

        return new_tokens if new_tokens else tokens, new_labels if new_labels else labels
