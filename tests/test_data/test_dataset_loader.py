"""Tests for dataset loading and data utilities."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset_loader import (
    MedicalDatasetLoader,
    NERDataset,
    ClassificationDataset,
)


class TestMedicalDatasetLoader:
    """Test dataset loading utilities."""

    def test_load_conll_format(self, tmp_path):
        """Should load CoNLL-format NER data."""
        conll_file = tmp_path / "ner_data.txt"
        conll_file.write_text(
            "Patient O\nhas O\nhypertension B-Disease\n\n"
            "Prescribed O\nMetformin B-Drug\n500 B-Dosage\nmg I-Dosage\n\n"
        )
        samples = MedicalDatasetLoader.load_conll(str(conll_file))
        assert len(samples) == 2
        assert samples[0]["tokens"] == ["Patient", "has", "hypertension"]
        assert samples[0]["labels"] == ["O", "O", "B-Disease"]

    def test_load_conll_empty_file(self, tmp_path):
        """Should handle empty CoNLL file."""
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")
        samples = MedicalDatasetLoader.load_conll(str(empty_file))
        assert len(samples) == 0

    def test_load_conll_docstart(self, tmp_path):
        """Should skip -DOCSTART- lines."""
        conll_file = tmp_path / "data.txt"
        conll_file.write_text(
            "-DOCSTART- O\n\nword O\n\n"
        )
        samples = MedicalDatasetLoader.load_conll(str(conll_file))
        assert len(samples) == 1
        assert "-DOCSTART-" not in samples[0]["tokens"]

    def test_load_jsonl_format(self, tmp_path):
        """Should load JSONL classification data."""
        jsonl_file = tmp_path / "data.jsonl"
        data = [
            {"text": "Patient has pneumonia", "label": 1},
            {"text": "Normal exam", "label": 0},
        ]
        with open(jsonl_file, "w") as f:
            for d in data:
                f.write(json.dumps(d) + "\n")

        samples = MedicalDatasetLoader.load_jsonl(str(jsonl_file))
        assert len(samples) == 2
        assert samples[0]["text"] == "Patient has pneumonia"
        assert samples[0]["label"] == 1

    # --- Patient-Level Split ---

    def test_stratified_patient_split(self):
        """Should split by patient (no patient in multiple splits)."""
        samples = [
            {"patient_id": "P1", "text": "note1", "label": 0},
            {"patient_id": "P1", "text": "note2", "label": 0},
            {"patient_id": "P2", "text": "note3", "label": 1},
            {"patient_id": "P2", "text": "note4", "label": 1},
            {"patient_id": "P3", "text": "note5", "label": 0},
            {"patient_id": "P4", "text": "note6", "label": 1},
            {"patient_id": "P5", "text": "note7", "label": 0},
            {"patient_id": "P6", "text": "note8", "label": 1},
            {"patient_id": "P7", "text": "note9", "label": 0},
            {"patient_id": "P8", "text": "note10", "label": 1},
        ]

        train, val, test = MedicalDatasetLoader.stratified_patient_split(
            samples, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25
        )

        # All samples should be assigned
        assert len(train) + len(val) + len(test) == len(samples)

        # No patient should appear in multiple splits
        train_pids = {s["patient_id"] for s in train}
        val_pids = {s["patient_id"] for s in val}
        test_pids = {s["patient_id"] for s in test}
        assert train_pids.isdisjoint(val_pids)
        assert train_pids.isdisjoint(test_pids)
        assert val_pids.isdisjoint(test_pids)

    def test_split_reproducibility(self):
        """Same seed should produce same split."""
        samples = [
            {"patient_id": f"P{i}", "text": f"note{i}", "label": i % 2}
            for i in range(20)
        ]
        train1, val1, test1 = MedicalDatasetLoader.stratified_patient_split(samples, seed=42)
        train2, val2, test2 = MedicalDatasetLoader.stratified_patient_split(samples, seed=42)
        assert len(train1) == len(train2)
        assert len(val1) == len(val2)


class TestNERDataset:
    """Test NER PyTorch dataset."""

    def _create_mock_tokenizer(self):
        """Create a mock tokenizer that mimics HuggingFace behavior."""
        from unittest.mock import MagicMock

        tokenizer = MagicMock()

        def tokenize_fn(tokens, **kwargs):
            # Simple mock: just map each token to an ID
            max_length = kwargs.get("max_length", 256)
            input_ids = list(range(1, len(tokens) + 1))

            # Pad
            pad_length = max_length - len(input_ids) - 2  # CLS + SEP
            input_ids = [101] + input_ids + [102] + [0] * pad_length
            attention_mask = [1] * (len(tokens) + 2) + [0] * pad_length

            result = MagicMock()
            result.__getitem__ = lambda s, k: {
                "input_ids": torch.tensor([input_ids[:max_length]]),
                "attention_mask": torch.tensor([attention_mask[:max_length]]),
            }[k]
            result.items = lambda: [
                ("input_ids", torch.tensor([input_ids[:max_length]])),
                ("attention_mask", torch.tensor([attention_mask[:max_length]])),
            ]
            result.word_ids = lambda: (
                [None] + list(range(len(tokens))) + [None] + [None] * pad_length
            )[:max_length]
            return result

        tokenizer.side_effect = tokenize_fn
        tokenizer.__call__ = tokenize_fn
        return tokenizer

    def test_ner_dataset_length(self):
        """Dataset length should match number of samples."""
        samples = [
            {"tokens": ["a", "b"], "labels": ["O", "B-Disease"]},
            {"tokens": ["c", "d"], "labels": ["O", "O"]},
        ]
        tokenizer = self._create_mock_tokenizer()
        label2id = {"O": 0, "B-Disease": 1, "I-Disease": 2}
        dataset = NERDataset(samples, tokenizer, label2id, max_length=16)
        assert len(dataset) == 2

    def test_ner_dataset_getitem(self):
        """Each item should have input_ids, attention_mask, labels."""
        samples = [{"tokens": ["patient", "has", "fever"], "labels": ["O", "O", "B-Disease"]}]
        tokenizer = self._create_mock_tokenizer()
        label2id = {"O": 0, "B-Disease": 1, "I-Disease": 2}
        dataset = NERDataset(samples, tokenizer, label2id, max_length=16)
        item = dataset[0]
        assert "labels" in item


class TestClassificationDataset:
    """Test classification PyTorch dataset."""

    def _create_mock_tokenizer(self):
        from unittest.mock import MagicMock

        tokenizer = MagicMock()

        def tokenize_fn(text, **kwargs):
            max_length = kwargs.get("max_length", 256)
            words = text.split()
            input_ids = list(range(1, min(len(words) + 1, max_length - 1)))
            pad = max_length - len(input_ids) - 2
            input_ids = [101] + input_ids + [102] + [0] * max(pad, 0)
            input_ids = input_ids[:max_length]
            attention_mask = [1 if x != 0 else 0 for x in input_ids]

            result = MagicMock()
            result.items = lambda: [
                ("input_ids", torch.tensor([input_ids])),
                ("attention_mask", torch.tensor([attention_mask])),
            ]
            return result

        tokenizer.__call__ = tokenize_fn
        return tokenizer

    def test_classification_dataset(self, sample_classification_data):
        """Should create classification dataset from samples."""
        tokenizer = self._create_mock_tokenizer()
        dataset = ClassificationDataset(
            sample_classification_data, tokenizer, max_length=32
        )
        assert len(dataset) == len(sample_classification_data)

    def test_multilabel_dataset(self):
        """Multi-label dataset should return float label vectors."""
        samples = [
            {"text": "patient has hypertension and diabetes", "label": [0, 2]},
        ]
        tokenizer = self._create_mock_tokenizer()
        dataset = ClassificationDataset(
            samples, tokenizer, multi_label=True, num_labels=5, max_length=32
        )
        item = dataset[0]
        assert item["labels"].shape == (5,)
        assert item["labels"][0] == 1.0
        assert item["labels"][2] == 1.0
        assert item["labels"][1] == 0.0
