"""Dataset loaders for medical NLP datasets.

Supports loading datasets described in Table 1-2 of the paper:
- MIMIC-III/IV (via PhysioNet credentials)
- MedMCQA (via HuggingFace)
- PMC-Patients
- n2c2 challenges
- NCBI Disease, BC5CDR (NER benchmarks)
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset

from src.utils.logger import get_logger

logger = get_logger(__name__)


class NERDataset(Dataset):
    """Token classification dataset for medical NER.

    Expected input format (CoNLL-style):
    Each sample is a dict with:
        - 'tokens': list[str]
        - 'labels': list[str] (BIO tags)
    """

    def __init__(
        self,
        samples: list[dict[str, list[str]]],
        tokenizer: Any,
        label2id: dict[str, int],
        max_length: int = 256,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        tokens = sample["tokens"]
        labels = sample["labels"]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Align labels with subword tokens
        word_ids = encoding.word_ids()
        aligned_labels = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                aligned_labels.append(
                    self.label2id.get(labels[word_idx], 0)
                )
            else:
                orig_label = labels[word_idx]
                if orig_label.startswith("B-"):
                    aligned_labels.append(
                        self.label2id.get("I-" + orig_label[2:], -100)
                    )
                else:
                    aligned_labels.append(
                        self.label2id.get(orig_label, -100)
                    )
            previous_word_idx = word_idx

        result = {k: v.squeeze(0) for k, v in encoding.items()}
        result["labels"] = torch.tensor(aligned_labels)
        return result


class ClassificationDataset(Dataset):
    """Sequence classification dataset for medical text.

    Expected input format:
    Each sample is a dict with:
        - 'text': str
        - 'label': int or list[int] (for multi-label)
    """

    def __init__(
        self,
        samples: list[dict],
        tokenizer: Any,
        max_length: int = 256,
        multi_label: bool = False,
        num_labels: int = 2,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.multi_label = multi_label
        self.num_labels = num_labels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        encoding = self.tokenizer(
            sample["text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        result = {k: v.squeeze(0) for k, v in encoding.items()}

        if self.multi_label:
            label_vector = torch.zeros(self.num_labels)
            for label_id in sample["label"]:
                label_vector[label_id] = 1.0
            result["labels"] = label_vector
        else:
            result["labels"] = torch.tensor(sample["label"])

        return result


class MedicalDatasetLoader:
    """Unified loader for medical NLP datasets.

    Handles loading from various formats and converting to PyTorch datasets
    compatible with the training pipeline.
    """

    @staticmethod
    def load_conll(
        file_path: str | Path,
        token_col: int = 0,
        label_col: int = -1,
        separator: str = " ",
    ) -> list[dict[str, list[str]]]:
        """Load a CoNLL-format NER dataset.

        Format: one token per line, sentences separated by blank lines.
        """
        samples = []
        tokens = []
        labels = []

        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    if tokens:
                        samples.append({"tokens": tokens, "labels": labels})
                        tokens = []
                        labels = []
                    continue

                if line.startswith("-DOCSTART-"):
                    continue

                parts = line.split(separator)
                if len(parts) >= 2:
                    tokens.append(parts[token_col])
                    labels.append(parts[label_col])

        if tokens:
            samples.append({"tokens": tokens, "labels": labels})

        logger.info(f"Loaded {len(samples)} samples from {file_path}")
        return samples

    @staticmethod
    def load_jsonl(
        file_path: str | Path,
        text_key: str = "text",
        label_key: str = "label",
    ) -> list[dict]:
        """Load a JSONL dataset (one JSON object per line)."""
        samples = []
        with open(file_path) as f:
            for line in f:
                obj = json.loads(line.strip())
                samples.append({
                    "text": obj[text_key],
                    "label": obj[label_key],
                })
        logger.info(f"Loaded {len(samples)} samples from {file_path}")
        return samples

    @staticmethod
    def load_huggingface(
        dataset_name: str,
        split: str = "train",
        token_col: str = "tokens",
        label_col: str = "ner_tags",
        text_col: str | None = None,
    ) -> list[dict]:
        """Load a dataset from HuggingFace Datasets hub.

        Supports NER datasets (tokens + tags) and classification datasets (text + label).
        """
        from datasets import load_dataset

        dataset = load_dataset(dataset_name, split=split)
        samples = []

        if text_col:
            for example in dataset:
                samples.append({
                    "text": example[text_col],
                    "label": example[label_col],
                })
        else:
            for example in dataset:
                samples.append({
                    "tokens": example[token_col],
                    "labels": example[label_col],
                })

        logger.info(f"Loaded {len(samples)} samples from {dataset_name} ({split})")
        return samples

    @staticmethod
    def load_ncbi_disease() -> dict[str, list[dict]]:
        """Load NCBI Disease NER dataset from HuggingFace.

        One of the key benchmarks from Table 3: PubMedBERT F1=0.909
        """
        from datasets import load_dataset

        dataset = load_dataset("ncbi_disease")
        label_names = ["O", "B-Disease", "I-Disease"]

        result = {}
        for split in ["train", "validation", "test"]:
            samples = []
            for example in dataset[split]:
                labels = [label_names[tag] for tag in example["ner_tags"]]
                samples.append({
                    "tokens": example["tokens"],
                    "labels": labels,
                })
            result[split] = samples

        logger.info(
            f"NCBI Disease: train={len(result['train'])}, "
            f"val={len(result['validation'])}, test={len(result['test'])}"
        )
        return result

    @staticmethod
    def load_bc5cdr(entity_type: str = "disease") -> dict[str, list[dict]]:
        """Load BC5CDR NER dataset from HuggingFace.

        Key benchmark from Table 3: PubMedBERT F1=0.836
        entity_type: 'disease' or 'chemical'
        """
        from datasets import load_dataset

        dataset = load_dataset("tner/bc5cdr")

        result = {}
        for split in ["train", "validation", "test"]:
            samples = []
            for example in dataset[split]:
                samples.append({
                    "tokens": example["tokens"],
                    "labels": example["tags"],
                })
            result[split] = samples

        return result

    @staticmethod
    def load_medmcqa() -> dict[str, list[dict]]:
        """Load MedMCQA dataset (194K medical questions from Table 1)."""
        from datasets import load_dataset

        dataset = load_dataset("openlifescienceai/medmcqa")

        result = {}
        for split in ["train", "validation"]:
            samples = []
            for example in dataset[split]:
                samples.append({
                    "text": example["question"],
                    "label": example["cop"],  # correct option
                    "options": [
                        example.get("opa", ""),
                        example.get("opb", ""),
                        example.get("opc", ""),
                        example.get("opd", ""),
                    ],
                    "subject": example.get("subject_name", ""),
                })
            result[split] = samples

        logger.info(f"MedMCQA: {len(result['train'])} train, {len(result['validation'])} val")
        return result

    @staticmethod
    def load_pmc_patients(split: str = "train") -> list[dict]:
        """Load PMC-Patients dataset (~167K patient summaries) from HuggingFace.

        PMC-Patients contains patient case summaries extracted from PubMed Central
        open-access articles (Table 1). Each sample includes the patient narrative
        and associated metadata.

        Args:
            split: Dataset split to load. One of 'train', 'validation', 'test'.
                If the dataset only provides a single split, it will be returned
                regardless of this argument.

        Returns:
            List of dicts with keys:
                - 'text': patient summary text
                - 'label': 0 (default; no supervised labels provided)
                - 'patient_id': unique identifier from the dataset
                - 'title': article title (if available)
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "The 'datasets' library is required for loading PMC-Patients. "
                "Install it with: pip install datasets"
            )

        try:
            dataset = load_dataset("zhengyun21/PMC-Patients", split=split)
        except ValueError:
            # Some versions of the dataset only have a single split
            logger.warning(
                f"Split '{split}' not found for PMC-Patients. "
                "Loading the default split instead."
            )
            dataset = load_dataset("zhengyun21/PMC-Patients", split="train")

        samples = []
        for example in dataset:
            text = example.get("patient", "") or example.get("text", "")
            samples.append({
                "text": text,
                "label": 0,
                "patient_id": example.get("patient_uid", example.get("patient_id", "")),
                "title": example.get("title", ""),
            })

        logger.info(f"PMC-Patients: loaded {len(samples)} patient summaries ({split})")
        return samples

    @staticmethod
    def load_medcd(data_dir: str | Path) -> dict[str, list[dict]]:
        """Load MedCD dataset (~1.7M EHR clinical decision examples) from local files.

        MedCD (Medical Clinical Decision) is an EHR-based dataset distributed via
        IEEE DataPort (Table 1). Because it requires credentialed access, this
        loader expects the data to already be downloaded locally.

        The loader supports both CSV and JSON/JSONL file formats. It looks for
        files named ``train.{csv,json,jsonl}``, ``validation.{csv,json,jsonl}``,
        and ``test.{csv,json,jsonl}`` inside *data_dir*.

        Args:
            data_dir: Path to the directory containing the MedCD data files.

        Returns:
            Dict mapping split names to lists of sample dicts with keys:
                - 'text': clinical note / EHR text
                - 'label': clinical decision label (int)
                - 'patient_id': patient identifier (if present)

        Raises:
            FileNotFoundError: If *data_dir* does not exist or contains no
                recognisable data files.
        """
        data_dir = Path(data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(
                f"MedCD data directory not found: {data_dir}\n"
                "The MedCD dataset requires credentialed access from IEEE DataPort.\n"
                "To obtain access:\n"
                "  1. Visit https://ieee-dataport.org and search for 'MedCD'\n"
                "  2. Request access and accept the Data Use Agreement\n"
                "  3. Download and extract the files into a local directory\n"
                "  4. Pass that directory path to this loader"
            )

        result: dict[str, list[dict]] = {}
        splits_found = False

        for split in ["train", "validation", "test"]:
            samples: list[dict] = []

            # Try CSV first
            csv_path = data_dir / f"{split}.csv"
            if csv_path.exists():
                splits_found = True
                with open(csv_path, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        text = row.get("text", "") or row.get("note", "") or row.get("clinical_note", "")
                        label_raw = row.get("label", "") or row.get("decision", "") or row.get("clinical_decision", "0")
                        try:
                            label = int(label_raw)
                        except (ValueError, TypeError):
                            label = 0
                        samples.append({
                            "text": text,
                            "label": label,
                            "patient_id": row.get("patient_id", ""),
                        })

            # Try JSON / JSONL
            for ext in ["json", "jsonl"]:
                json_path = data_dir / f"{split}.{ext}"
                if json_path.exists():
                    splits_found = True
                    with open(json_path, encoding="utf-8") as f:
                        if ext == "json":
                            data = json.load(f)
                            if isinstance(data, dict):
                                data = data.get("data", data.get("samples", []))
                        else:
                            data = [json.loads(line) for line in f if line.strip()]

                    for obj in data:
                        text = obj.get("text", "") or obj.get("note", "") or obj.get("clinical_note", "")
                        label_raw = obj.get("label", obj.get("decision", obj.get("clinical_decision", 0)))
                        try:
                            label = int(label_raw)
                        except (ValueError, TypeError):
                            label = 0
                        samples.append({
                            "text": text,
                            "label": label,
                            "patient_id": obj.get("patient_id", ""),
                        })

            if samples:
                result[split] = samples

        if not splits_found:
            raise FileNotFoundError(
                f"No recognisable MedCD data files found in {data_dir}. "
                "Expected files named train.csv, train.json, or train.jsonl "
                "(and optionally validation/test splits in the same format)."
            )

        for split, samples in result.items():
            logger.info(f"MedCD ({split}): loaded {len(samples)} samples")

        return result

    @staticmethod
    def load_mimic(
        data_dir: str | Path,
        version: str = "iv",
    ) -> dict[str, list[dict]]:
        """Load MIMIC-III or MIMIC-IV clinical notes from local files.

        MIMIC (Medical Information Mart for Intensive Care) is a large
        credentialed-access EHR dataset hosted on PhysioNet (Table 1). Users
        must complete CITI training and sign a Data Use Agreement before
        downloading the data.

        This loader reads the ``NOTEEVENTS.csv`` file (MIMIC-III) or the
        ``discharge.csv`` / ``radiology.csv`` files (MIMIC-IV ``note`` module).

        Args:
            data_dir: Root directory of the MIMIC dataset. For MIMIC-III this
                should point to the folder containing ``NOTEEVENTS.csv.gz`` or
                ``NOTEEVENTS.csv``. For MIMIC-IV this should contain the
                ``note/`` subdirectory.
            version: ``'iii'`` for MIMIC-III or ``'iv'`` for MIMIC-IV.

        Returns:
            Dict with a single ``'all'`` key mapping to a list of dicts:
                - 'text': clinical note text
                - 'label': 0 (no default supervised label)
                - 'patient_id': SUBJECT_ID / subject_id
                - 'note_type': category / note type
                - 'hadm_id': hospital admission identifier

        Raises:
            FileNotFoundError: If the expected note files cannot be found.
            ValueError: If *version* is not ``'iii'`` or ``'iv'``.
        """
        data_dir = Path(data_dir)
        version = version.lower().strip()

        if version not in ("iii", "iv", "3", "4"):
            raise ValueError(
                f"Invalid MIMIC version '{version}'. Use 'iii' or 'iv'."
            )

        # Normalise version strings
        if version in ("3", "iii"):
            version = "iii"
        else:
            version = "iv"

        if not data_dir.exists():
            raise FileNotFoundError(
                f"MIMIC data directory not found: {data_dir}\n"
                "MIMIC-III/IV requires credentialed access from PhysioNet.\n"
                "To obtain access:\n"
                "  1. Create an account at https://physionet.org\n"
                "  2. Complete the required CITI training course\n"
                "  3. Sign the Data Use Agreement for MIMIC-III or MIMIC-IV\n"
                "  4. Download the dataset and extract it locally\n"
                "  5. Pass the extraction directory to this loader"
            )

        import gzip

        samples: list[dict] = []

        if version == "iii":
            # MIMIC-III: NOTEEVENTS.csv or NOTEEVENTS.csv.gz
            note_path = data_dir / "NOTEEVENTS.csv"
            note_gz_path = data_dir / "NOTEEVENTS.csv.gz"

            if note_path.exists():
                opener = open(note_path, newline="", encoding="utf-8")
            elif note_gz_path.exists():
                opener = gzip.open(note_gz_path, mode="rt", encoding="utf-8")
            else:
                raise FileNotFoundError(
                    f"Could not find NOTEEVENTS.csv or NOTEEVENTS.csv.gz in {data_dir}. "
                    "Please ensure the MIMIC-III data is fully extracted."
                )

            with opener as f:
                reader = csv.DictReader(f)
                for row in reader:
                    text = row.get("TEXT", "")
                    if not text or not text.strip():
                        continue
                    samples.append({
                        "text": text.strip(),
                        "label": 0,
                        "patient_id": row.get("SUBJECT_ID", ""),
                        "note_type": row.get("CATEGORY", ""),
                        "hadm_id": row.get("HADM_ID", ""),
                    })

        else:
            # MIMIC-IV: note/discharge.csv and note/radiology.csv
            note_dir = data_dir / "note"
            if not note_dir.exists():
                # Some extractions place files directly in data_dir
                note_dir = data_dir

            note_files = []
            for fname in ["discharge.csv", "discharge.csv.gz",
                          "radiology.csv", "radiology.csv.gz"]:
                candidate = note_dir / fname
                if candidate.exists():
                    note_files.append(candidate)

            if not note_files:
                raise FileNotFoundError(
                    f"Could not find discharge.csv or radiology.csv in "
                    f"{note_dir}. Please ensure the MIMIC-IV note module "
                    "is downloaded and extracted."
                )

            for note_file in note_files:
                if note_file.suffix == ".gz":
                    opener = gzip.open(note_file, mode="rt", encoding="utf-8")
                else:
                    opener = open(note_file, newline="", encoding="utf-8")

                note_type = note_file.stem.replace(".csv", "")
                with opener as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        text = row.get("text", "")
                        if not text or not text.strip():
                            continue
                        samples.append({
                            "text": text.strip(),
                            "label": 0,
                            "patient_id": row.get("subject_id", ""),
                            "note_type": note_type,
                            "hadm_id": row.get("hadm_id", ""),
                        })

        logger.info(f"MIMIC-{version.upper()}: loaded {len(samples)} clinical notes")
        return {"all": samples}

    @staticmethod
    def load_n2c2(
        data_dir: str | Path,
        challenge_year: int | str = 2018,
    ) -> dict[str, list[dict]]:
        """Load n2c2 (National NLP Clinical Challenges) data from local files.

        n2c2 challenges (formerly i2b2) provide de-identified clinical notes for
        various NLP tasks such as NER, relation extraction, and classification
        (Table 1). The data requires a Data Use Agreement through Harvard DBMI.

        Supported directory layouts::

            data_dir/
              training/        # or train/
                *.txt          # clinical notes
                *.ann          # standoff annotations (brat format)
              test/
                *.txt
                *.ann

        For NER tasks (annotation files present), this loader parses brat-format
        ``.ann`` files and converts them into token-level BIO tags.

        For classification tasks (no ``.ann`` files), clinical notes are loaded
        as text samples.

        Args:
            data_dir: Path to the n2c2 challenge data directory.
            challenge_year: The challenge year (e.g. 2006, 2008, 2010, 2012,
                2014, 2018). Used for logging and potential format differences.

        Returns:
            Dict mapping split names ('train', 'test') to lists of sample dicts.
            For NER tasks:
                - 'tokens': list of token strings
                - 'labels': list of BIO-formatted labels
            For classification tasks:
                - 'text': full clinical note text
                - 'label': 0 (unlabelled by default)
                - 'doc_id': filename stem

        Raises:
            FileNotFoundError: If data_dir does not exist or has no data.
        """
        data_dir = Path(data_dir)

        if not data_dir.exists():
            raise FileNotFoundError(
                f"n2c2 data directory not found: {data_dir}\n"
                "n2c2 challenge data requires a Data Use Agreement.\n"
                "To obtain access:\n"
                "  1. Visit https://portal.dbmi.hms.harvard.edu/\n"
                "  2. Create an account and request access to the n2c2 datasets\n"
                "  3. Sign the Data Use Agreement\n"
                "  4. Download and extract the data for the desired challenge year\n"
                "  5. Pass the extracted directory to this loader"
            )

        challenge_year = str(challenge_year)

        def _parse_brat_annotations(ann_path: Path, text: str) -> list[tuple[str, int, int]]:
            """Parse a brat .ann file and return (entity_type, start, end) tuples."""
            entities = []
            with open(ann_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or not line.startswith("T"):
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    info = parts[1].split()
                    if len(info) < 3:
                        continue
                    entity_type = info[0]
                    try:
                        start = int(info[1])
                        end = int(info[-1])
                    except ValueError:
                        continue
                    entities.append((entity_type, start, end))
            return entities

        def _text_to_bio(text: str, entities: list[tuple[str, int, int]]) -> dict:
            """Convert character-level annotations to token-level BIO tags."""
            tokens = text.split()
            labels = ["O"] * len(tokens)

            if not entities:
                return {"tokens": tokens, "labels": labels}

            # Build character offset map for each token
            char_to_token: dict[int, int] = {}
            offset = 0
            for idx, token in enumerate(tokens):
                start = text.find(token, offset)
                if start == -1:
                    start = offset
                for c in range(start, start + len(token)):
                    char_to_token[c] = idx
                offset = start + len(token)

            for entity_type, ent_start, ent_end in entities:
                first_token = None
                for c in range(ent_start, ent_end):
                    if c in char_to_token:
                        tok_idx = char_to_token[c]
                        if first_token is None:
                            labels[tok_idx] = f"B-{entity_type}"
                            first_token = tok_idx
                        elif tok_idx != first_token:
                            if labels[tok_idx] == "O":
                                labels[tok_idx] = f"I-{entity_type}"

            return {"tokens": tokens, "labels": labels}

        result: dict[str, list[dict]] = {}

        # n2c2 data commonly uses train/training and test split dirs
        split_dir_names = {
            "train": ["training", "train", "training-PHI-Gold-Set1", "training-RiskFactors-Gold-Set1"],
            "test": ["test", "testing", "ground_truth", "Test-PHI-Gold", "testing-RiskFactors-Gold-Set1"],
        }

        for split, dir_candidates in split_dir_names.items():
            split_dir = None
            for candidate in dir_candidates:
                candidate_path = data_dir / candidate
                if candidate_path.is_dir():
                    split_dir = candidate_path
                    break

            if split_dir is None:
                continue

            txt_files = sorted(split_dir.glob("*.txt"))
            if not txt_files:
                continue

            ann_files_exist = any((split_dir / (tf.stem + ".ann")).exists() for tf in txt_files)
            samples: list[dict] = []

            for txt_file in txt_files:
                text = txt_file.read_text(encoding="utf-8")
                if not text.strip():
                    continue

                ann_file = split_dir / (txt_file.stem + ".ann")

                if ann_files_exist and ann_file.exists():
                    entities = _parse_brat_annotations(ann_file, text)
                    sample = _text_to_bio(text, entities)
                    samples.append(sample)
                else:
                    samples.append({
                        "text": text.strip(),
                        "label": 0,
                        "doc_id": txt_file.stem,
                    })

            if samples:
                result[split] = samples

        if not result:
            # Check if files are directly in data_dir (no split subdirectories)
            txt_files = sorted(data_dir.glob("*.txt"))
            if txt_files:
                ann_files_exist = any((data_dir / (tf.stem + ".ann")).exists() for tf in txt_files)
                samples = []
                for txt_file in txt_files:
                    text = txt_file.read_text(encoding="utf-8")
                    if not text.strip():
                        continue
                    ann_file = data_dir / (txt_file.stem + ".ann")
                    if ann_files_exist and ann_file.exists():
                        entities = _parse_brat_annotations(ann_file, text)
                        sample = _text_to_bio(text, entities)
                        samples.append(sample)
                    else:
                        samples.append({
                            "text": text.strip(),
                            "label": 0,
                            "doc_id": txt_file.stem,
                        })
                if samples:
                    result["all"] = samples

        if not result:
            raise FileNotFoundError(
                f"No .txt files found in {data_dir} or its subdirectories. "
                f"Please verify the n2c2 {challenge_year} data is properly extracted."
            )

        for split, samples in result.items():
            logger.info(f"n2c2-{challenge_year} ({split}): loaded {len(samples)} samples")

        return result

    @staticmethod
    def stratified_patient_split(
        samples: list[dict],
        patient_id_key: str = "patient_id",
        label_key: str = "label",
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """Patient-level stratified split (Step 3 of Algorithm 1).

        Ensures no patient appears in multiple splits to prevent data leakage.
        """
        import random
        from collections import defaultdict

        random.seed(seed)

        # Group samples by patient
        patient_samples: dict[str, list[dict]] = defaultdict(list)
        for sample in samples:
            pid = sample.get(patient_id_key, str(id(sample)))
            patient_samples[pid].append(sample)

        patient_ids = list(patient_samples.keys())
        random.shuffle(patient_ids)

        n = len(patient_ids)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_pids = set(patient_ids[:n_train])
        val_pids = set(patient_ids[n_train : n_train + n_val])
        test_pids = set(patient_ids[n_train + n_val :])

        train = [s for pid in train_pids for s in patient_samples[pid]]
        val = [s for pid in val_pids for s in patient_samples[pid]]
        test = [s for pid in test_pids for s in patient_samples[pid]]

        logger.info(
            f"Patient-level split: train={len(train)} ({len(train_pids)} patients), "
            f"val={len(val)} ({len(val_pids)} patients), "
            f"test={len(test)} ({len(test_pids)} patients)"
        )

        return train, val, test
