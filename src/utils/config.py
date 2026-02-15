"""Configuration loading and validation utilities."""

from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    num_labels: int = 9
    max_seq_length: int = 256
    dropout: float = 0.1
    task_type: str = "ner"  # "ner", "classification", "qa"


@dataclass
class TrainingConfig:
    learning_rate: float = 2e-5
    batch_size: int = 16
    epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    optimizer: str = "adam"
    adam_betas: tuple = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    fp16: bool = True
    seed: int = 42
    early_stopping_patience: int = 3
    early_stopping_metric: str = "f1"
    gradient_accumulation_steps: int = 1


@dataclass
class OCRConfig:
    engines: list[str] = field(default_factory=lambda: ["paddleocr", "trocr", "tesseract"])
    voting_strategy: str = "weighted_majority"
    confidence_threshold: float = 0.8
    preprocessing: dict = field(default_factory=lambda: {
        "dpi": 300,
        "binarization": "otsu",
        "denoise": True,
        "deskew": True,
        "clahe": True,
        "denoise_h": 10,
        "denoise_template_window": 7,
        "clahe_clip_limit": 2.0,
        "clahe_tile_grid_size": (8, 8),
        "deskew_angle_threshold": 2.0,
    })


@dataclass
class EvaluationConfig:
    metrics: list[str] = field(default_factory=lambda: [
        "f1", "precision", "recall", "mcc", "auprc", "auroc",
        "sensitivity", "specificity", "brier_score",
    ])
    clinical_thresholds: dict = field(default_factory=lambda: {
        "diagnosis_sensitivity": 0.95,
        "diagnosis_specificity": 0.95,
        "screening_sensitivity": 0.98,
        "ocr_exact_match": 0.95,
        "ocr_cer_printed": 0.05,
        "ocr_cer_handwritten": 0.20,
        "mcc_threshold": 0.7,
        "brier_threshold": 0.15,
    })


@dataclass
class DeidentificationConfig:
    method: str = "hybrid"  # "rule_based", "ner", "hybrid"
    phi_types: list[str] = field(default_factory=lambda: [
        "NAME", "DATE", "PHONE", "FAX", "EMAIL", "SSN", "MRN",
        "ACCOUNT", "LICENSE", "VEHICLE", "DEVICE", "URL", "IP",
        "BIOMETRIC", "PHOTO", "AGE", "LOCATION", "ZIP",
    ])
    replacement_strategy: str = "token"  # "token", "synthetic", "redact"


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    deidentification: DeidentificationConfig = field(default_factory=DeidentificationConfig)
    output_dir: str = "outputs"
    data_dir: str = "data"
    device: str = "auto"


def load_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load configuration from YAML file or return defaults."""
    if config_path is None:
        return PipelineConfig()

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    config = PipelineConfig()
    if "model" in raw:
        config.model = ModelConfig(**raw["model"])
    if "training" in raw:
        config.training = TrainingConfig(**raw["training"])
    if "ocr" in raw:
        config.ocr = OCRConfig(**raw["ocr"])
    if "evaluation" in raw:
        config.evaluation = EvaluationConfig(**raw["evaluation"])
    if "deidentification" in raw:
        config.deidentification = DeidentificationConfig(**raw["deidentification"])
    for key in ("output_dir", "data_dir", "device"):
        if key in raw:
            setattr(config, key, raw[key])

    return config


def config_to_dict(config: PipelineConfig) -> dict[str, Any]:
    """Convert config dataclass to dictionary for serialization."""
    from dataclasses import asdict
    return asdict(config)
