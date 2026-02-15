"""Factory for creating medical SLM models based on task type."""

from __future__ import annotations

from src.models.medical_ner import MedicalNERModel, MEDICAL_NER_LABELS, CLINICAL_NER_LABELS
from src.models.medical_classifier import MedicalClassifier
from src.utils.config import ModelConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_model(config: ModelConfig, **kwargs):
    """Create a medical SLM model based on the task type.

    Args:
        config: ModelConfig with task_type, model name, and parameters.
        **kwargs: Additional keyword arguments passed to the model constructor.

    Returns:
        Instantiated model (MedicalNERModel, MedicalClassifier, or
        GPT4ZeroShotNER).

    Supported task types:
        - ``"ner"``            -- Standard medical NER (BERT-family models).
        - ``"clinical_ner"``   -- Extended clinical NER label set.
        - ``"biogpt_ner"``     -- BioGPT (347M) causal-LM NER (Table 3).
        - ``"gpt4_zero_shot"`` -- GPT-4 zero-shot baseline (Table 3 & 4).
        - ``"classification"`` -- Single-label text classification.
        - ``"icd10"``          -- Multi-label ICD-10 coding.
    """
    task_type = config.task_type.lower()

    if task_type == "ner":
        labels = kwargs.pop("labels", None)
        if labels is None:
            labels = MEDICAL_NER_LABELS
        return MedicalNERModel(
            model_name=config.name,
            labels=labels,
            dropout=config.dropout,
            **kwargs,
        )
    elif task_type == "clinical_ner":
        labels = kwargs.pop("labels", None)
        if labels is None:
            labels = CLINICAL_NER_LABELS
        return MedicalNERModel(
            model_name=config.name,
            labels=labels,
            dropout=config.dropout,
            **kwargs,
        )
    elif task_type == "biogpt_ner":
        # BioGPT (causal LM) NER -- forces the "biogpt" model identifier
        labels = kwargs.pop("labels", None)
        if labels is None:
            labels = MEDICAL_NER_LABELS
        model_name = config.name if "biogpt" in config.name.lower() else "biogpt"
        logger.info(f"Creating BioGPT NER model (model_name={model_name})")
        return MedicalNERModel(
            model_name=model_name,
            labels=labels,
            dropout=config.dropout,
            **kwargs,
        )
    elif task_type == "gpt4_zero_shot":
        # GPT-4 zero-shot baseline (requires openai package + API key)
        from src.models.gpt4_baseline import GPT4ZeroShotNER

        api_key = kwargs.pop("api_key", None)
        gpt4_model = kwargs.pop("gpt4_model", "gpt-4-turbo")
        logger.info(f"Creating GPT-4 zero-shot baseline (model={gpt4_model})")
        return GPT4ZeroShotNER(
            api_key=api_key,
            model=gpt4_model,
            **kwargs,
        )
    elif task_type in ("classification", "icd10"):
        return MedicalClassifier(
            model_name=config.name,
            num_labels=config.num_labels,
            dropout=config.dropout,
            multi_label=(task_type == "icd10"),
            **kwargs,
        )
    else:
        raise ValueError(
            f"Unknown task type: {task_type}. "
            f"Supported: ner, clinical_ner, biogpt_ner, gpt4_zero_shot, "
            f"classification, icd10"
        )
