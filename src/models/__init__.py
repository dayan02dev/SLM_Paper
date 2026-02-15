"""Medical SLM models: PubMedBERT, ClinicalBERT, BioGPT fine-tuning + GPT-4 baseline."""

def __getattr__(name):
    if name == "MedicalNERModel":
        from src.models.medical_ner import MedicalNERModel
        return MedicalNERModel
    elif name == "CRFLayer":
        from src.models.medical_ner import CRFLayer
        return CRFLayer
    elif name == "MedicalClassifier":
        from src.models.medical_classifier import MedicalClassifier
        return MedicalClassifier
    elif name == "MedicalTrainer":
        from src.models.trainer import MedicalTrainer
        return MedicalTrainer
    elif name == "GPT4ZeroShotNER":
        from src.models.gpt4_baseline import GPT4ZeroShotNER
        return GPT4ZeroShotNER
    elif name == "create_model":
        from src.models.model_factory import create_model
        return create_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "MedicalNERModel", "CRFLayer", "MedicalClassifier",
    "MedicalTrainer", "GPT4ZeroShotNER", "create_model",
]
