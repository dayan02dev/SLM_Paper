"""Evaluation metrics and clinical validation frameworks."""

def __getattr__(name):
    if name == "MedicalMetrics":
        from src.evaluation.metrics import MedicalMetrics
        return MedicalMetrics
    elif name == "ClinicalValidator":
        from src.evaluation.clinical_validator import ClinicalValidator
        return ClinicalValidator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["MedicalMetrics", "ClinicalValidator"]
