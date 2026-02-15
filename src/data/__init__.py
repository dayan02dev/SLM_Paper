"""Dataset loaders and data utilities for medical NLP."""

def __getattr__(name):
    if name == "MedicalDatasetLoader":
        from src.data.dataset_loader import MedicalDatasetLoader
        return MedicalDatasetLoader
    elif name == "NERDataset":
        from src.data.dataset_loader import NERDataset
        return NERDataset
    elif name == "ClassificationDataset":
        from src.data.dataset_loader import ClassificationDataset
        return ClassificationDataset
    elif name == "MedicalDataAugmenter":
        from src.data.data_augmentation import MedicalDataAugmenter
        return MedicalDataAugmenter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "MedicalDatasetLoader", "NERDataset", "ClassificationDataset",
    "MedicalDataAugmenter",
]
