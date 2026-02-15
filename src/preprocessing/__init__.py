"""Data preprocessing: image enhancement, text deidentification, tokenization."""

# Lazy imports to avoid hard dependency on cv2 at import time
def __getattr__(name):
    if name == "ImagePreprocessor":
        from src.preprocessing.image_preprocessor import ImagePreprocessor
        return ImagePreprocessor
    elif name == "TextDeidentifier":
        from src.preprocessing.text_deidentifier import TextDeidentifier
        return TextDeidentifier
    elif name == "MedicalTokenizer":
        from src.preprocessing.medical_tokenizer import MedicalTokenizer
        return MedicalTokenizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["ImagePreprocessor", "TextDeidentifier", "MedicalTokenizer"]
