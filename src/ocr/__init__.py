"""OCR engines and multi-engine voting for medical document processing."""

def __getattr__(name):
    if name == "BaseOCREngine":
        from src.ocr.base_engine import BaseOCREngine
        return BaseOCREngine
    elif name == "OCRResult":
        from src.ocr.base_engine import OCRResult
        return OCRResult
    elif name == "PaddleOCREngine":
        from src.ocr.paddle_ocr_engine import PaddleOCREngine
        return PaddleOCREngine
    elif name == "TrOCREngine":
        from src.ocr.trocr_engine import TrOCREngine
        return TrOCREngine
    elif name == "TesseractEngine":
        from src.ocr.tesseract_engine import TesseractEngine
        return TesseractEngine
    elif name == "GoogleDocumentAIEngine":
        from src.ocr.google_document_ai_engine import GoogleDocumentAIEngine
        return GoogleDocumentAIEngine
    elif name == "MultiEngineVoting":
        from src.ocr.voting_system import MultiEngineVoting
        return MultiEngineVoting
    elif name == "VotingResult":
        from src.ocr.voting_system import VotingResult
        return VotingResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BaseOCREngine", "OCRResult", "PaddleOCREngine", "TrOCREngine",
    "TesseractEngine", "GoogleDocumentAIEngine", "MultiEngineVoting",
    "VotingResult",
]
