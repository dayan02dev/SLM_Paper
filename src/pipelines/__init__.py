"""End-to-end pipeline architectures for medical document processing."""

def __getattr__(name):
    if name == "OCRThenNERPipeline":
        from src.pipelines.ocr_then_ner import OCRThenNERPipeline
        return OCRThenNERPipeline
    elif name == "VisionLanguagePipeline":
        from src.pipelines.vision_language import VisionLanguagePipeline
        return VisionLanguagePipeline
    elif name == "HybridPipeline":
        from src.pipelines.hybrid_pipeline import HybridPipeline
        return HybridPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["OCRThenNERPipeline", "VisionLanguagePipeline", "HybridPipeline"]
