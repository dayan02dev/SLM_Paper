#!/usr/bin/env python3
"""Run OCR pipeline on medical document images.

Supports three architectures from Figure 1:
  (a) OCR-then-NER pipeline
  (b) Vision-language model
  (c) Hybrid multi-engine voting

Usage:
    python scripts/run_ocr_pipeline.py --image doc.png --pipeline ocr_then_ner
    python scripts/run_ocr_pipeline.py --image doc.png --pipeline hybrid
    python scripts/run_ocr_pipeline.py --image_dir scans/ --pipeline hybrid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.preprocessing.image_preprocessor import ImagePreprocessor

logger = get_logger("ocr_pipeline")


def create_ocr_engine(engine_name: str):
    """Create an OCR engine by name."""
    if engine_name == "paddleocr":
        from src.ocr.paddle_ocr_engine import PaddleOCREngine
        return PaddleOCREngine()
    elif engine_name == "tesseract":
        from src.ocr.tesseract_engine import TesseractEngine
        return TesseractEngine()
    elif engine_name.startswith("trocr"):
        from src.ocr.trocr_engine import TrOCREngine
        variant = engine_name.split("-", 1)[1] if "-" in engine_name else "printed_base"
        return TrOCREngine(model_variant=variant)
    else:
        raise ValueError(f"Unknown OCR engine: {engine_name}")


def run_ocr_then_ner(image_path: str, config, ner_model=None):
    """Run Pipeline (a): OCR-then-NER."""
    from src.pipelines.ocr_then_ner import OCRThenNERPipeline

    engine = create_ocr_engine(config.ocr.engines[0])
    preprocessor = ImagePreprocessor(**config.ocr.preprocessing)
    pipeline = OCRThenNERPipeline(
        ocr_engine=engine,
        ner_model=ner_model,
        preprocessor=preprocessor,
    )
    return pipeline.process_file(image_path)


def run_hybrid(image_path: str, config, ner_model=None):
    """Run Pipeline (c): Hybrid multi-engine voting."""
    from src.pipelines.hybrid_pipeline import HybridPipeline

    engines = [create_ocr_engine(name) for name in config.ocr.engines]
    preprocessor = ImagePreprocessor(**config.ocr.preprocessing)
    pipeline = HybridPipeline(
        engines=engines,
        ner_model=ner_model,
        preprocessor=preprocessor,
        voting_strategy=config.ocr.voting_strategy,
        confidence_threshold=config.ocr.confidence_threshold,
    )
    return pipeline.process_file(image_path)


def main():
    parser = argparse.ArgumentParser(description="Run Medical OCR Pipeline")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--image_dir", type=str, help="Directory of images")
    parser.add_argument("--pipeline", type=str, default="ocr_then_ner",
                        choices=["ocr_then_ner", "hybrid"],
                        help="Pipeline architecture (Figure 1)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ner_model", type=str, default=None,
                        help="Path to fine-tuned NER model")
    parser.add_argument("--output", type=str, default="outputs/results/ocr_results.json")
    args = parser.parse_args()

    config = load_config(args.config)

    # Collect image paths
    if args.image:
        image_paths = [Path(args.image)]
    elif args.image_dir:
        image_dir = Path(args.image_dir)
        image_paths = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))
    else:
        parser.error("Provide --image or --image_dir")
        return

    logger.info(f"Processing {len(image_paths)} images with {args.pipeline} pipeline")

    # Load NER model if specified
    ner_model = None
    if args.ner_model:
        from src.models.medical_ner import MedicalNERModel
        ner_model = MedicalNERModel(model_name=args.ner_model)
        logger.info(f"Loaded NER model: {args.ner_model}")

    # Process images
    all_results = []
    for path in image_paths:
        logger.info(f"Processing: {path}")
        try:
            if args.pipeline == "ocr_then_ner":
                result = run_ocr_then_ner(str(path), config, ner_model)
            else:
                result = run_hybrid(str(path), config, ner_model)

            result_dict = {
                "file": str(path),
                "text": getattr(result, "corrected_text", getattr(result, "consensus_text", "")),
                "confidence": getattr(result, "ocr_confidence", getattr(result, "overall_confidence", 0)),
                "entities": getattr(result, "extracted_entities", []),
                "processing_time_ms": result.processing_time_ms,
            }
            all_results.append(result_dict)
            logger.info(f"  Confidence: {result_dict['confidence']:.3f}, "
                       f"  Time: {result_dict['processing_time_ms']:.1f}ms")
        except Exception as e:
            logger.error(f"  Failed: {e}")
            all_results.append({"file": str(path), "error": str(e)})

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
