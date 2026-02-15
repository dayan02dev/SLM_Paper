"""Pipeline Architecture (c): Hybrid multi-engine voting with human-in-the-loop.

From Figure 1(c): Image → Multiple OCR Engines → Voting → Confidence Check
→ (Low confidence → Human Review) → NER → Output
Achieves 99%+ accuracy with strategic human verification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable
from pathlib import Path

import numpy as np

from src.ocr.base_engine import BaseOCREngine
from src.ocr.voting_system import MultiEngineVoting, VotingResult
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.pipelines.ocr_then_ner import OCRThenNERPipeline, PipelineResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class HybridResult:
    """Output from hybrid pipeline with voting and human review."""
    extracted_entities: list[dict[str, Any]]
    consensus_text: str
    corrected_text: str
    agreement_ratio: float
    overall_confidence: float
    human_reviewed: bool
    individual_ocr_results: list[dict[str, Any]]
    processing_time_ms: float
    pipeline_type: str = "hybrid"
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridPipeline:
    """Hybrid multi-engine pipeline with human-in-the-loop verification.

    Combines multiple OCR engines using weighted voting and routes
    low-confidence results for human review. Achieves 99%+ accuracy.

    Architecture:
    1. Image preprocessing
    2. Run all OCR engines in parallel
    3. Multi-engine voting (weighted majority)
    4. Confidence assessment
    5. If low confidence → flag for human review
    6. Error correction
    7. NER extraction
    """

    def __init__(
        self,
        engines: list[BaseOCREngine],
        ner_model: Any = None,
        preprocessor: ImagePreprocessor | None = None,
        voting_strategy: str = "weighted_majority",
        confidence_threshold: float = 0.8,
        agreement_threshold: float = 0.7,
        human_review_callback: Callable[[str, list], str] | None = None,
        enable_error_correction: bool = True,
    ):
        self.engines = engines
        self.ner_model = ner_model
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.confidence_threshold = confidence_threshold
        self.enable_error_correction = enable_error_correction

        self.voting_system = MultiEngineVoting(
            engines=engines,
            strategy=voting_strategy,
            confidence_threshold=confidence_threshold,
            agreement_threshold=agreement_threshold,
            human_review_callback=human_review_callback,
        )

        # Create an OCR-then-NER sub-pipeline for error correction
        self._correction_pipeline = OCRThenNERPipeline(
            ocr_engine=engines[0],  # Placeholder, not used for OCR
            ner_model=ner_model,
            preprocessor=preprocessor,
            enable_error_correction=enable_error_correction,
        )

    def process(
        self,
        image: np.ndarray,
        source_dpi: int | None = None,
    ) -> HybridResult:
        """Run the full hybrid pipeline.

        Args:
            image: Input image (BGR numpy array).
            source_dpi: Original DPI for preprocessing.

        Returns:
            HybridResult with consensus text, entities, and quality metrics.
        """
        start_time = time.time()

        # Stage 1: Preprocess
        preprocessed = self.preprocessor.process(image, source_dpi=source_dpi)

        # Stage 2-4: Multi-engine voting
        voting_result = self.voting_system.process(preprocessed.image)

        # Stage 5: Error correction on consensus text
        if self.enable_error_correction:
            corrected_text = self._correction_pipeline.correct_ocr_errors(
                voting_result.consensus_text
            )
        else:
            corrected_text = voting_result.consensus_text

        # Stage 6: NER extraction
        entities = []
        if self.ner_model is not None and corrected_text:
            try:
                predictions = self.ner_model.predict([corrected_text])
                if predictions:
                    entities = predictions[0]
            except Exception as e:
                logger.warning(f"NER extraction failed: {e}")

        elapsed_ms = (time.time() - start_time) * 1000

        individual_results = [
            {
                "engine": r.engine_name,
                "text": r.text,
                "confidence": r.confidence,
                "processing_time_ms": r.processing_time_ms,
            }
            for r in voting_result.individual_results
        ]

        return HybridResult(
            extracted_entities=entities,
            consensus_text=voting_result.consensus_text,
            corrected_text=corrected_text,
            agreement_ratio=voting_result.agreement_ratio,
            overall_confidence=voting_result.confidence,
            human_reviewed=not voting_result.needs_human_review
            and voting_result.confidence >= self.confidence_threshold,
            individual_ocr_results=individual_results,
            processing_time_ms=elapsed_ms,
            metadata={
                "voting_strategy": self.voting_system.strategy,
                "num_engines": len(self.engines),
                "needs_human_review": voting_result.needs_human_review,
                "review_reason": voting_result.review_reason,
                "preprocessing_steps": preprocessed.steps_applied,
            },
        )

    def process_file(
        self, image_path: str | Path, **kwargs
    ) -> HybridResult:
        """Process an image file through the hybrid pipeline."""
        import cv2
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read: {image_path}")
        return self.process(image, **kwargs)

    def process_batch(
        self,
        images: list[np.ndarray],
        source_dpis: list[int | None] | None = None,
    ) -> list[HybridResult]:
        """Process multiple images through the hybrid pipeline."""
        if source_dpis is None:
            source_dpis = [None] * len(images)

        results = []
        for image, dpi in zip(images, source_dpis):
            result = self.process(image, source_dpi=dpi)
            results.append(result)

        # Log batch statistics
        avg_confidence = np.mean([r.overall_confidence for r in results])
        avg_agreement = np.mean([r.agreement_ratio for r in results])
        needs_review = sum(1 for r in results if not r.human_reviewed)

        logger.info(
            f"Batch processed: {len(results)} images, "
            f"avg_conf={avg_confidence:.3f}, "
            f"avg_agreement={avg_agreement:.3f}, "
            f"needs_review={needs_review}/{len(results)}"
        )

        return results

    def get_quality_report(self, results: list[HybridResult]) -> dict[str, Any]:
        """Generate a quality report for a batch of processed documents."""
        if not results:
            return {"error": "No results to report on"}

        confidences = [r.overall_confidence for r in results]
        agreements = [r.agreement_ratio for r in results]
        review_count = sum(1 for r in results if not r.human_reviewed)

        return {
            "total_documents": len(results),
            "average_confidence": float(np.mean(confidences)),
            "min_confidence": float(np.min(confidences)),
            "max_confidence": float(np.max(confidences)),
            "average_agreement": float(np.mean(agreements)),
            "documents_needing_review": review_count,
            "review_rate": review_count / len(results),
            "average_processing_time_ms": float(
                np.mean([r.processing_time_ms for r in results])
            ),
            "total_entities_extracted": sum(
                len(r.extracted_entities) for r in results
            ),
        }
