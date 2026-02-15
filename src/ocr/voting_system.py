"""Multi-engine OCR voting system for achieving 95-99% accuracy.

Implements the hybrid multi-engine voting system with human-in-the-loop
verification as described in Figure 1(c) of the paper. Production systems
employing multi-engine voting achieve 95-99% effective accuracy.
"""

from __future__ import annotations

import difflib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.ocr.base_engine import BaseOCREngine, OCRResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class VotingResult:
    """Result from multi-engine voting."""
    consensus_text: str
    confidence: float
    agreement_ratio: float
    individual_results: list[OCRResult]
    needs_human_review: bool = False
    review_reason: str = ""
    field_results: dict[str, str] = field(default_factory=dict)


class MultiEngineVoting:
    """Multi-engine OCR consensus system.

    Combines results from multiple OCR engines using voting strategies:
    - majority: Simple character-level majority voting
    - weighted_majority: Confidence-weighted voting
    - best_confidence: Use highest-confidence result
    - hybrid: Weighted voting + human review for low-confidence regions
    """

    STRATEGIES = ("majority", "weighted_majority", "best_confidence", "hybrid")

    def __init__(
        self,
        engines: list[BaseOCREngine],
        strategy: str = "weighted_majority",
        confidence_threshold: float = 0.8,
        agreement_threshold: float = 0.7,
        human_review_callback: Callable[[str, list[OCRResult]], str] | None = None,
    ):
        if not engines:
            raise ValueError("At least one OCR engine is required")
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Strategy must be one of {self.STRATEGIES}")

        self.engines = engines
        self.strategy = strategy
        self.confidence_threshold = confidence_threshold
        self.agreement_threshold = agreement_threshold
        self.human_review_callback = human_review_callback

        logger.info(
            f"MultiEngineVoting initialized with {len(engines)} engines, "
            f"strategy={strategy}"
        )

    def process(self, image: np.ndarray) -> VotingResult:
        """Process an image through all engines and produce consensus.

        Args:
            image: Input image (BGR numpy array).

        Returns:
            VotingResult with consensus text and confidence metrics.
        """
        results = []
        for engine in self.engines:
            try:
                result = engine.ocr_image(image)
                results.append(result)
                logger.info(
                    f"Engine {engine.engine_name}: "
                    f"conf={result.confidence:.3f}, "
                    f"time={result.processing_time_ms:.1f}ms"
                )
            except Exception as e:
                logger.warning(f"Engine {engine.engine_name} failed: {e}")

        if not results:
            return VotingResult(
                consensus_text="",
                confidence=0.0,
                agreement_ratio=0.0,
                individual_results=[],
                needs_human_review=True,
                review_reason="All OCR engines failed",
            )

        if len(results) == 1:
            r = results[0]
            return VotingResult(
                consensus_text=r.text,
                confidence=r.confidence,
                agreement_ratio=1.0,
                individual_results=results,
                needs_human_review=r.confidence < self.confidence_threshold,
                review_reason="Single engine, low confidence" if r.confidence < self.confidence_threshold else "",
            )

        if self.strategy == "best_confidence":
            return self._best_confidence(results)
        elif self.strategy == "majority":
            return self._majority_vote(results)
        elif self.strategy == "weighted_majority":
            return self._weighted_majority_vote(results)
        else:  # hybrid
            return self._hybrid_vote(results)

    def _best_confidence(self, results: list[OCRResult]) -> VotingResult:
        """Select result from the engine with highest confidence."""
        best = max(results, key=lambda r: r.confidence)
        agreement = self._compute_agreement(results)

        return VotingResult(
            consensus_text=best.text,
            confidence=best.confidence,
            agreement_ratio=agreement,
            individual_results=results,
            needs_human_review=best.confidence < self.confidence_threshold,
        )

    def _majority_vote(self, results: list[OCRResult]) -> VotingResult:
        """Character-level majority voting across engines."""
        texts = [r.text for r in results]
        consensus = self._char_level_majority(texts)
        agreement = self._compute_agreement(results)
        avg_conf = np.mean([r.confidence for r in results])

        return VotingResult(
            consensus_text=consensus,
            confidence=float(avg_conf),
            agreement_ratio=agreement,
            individual_results=results,
            needs_human_review=agreement < self.agreement_threshold,
        )

    def _weighted_majority_vote(self, results: list[OCRResult]) -> VotingResult:
        """Confidence-weighted character-level voting."""
        texts = [r.text for r in results]
        weights = [r.confidence for r in results]

        # Fall back to equal weights when all confidences are zero
        total_weight = sum(weights)
        if total_weight == 0:
            weights = [1.0] * len(weights)

        consensus = self._weighted_char_majority(texts, weights)
        agreement = self._compute_agreement(results)

        confidences = [r.confidence for r in results]
        if sum(confidences) == 0:
            weighted_conf = 0.0
        else:
            weighted_conf = float(np.average(confidences, weights=confidences))

        return VotingResult(
            consensus_text=consensus,
            confidence=weighted_conf,
            agreement_ratio=agreement,
            individual_results=results,
            needs_human_review=agreement < self.agreement_threshold,
        )

    def _hybrid_vote(self, results: list[OCRResult]) -> VotingResult:
        """Weighted voting with human review for low-confidence regions."""
        voting_result = self._weighted_majority_vote(results)

        if voting_result.agreement_ratio < self.agreement_threshold:
            voting_result.needs_human_review = True
            voting_result.review_reason = (
                f"Low agreement ({voting_result.agreement_ratio:.2f}) "
                f"across {len(results)} engines"
            )

            if self.human_review_callback is not None:
                reviewed_text = self.human_review_callback(
                    voting_result.consensus_text, results
                )
                voting_result.consensus_text = reviewed_text
                voting_result.needs_human_review = False
                voting_result.confidence = 1.0  # Human-verified

        return voting_result

    def _char_level_majority(self, texts: list[str]) -> str:
        """Perform character-level majority voting using alignment."""
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]

        # Use the longest text as reference
        reference = max(texts, key=len)
        aligned_texts = [self._align_to_reference(reference, t) for t in texts]

        result = []
        for i in range(len(reference)):
            chars = [t[i] if i < len(t) else "" for t in aligned_texts]
            chars = [c for c in chars if c]
            if chars:
                counter = Counter(chars)
                result.append(counter.most_common(1)[0][0])

        return "".join(result)

    def _weighted_char_majority(
        self, texts: list[str], weights: list[float]
    ) -> str:
        """Confidence-weighted character-level voting."""
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]

        reference = max(texts, key=len)
        aligned = [self._align_to_reference(reference, t) for t in texts]

        result = []
        for i in range(len(reference)):
            char_weights: dict[str, float] = {}
            for t, w in zip(aligned, weights):
                c = t[i] if i < len(t) else ""
                if c:
                    char_weights[c] = char_weights.get(c, 0) + w
            if char_weights:
                best_char = max(char_weights, key=char_weights.get)
                result.append(best_char)

        return "".join(result)

    @staticmethod
    def _align_to_reference(reference: str, text: str) -> str:
        """Align text to reference using sequence matching."""
        matcher = difflib.SequenceMatcher(None, reference, text)
        aligned = list(reference)

        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == "equal":
                continue
            elif op == "replace":
                for k, idx in enumerate(range(i1, i2)):
                    if j1 + k < j2:
                        aligned[idx] = text[j1 + k]

        return "".join(aligned)

    @staticmethod
    def _compute_agreement(results: list[OCRResult]) -> float:
        """Compute pairwise text similarity ratio across all engine results."""
        if len(results) <= 1:
            return 1.0

        similarities = []
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                ratio = difflib.SequenceMatcher(
                    None, results[i].text, results[j].text
                ).ratio()
                similarities.append(ratio)

        return float(np.mean(similarities))

    def process_fields(
        self, image: np.ndarray, field_regions: dict[str, tuple[int, int, int, int]]
    ) -> dict[str, VotingResult]:
        """Process specific field regions with multi-engine voting.

        Each field is cropped and processed independently, allowing
        per-field confidence assessment and human review.
        """
        field_results = {}
        for field_name, (x1, y1, x2, y2) in field_regions.items():
            cropped = image[y1:y2, x1:x2]
            field_results[field_name] = self.process(cropped)
        return field_results
