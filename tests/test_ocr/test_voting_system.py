"""Tests for multi-engine OCR voting system."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from src.ocr.base_engine import BaseOCREngine, OCRResult
from src.ocr.voting_system import MultiEngineVoting, VotingResult


class MockOCREngine(BaseOCREngine):
    """Mock OCR engine for testing."""

    def __init__(self, name: str, text: str, confidence: float):
        self._name = name
        self._text = text
        self._confidence = confidence

    @property
    def engine_name(self) -> str:
        return self._name

    def ocr_image(self, image: np.ndarray) -> OCRResult:
        return OCRResult(
            text=self._text,
            confidence=self._confidence,
            engine_name=self._name,
            processing_time_ms=50.0,
        )


class MockFailingEngine(BaseOCREngine):
    """Mock engine that always fails."""

    @property
    def engine_name(self) -> str:
        return "failing_engine"

    def ocr_image(self, image: np.ndarray) -> OCRResult:
        raise RuntimeError("Engine failed")


class TestMultiEngineVoting:
    """Test multi-engine OCR voting system."""

    def _create_image(self) -> np.ndarray:
        return np.ones((100, 100, 3), dtype=np.uint8) * 255

    # --- Initialization ---

    def test_init_requires_engines(self):
        """Should require at least one engine."""
        with pytest.raises(ValueError, match="At least one"):
            MultiEngineVoting(engines=[])

    def test_init_invalid_strategy(self):
        """Should reject invalid voting strategy."""
        engine = MockOCREngine("test", "hello", 0.9)
        with pytest.raises(ValueError, match="Strategy must be"):
            MultiEngineVoting(engines=[engine], strategy="invalid")

    def test_supported_strategies(self):
        """All 4 strategies should be valid."""
        engine = MockOCREngine("test", "hello", 0.9)
        for strategy in ("majority", "weighted_majority", "best_confidence", "hybrid"):
            voting = MultiEngineVoting(engines=[engine], strategy=strategy)
            assert voting.strategy == strategy

    # --- Single Engine ---

    def test_single_engine(self):
        """Single engine should return its result directly."""
        engine = MockOCREngine("paddle", "Metformin 500 mg", 0.95)
        voting = MultiEngineVoting(engines=[engine])
        result = voting.process(self._create_image())
        assert result.consensus_text == "Metformin 500 mg"
        assert result.confidence == 0.95
        assert result.agreement_ratio == 1.0

    # --- Best Confidence ---

    def test_best_confidence_selects_highest(self):
        """best_confidence should select highest-confidence engine."""
        engines = [
            MockOCREngine("engine1", "text one", 0.7),
            MockOCREngine("engine2", "text two", 0.95),
            MockOCREngine("engine3", "text three", 0.8),
        ]
        voting = MultiEngineVoting(engines=engines, strategy="best_confidence")
        result = voting.process(self._create_image())
        assert result.consensus_text == "text two"
        assert result.confidence == 0.95

    # --- Majority Voting ---

    def test_majority_vote_agreement(self):
        """Majority vote with agreeing engines."""
        engines = [
            MockOCREngine("e1", "Metformin 500 mg", 0.9),
            MockOCREngine("e2", "Metformin 500 mg", 0.85),
            MockOCREngine("e3", "Metformin 500 mg", 0.88),
        ]
        voting = MultiEngineVoting(engines=engines, strategy="majority")
        result = voting.process(self._create_image())
        assert result.consensus_text == "Metformin 500 mg"
        assert result.agreement_ratio == 1.0

    def test_majority_vote_disagreement(self):
        """Majority vote with disagreeing engines."""
        engines = [
            MockOCREngine("e1", "Metformin 500 mg", 0.9),
            MockOCREngine("e2", "Metforrnin 5O0 rng", 0.6),
            MockOCREngine("e3", "Metformin 500 mg", 0.85),
        ]
        voting = MultiEngineVoting(engines=engines, strategy="majority")
        result = voting.process(self._create_image())
        assert result.agreement_ratio < 1.0

    # --- Weighted Majority ---

    def test_weighted_majority_favors_confident(self):
        """Weighted voting should favor higher-confidence engines."""
        engines = [
            MockOCREngine("e1", "correct text", 0.95),
            MockOCREngine("e2", "wrong text", 0.3),
        ]
        voting = MultiEngineVoting(engines=engines, strategy="weighted_majority")
        result = voting.process(self._create_image())
        # The consensus should be closer to the high-confidence result
        assert result.confidence > 0.5

    # --- Hybrid with Human Review ---

    def test_hybrid_flags_low_agreement(self):
        """Hybrid should flag for human review when agreement is low."""
        engines = [
            MockOCREngine("e1", "text A", 0.9),
            MockOCREngine("e2", "completely different", 0.85),
        ]
        voting = MultiEngineVoting(
            engines=engines,
            strategy="hybrid",
            agreement_threshold=0.9,
        )
        result = voting.process(self._create_image())
        assert result.needs_human_review is True

    def test_hybrid_does_not_flag_high_agreement(self):
        """Hybrid should not flag when agreement is high."""
        engines = [
            MockOCREngine("e1", "same text", 0.9),
            MockOCREngine("e2", "same text", 0.85),
        ]
        voting = MultiEngineVoting(
            engines=engines,
            strategy="hybrid",
            agreement_threshold=0.7,
        )
        result = voting.process(self._create_image())
        assert result.needs_human_review is False

    def test_hybrid_calls_human_review(self):
        """Hybrid should call human review callback when flagged."""
        callback = MagicMock(return_value="corrected by human")
        engines = [
            MockOCREngine("e1", "text A", 0.9),
            MockOCREngine("e2", "text B", 0.85),
        ]
        voting = MultiEngineVoting(
            engines=engines,
            strategy="hybrid",
            agreement_threshold=0.99,
            human_review_callback=callback,
        )
        result = voting.process(self._create_image())
        callback.assert_called_once()
        assert result.consensus_text == "corrected by human"
        assert result.confidence == 1.0  # Human-verified

    # --- Engine Failures ---

    def test_single_engine_failure(self):
        """Should handle single engine failure gracefully."""
        engines = [
            MockOCREngine("e1", "good text", 0.9),
            MockFailingEngine(),
        ]
        voting = MultiEngineVoting(engines=engines)
        result = voting.process(self._create_image())
        assert result.consensus_text == "good text"
        assert len(result.individual_results) == 1

    def test_all_engines_fail(self):
        """Should return empty result when all engines fail."""
        engines = [MockFailingEngine(), MockFailingEngine()]
        voting = MultiEngineVoting(engines=engines)
        result = voting.process(self._create_image())
        assert result.consensus_text == ""
        assert result.confidence == 0.0
        assert result.needs_human_review is True

    # --- Field Processing ---

    def test_process_fields(self):
        """Should process individual field regions."""
        engines = [MockOCREngine("e1", "field value", 0.9)]
        voting = MultiEngineVoting(engines=engines)
        image = self._create_image()

        fields = {"name": (0, 0, 50, 50), "date": (50, 0, 100, 50)}
        results = voting.process_fields(image, fields)
        assert "name" in results
        assert "date" in results

    # --- Edge Cases ---

    def test_empty_ocr_results(self):
        """Should handle engines returning empty text."""
        engines = [
            MockOCREngine("e1", "", 0.0),
            MockOCREngine("e2", "", 0.0),
        ]
        voting = MultiEngineVoting(engines=engines)
        result = voting.process(self._create_image())
        assert result.consensus_text == ""

    def test_very_long_text(self):
        """Should handle very long OCR text."""
        long_text = "word " * 10000
        engines = [
            MockOCREngine("e1", long_text, 0.9),
            MockOCREngine("e2", long_text, 0.85),
        ]
        voting = MultiEngineVoting(engines=engines, strategy="best_confidence")
        result = voting.process(self._create_image())
        assert len(result.consensus_text) > 0
