"""Base class for OCR engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class OCRResult:
    """Structured OCR output from any engine."""
    text: str
    confidence: float
    boxes: list[dict[str, Any]] = field(default_factory=list)
    engine_name: str = ""
    processing_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def words(self) -> list[str]:
        return self.text.split()

    @property
    def lines(self) -> list[str]:
        return [line.strip() for line in self.text.split("\n") if line.strip()]


@dataclass
class BoundingBox:
    """Bounding box for detected text region."""
    x1: int
    y1: int
    x2: int
    y2: int
    text: str
    confidence: float

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1, "y1": self.y1,
            "x2": self.x2, "y2": self.y2,
            "text": self.text, "confidence": self.confidence,
        }


class BaseOCREngine(ABC):
    """Abstract base class for OCR engines.

    All engines must implement `ocr_image` which takes a numpy image
    and returns an OCRResult.
    """

    @abstractmethod
    def ocr_image(self, image: np.ndarray) -> OCRResult:
        """Run OCR on a numpy image array (BGR or grayscale).

        Args:
            image: Input image as numpy array.

        Returns:
            OCRResult with extracted text, confidence, and bounding boxes.
        """
        ...

    def ocr_file(self, image_path: str | Path) -> OCRResult:
        """Run OCR on an image file."""
        import cv2
        image_path = str(image_path)
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.ocr_image(image)

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Name identifier for this engine."""
        ...
