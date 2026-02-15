"""Tesseract OCR engine wrapper for legacy medical document processing.

Tesseract 4.0 achieves 74-82% field accuracy with 8-12% CER,
suitable for legacy systems as described in the paper (Table 5).
"""

from __future__ import annotations

import time
import numpy as np
from typing import Any

from src.ocr.base_engine import BaseOCREngine, OCRResult, BoundingBox
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TesseractEngine(BaseOCREngine):
    """Tesseract OCR wrapper for medical document processing.

    Provides a baseline comparison and is useful for legacy systems.
    Lower accuracy than PaddleOCR/TrOCR but widely available.
    """

    def __init__(
        self,
        lang: str = "eng",
        config: str = "--oem 3 --psm 6",
        tesseract_cmd: str | None = None,
    ):
        try:
            import pytesseract
        except ImportError:
            raise ImportError(
                "pytesseract required. Install: pip install pytesseract"
            )

        self._pytesseract = pytesseract

        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        self._lang = lang
        self._config = config
        logger.info(f"Tesseract engine initialized (lang={lang})")

    @property
    def engine_name(self) -> str:
        return "tesseract"

    def ocr_image(self, image: np.ndarray) -> OCRResult:
        """Run Tesseract OCR on an image."""
        import cv2
        start_time = time.time()

        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # Get text
        text = self._pytesseract.image_to_string(
            image_rgb, lang=self._lang, config=self._config
        )

        # Get detailed data with bounding boxes and confidence
        data = self._pytesseract.image_to_data(
            image_rgb, lang=self._lang, config=self._config,
            output_type=self._pytesseract.Output.DICT,
        )

        boxes = []
        confidences = []

        for i in range(len(data["text"])):
            word = data["text"][i].strip()
            conf = int(data["conf"][i])
            if word and conf > 0:
                box = BoundingBox(
                    x1=data["left"][i],
                    y1=data["top"][i],
                    x2=data["left"][i] + data["width"][i],
                    y2=data["top"][i] + data["height"][i],
                    text=word,
                    confidence=conf / 100.0,
                )
                boxes.append(box)
                confidences.append(conf / 100.0)

        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        elapsed_ms = (time.time() - start_time) * 1000

        return OCRResult(
            text=text.strip(),
            confidence=avg_confidence,
            boxes=[b.to_dict() for b in boxes],
            engine_name=self.engine_name,
            processing_time_ms=elapsed_ms,
            metadata={"num_words": len(boxes)},
        )

    def ocr_with_layout(self, image: np.ndarray) -> dict[str, Any]:
        """Extract text with layout analysis preserving spatial structure.

        Useful for medical forms with labeled fields.
        """
        import cv2

        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        data = self._pytesseract.image_to_data(
            image_rgb, lang=self._lang, config=self._config,
            output_type=self._pytesseract.Output.DICT,
        )

        # Group by blocks and paragraphs
        blocks: dict[int, dict[int, list[str]]] = {}
        for i in range(len(data["text"])):
            word = data["text"][i].strip()
            if not word:
                continue
            block_num = data["block_num"][i]
            line_num = data["line_num"][i]
            if block_num not in blocks:
                blocks[block_num] = {}
            if line_num not in blocks[block_num]:
                blocks[block_num][line_num] = []
            blocks[block_num][line_num].append(word)

        structured = {}
        for block_id, lines in sorted(blocks.items()):
            block_text = []
            for line_id, words in sorted(lines.items()):
                block_text.append(" ".join(words))
            structured[f"block_{block_id}"] = "\n".join(block_text)

        return structured
