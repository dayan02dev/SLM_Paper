"""PaddleOCR engine wrapper for medical document processing.

PaddleOCR PP-OCRv5 achieves 90-95% accuracy on printed medical reports
at 50-100ms processing time as described in the paper (Table 5).
"""

from __future__ import annotations

import time
import numpy as np
from typing import Any

from src.ocr.base_engine import BaseOCREngine, OCRResult, BoundingBox
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PaddleOCREngine(BaseOCREngine):
    """PaddleOCR wrapper optimized for medical document processing.

    Best suited for high-volume printed medical reports with
    90-95% field accuracy and 50-100ms processing time.
    """

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        use_gpu: bool = False,
        det_model_dir: str | None = None,
        rec_model_dir: str | None = None,
        show_log: bool = False,
    ):
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise ImportError(
                "paddleocr is required. Install with: pip install paddleocr paddlepaddle"
            )

        self._ocr = PaddleOCR(
            lang=lang,
            use_angle_cls=use_angle_cls,
            use_gpu=use_gpu,
            det_model_dir=det_model_dir,
            rec_model_dir=rec_model_dir,
            show_log=show_log,
        )
        logger.info("PaddleOCR engine initialized")

    @property
    def engine_name(self) -> str:
        return "paddleocr"

    def ocr_image(self, image: np.ndarray) -> OCRResult:
        """Run PaddleOCR on an image.

        Returns OCRResult with text lines sorted by vertical position
        (top-to-bottom reading order).
        """
        start_time = time.time()

        results = self._ocr.ocr(image, cls=True)

        if results is None or len(results) == 0 or results[0] is None:
            return OCRResult(
                text="",
                confidence=0.0,
                engine_name=self.engine_name,
                processing_time_ms=(time.time() - start_time) * 1000,
            )

        boxes = []
        lines = []
        total_confidence = 0.0

        for line_result in results[0]:
            bbox_points = line_result[0]
            text = line_result[1][0]
            confidence = line_result[1][1]

            # Convert 4-point polygon to bounding box
            xs = [p[0] for p in bbox_points]
            ys = [p[1] for p in bbox_points]
            box = BoundingBox(
                x1=int(min(xs)),
                y1=int(min(ys)),
                x2=int(max(xs)),
                y2=int(max(ys)),
                text=text,
                confidence=confidence,
            )
            boxes.append(box)
            lines.append(text)
            total_confidence += confidence

        # Sort by vertical position for reading order
        boxes.sort(key=lambda b: (b.y1, b.x1))
        lines = [b.text for b in boxes]

        avg_confidence = total_confidence / len(boxes) if boxes else 0.0
        elapsed_ms = (time.time() - start_time) * 1000

        return OCRResult(
            text="\n".join(lines),
            confidence=avg_confidence,
            boxes=[b.to_dict() for b in boxes],
            engine_name=self.engine_name,
            processing_time_ms=elapsed_ms,
            metadata={"num_lines": len(lines)},
        )

    def extract_fields(
        self, image: np.ndarray, field_regions: dict[str, tuple[int, int, int, int]]
    ) -> dict[str, OCRResult]:
        """Extract specific fields from known regions of a medical form.

        Args:
            image: Full document image.
            field_regions: Dict mapping field name to (x1, y1, x2, y2) crop region.

        Returns:
            Dict mapping field names to their OCR results.
        """
        results = {}
        for field_name, (x1, y1, x2, y2) in field_regions.items():
            cropped = image[y1:y2, x1:x2]
            results[field_name] = self.ocr_image(cropped)
        return results
