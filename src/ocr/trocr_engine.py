"""TrOCR engine for medical document OCR, especially handwritten prescriptions.

TrOCR achieves 81.3% medication extraction accuracy on handwritten
prescriptions with 8.7% CER as described in the paper (Table 5).
"""

from __future__ import annotations

import time
import numpy as np
from typing import Any

from src.ocr.base_engine import BaseOCREngine, OCRResult, BoundingBox
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TrOCREngine(BaseOCREngine):
    """Microsoft TrOCR wrapper for medical document processing.

    Uses a vision encoder (ViT/DeiT) + text decoder (RoBERTa) architecture.
    Best for mixed content and handwritten prescriptions (2-5s processing).
    """

    # Available model variants
    MODELS = {
        "printed_small": "microsoft/trocr-small-printed",
        "printed_base": "microsoft/trocr-base-printed",
        "printed_large": "microsoft/trocr-large-printed",
        "handwritten_small": "microsoft/trocr-small-handwritten",
        "handwritten_base": "microsoft/trocr-base-handwritten",
        "handwritten_large": "microsoft/trocr-large-handwritten",
    }

    def __init__(
        self,
        model_variant: str = "printed_base",
        device: str | None = None,
        max_length: int = 128,
    ):
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            import torch
        except ImportError:
            raise ImportError(
                "transformers and torch required. Install: pip install transformers torch"
            )

        self._torch = torch

        model_name = self.MODELS.get(model_variant, model_variant)
        logger.info(f"Loading TrOCR model: {model_name}")

        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)

        if device is None:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(device)

        self.model.to(self._device)
        self.model.eval()
        self.max_length = max_length
        self._variant = model_variant

        logger.info(f"TrOCR loaded on {self._device}")

    @property
    def engine_name(self) -> str:
        return f"trocr-{self._variant}"

    def ocr_image(self, image: np.ndarray) -> OCRResult:
        """Run TrOCR on an image.

        TrOCR processes single text lines. For full documents, the image
        should be segmented into lines first (handled by `ocr_document`).
        """
        start_time = time.time()

        from PIL import Image
        import cv2

        # Convert BGR (OpenCV) to RGB (PIL)
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        pil_image = Image.fromarray(image_rgb)

        pixel_values = self.processor(
            images=pil_image, return_tensors="pt"
        ).pixel_values.to(self._device)

        with self._torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                max_length=self.max_length,
                num_beams=4,
                return_dict_in_generate=True,
                output_scores=True,
            )

        text = self.processor.batch_decode(
            outputs.sequences, skip_special_tokens=True
        )[0]

        # Estimate confidence from beam scores
        if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
            confidence = float(
                self._torch.exp(outputs.sequences_scores[0]).cpu().item()
            )
        else:
            confidence = 0.5  # Default when scores unavailable

        elapsed_ms = (time.time() - start_time) * 1000

        return OCRResult(
            text=text.strip(),
            confidence=min(confidence, 1.0),
            engine_name=self.engine_name,
            processing_time_ms=elapsed_ms,
        )

    def ocr_document(
        self, image: np.ndarray, line_height_px: int = 40
    ) -> OCRResult:
        """Process a multi-line document by segmenting into lines.

        Uses horizontal projection to detect text lines, then runs
        TrOCR on each line individually.
        """
        import cv2

        start_time = time.time()

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Horizontal projection for line segmentation
        h_proj = np.sum(binary, axis=1)
        threshold = h_proj.max() * 0.1

        lines_regions = []
        in_line = False
        start_y = 0

        for y, val in enumerate(h_proj):
            if val > threshold and not in_line:
                start_y = y
                in_line = True
            elif val <= threshold and in_line:
                if y - start_y > 5:
                    lines_regions.append((max(0, start_y - 5), min(image.shape[0], y + 5)))
                in_line = False

        if in_line:
            lines_regions.append((start_y, image.shape[0]))

        if not lines_regions:
            return self.ocr_image(image)

        all_text = []
        all_boxes = []
        total_confidence = 0.0

        for y1, y2 in lines_regions:
            line_img = image[y1:y2, :]
            result = self.ocr_image(line_img)
            if result.text.strip():
                all_text.append(result.text)
                total_confidence += result.confidence
                all_boxes.append({
                    "x1": 0, "y1": y1,
                    "x2": image.shape[1], "y2": y2,
                    "text": result.text,
                    "confidence": result.confidence,
                })

        avg_conf = total_confidence / len(all_text) if all_text else 0.0
        elapsed_ms = (time.time() - start_time) * 1000

        return OCRResult(
            text="\n".join(all_text),
            confidence=avg_conf,
            boxes=all_boxes,
            engine_name=self.engine_name,
            processing_time_ms=elapsed_ms,
            metadata={"num_lines": len(all_text)},
        )
