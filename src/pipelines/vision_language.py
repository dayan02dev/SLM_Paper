"""Pipeline Architecture (b): Vision-Language Model direct processing.

From Figure 1(b): Image → Vision Encoder → Language Decoder → Output
Aims to mitigate OCR error propagation by processing image directly.
Achieves similar accuracy at 2-5 second GPU processing cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

import numpy as np

from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class VisionLanguageResult:
    """Output from vision-language pipeline."""
    extracted_text: str
    entities: list[dict[str, Any]]
    confidence: float
    processing_time_ms: float
    pipeline_type: str = "vision_language"
    metadata: dict[str, Any] = field(default_factory=dict)


class VisionLanguagePipeline:
    """Vision-language model pipeline for direct medical document processing.

    Uses TrOCR or similar vision-language models to process medical
    document images directly without a separate OCR step, mitigating
    error propagation from OCR to NER.
    """

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-printed",
        ner_model: Any = None,
        preprocessor: ImagePreprocessor | None = None,
        device: str | None = None,
        max_length: int = 256,
    ):
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.ner_model = ner_model
        self.max_length = max_length

        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            self._torch = torch
            if device is None:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)

            logger.info(f"Loading vision-language model: {model_name}")
            self.processor = TrOCRProcessor.from_pretrained(model_name)
            self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Model loaded on {self.device}")

        except ImportError:
            raise ImportError(
                "transformers and torch required. "
                "Install: pip install transformers torch"
            )

    def process(
        self,
        image: np.ndarray,
        source_dpi: int | None = None,
        extract_entities: bool = True,
    ) -> VisionLanguageResult:
        """Process a medical document image directly.

        For multi-line documents, segments into lines and processes each.
        """
        start_time = time.time()

        # Preprocess image
        preprocessed = self.preprocessor.process(image, source_dpi=source_dpi)

        # Segment into text lines
        lines = self._segment_text_lines(preprocessed.image)
        if not lines:
            lines = [preprocessed.image]

        # Process each line through vision-language model
        all_text = []
        total_conf = 0.0
        for line_img in lines:
            text, conf = self._process_single_line(line_img)
            if text.strip():
                all_text.append(text)
                total_conf += conf

        full_text = "\n".join(all_text)
        avg_conf = total_conf / len(all_text) if all_text else 0.0

        # Extract entities if NER model is available
        entities = []
        if extract_entities and self.ner_model is not None and full_text:
            try:
                predictions = self.ner_model.predict([full_text])
                if predictions:
                    entities = predictions[0]
            except Exception as e:
                logger.warning(f"Entity extraction failed: {e}")

        elapsed_ms = (time.time() - start_time) * 1000

        return VisionLanguageResult(
            extracted_text=full_text,
            entities=entities,
            confidence=avg_conf,
            processing_time_ms=elapsed_ms,
            metadata={
                "num_lines": len(all_text),
                "preprocessing_steps": preprocessed.steps_applied,
            },
        )

    def process_file(
        self, image_path: str | Path, **kwargs
    ) -> VisionLanguageResult:
        """Process an image file."""
        import cv2
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read: {image_path}")
        return self.process(image, **kwargs)

    def _process_single_line(self, image: np.ndarray) -> tuple[str, float]:
        """Process a single text line image through the model."""
        from PIL import Image
        import cv2

        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        pil_image = Image.fromarray(image_rgb)

        pixel_values = self.processor(
            images=pil_image, return_tensors="pt"
        ).pixel_values.to(self.device)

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

        if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
            confidence = float(
                self._torch.exp(outputs.sequences_scores[0]).cpu().item()
            )
        else:
            confidence = 0.5

        return text.strip(), min(confidence, 1.0)

    @staticmethod
    def _segment_text_lines(image: np.ndarray) -> list[np.ndarray]:
        """Segment a document image into individual text lines."""
        import cv2

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Horizontal projection
        h_proj = np.sum(binary, axis=1)
        threshold = h_proj.max() * 0.05 if h_proj.max() > 0 else 0

        lines = []
        in_line = False
        start_y = 0

        for y, val in enumerate(h_proj):
            if val > threshold and not in_line:
                start_y = y
                in_line = True
            elif val <= threshold and in_line:
                if y - start_y > 10:
                    pad = 5
                    y1 = max(0, start_y - pad)
                    y2 = min(image.shape[0], y + pad)
                    lines.append(image[y1:y2, :])
                in_line = False

        if in_line and image.shape[0] - start_y > 10:
            lines.append(image[start_y:, :])

        return lines
