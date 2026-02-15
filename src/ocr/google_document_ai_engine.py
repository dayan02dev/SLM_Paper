"""Google Document AI OCR engine for medical document processing.

Google Document AI achieves 1-2% CER and 95-99% field accuracy on
printed forms at <1s processing time as described in the paper (Table 5).
Best use case: printed forms and structured medical documents.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.ocr.base_engine import BaseOCREngine, BoundingBox, OCRResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from google.cloud import documentai  # type: ignore[import-untyped]
    from google.api_core.client_options import ClientOptions  # type: ignore[import-untyped]

    _HAS_DOCUMENT_AI = True
except ImportError:
    _HAS_DOCUMENT_AI = False


class GoogleDocumentAIEngine(BaseOCREngine):
    """Google Document AI wrapper optimized for printed medical forms.

    Leverages the Google Cloud Document AI API for high-accuracy OCR on
    structured and semi-structured documents.  Performance benchmarks from
    the paper (Table 5):

        * CER: 1-2%
        * Field Accuracy: 95-99%
        * Processing Time: <1 s
        * Best Use Case: Printed forms

    Authentication
    --------------
    The engine expects valid Google Cloud credentials.  You can provide them
    in one of two ways:

    1. Set the ``GOOGLE_APPLICATION_CREDENTIALS`` environment variable to the
       path of your service-account JSON key file.
    2. Pass the path explicitly via the ``credentials_path`` parameter.

    Parameters
    ----------
    project_id : str
        GCP project ID that hosts the Document AI processor.
    processor_id : str
        The Document AI processor resource ID.
    location : str, optional
        GCP region where the processor is deployed (default ``"us"``).
    credentials_path : str or None, optional
        Path to a service-account JSON key file.  When *None* the default
        application credentials are used.
    mime_type : str, optional
        MIME type sent with the processing request (default ``"image/png"``).
    """

    def __init__(
        self,
        project_id: str,
        processor_id: str,
        location: str = "us",
        credentials_path: str | None = None,
        mime_type: str = "image/png",
    ) -> None:
        if not _HAS_DOCUMENT_AI:
            raise ImportError(
                "google-cloud-documentai is required.  "
                "Install with: pip install google-cloud-documentai"
            )

        self._project_id = project_id
        self._processor_id = processor_id
        self._location = location
        self._mime_type = mime_type

        # Build the fully-qualified processor resource name
        self._resource_name = (
            f"projects/{project_id}/locations/{location}"
            f"/processors/{processor_id}"
        )

        # Initialise the Document AI client
        try:
            opts = ClientOptions(
                api_endpoint=f"{location}-documentai.googleapis.com"
            )
            if credentials_path is not None:
                from google.oauth2 import service_account  # type: ignore[import-untyped]

                credentials = service_account.Credentials.from_service_account_file(
                    credentials_path
                )
                self._client = documentai.DocumentProcessorServiceClient(
                    client_options=opts, credentials=credentials
                )
            else:
                self._client = documentai.DocumentProcessorServiceClient(
                    client_options=opts
                )
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialise Document AI client.  Ensure valid "
                "Google Cloud credentials are configured.  "
                f"Original error: {exc}"
            ) from exc

        logger.info(
            "Google Document AI engine initialised  "
            "(project=%s, processor=%s, location=%s)",
            project_id,
            processor_id,
            location,
        )

    # ------------------------------------------------------------------
    # BaseOCREngine interface
    # ------------------------------------------------------------------

    @property
    def engine_name(self) -> str:
        return "google_document_ai"

    def ocr_image(self, image: np.ndarray) -> OCRResult:
        """Run Google Document AI OCR on an image.

        The image is PNG-encoded in memory and sent to the Document AI
        ``processDocument`` endpoint.  Results are returned as an
        :class:`OCRResult` with text sorted in reading order.

        Args:
            image: Input image as a numpy array (BGR or grayscale).

        Returns:
            OCRResult with extracted text, confidence, and bounding boxes.
        """
        import cv2

        start_time = time.time()

        # Encode the numpy array to PNG bytes
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise ValueError("Failed to encode image to PNG for Document AI")

        raw_document = documentai.RawDocument(
            content=encoded.tobytes(),
            mime_type=self._mime_type,
        )

        request = documentai.ProcessRequest(
            name=self._resource_name,
            raw_document=raw_document,
        )

        try:
            response = self._client.process_document(request=request)
        except Exception as exc:
            logger.error("Document AI processing failed: %s", exc)
            return OCRResult(
                text="",
                confidence=0.0,
                engine_name=self.engine_name,
                processing_time_ms=(time.time() - start_time) * 1000,
                metadata={"error": str(exc)},
            )

        document = response.document

        if not document.text:
            return OCRResult(
                text="",
                confidence=0.0,
                engine_name=self.engine_name,
                processing_time_ms=(time.time() - start_time) * 1000,
            )

        # ----------------------------------------------------------
        # Parse page-level blocks / paragraphs into BoundingBox list
        # ----------------------------------------------------------
        boxes: list[BoundingBox] = []
        img_h, img_w = image.shape[:2]

        for page in document.pages:
            for block in page.blocks:
                box = self._layout_to_bounding_box(
                    block.layout, document.text, img_w, img_h
                )
                if box is not None:
                    boxes.append(box)

        # Sort top-to-bottom, left-to-right for natural reading order
        boxes.sort(key=lambda b: (b.y1, b.x1))
        lines = [b.text for b in boxes]

        avg_confidence = (
            sum(b.confidence for b in boxes) / len(boxes) if boxes else 0.0
        )
        elapsed_ms = (time.time() - start_time) * 1000

        return OCRResult(
            text="\n".join(lines) if lines else document.text,
            confidence=avg_confidence,
            boxes=[b.to_dict() for b in boxes],
            engine_name=self.engine_name,
            processing_time_ms=elapsed_ms,
            metadata={
                "num_pages": len(document.pages),
                "num_blocks": len(boxes),
            },
        )

    # ------------------------------------------------------------------
    # Structured form extraction
    # ------------------------------------------------------------------

    def extract_form_fields(
        self, image: np.ndarray
    ) -> dict[str, dict[str, Any]]:
        """Extract key-value form fields from a printed document.

        Uses Document AI's built-in form parsing to return structured
        field data.  Each entry in the returned dictionary maps the
        detected field name to a dict containing:

            * ``value`` -- the extracted field value text.
            * ``name_confidence`` -- confidence score for the field name.
            * ``value_confidence`` -- confidence score for the field value.

        Args:
            image: Input image as a numpy array (BGR or grayscale).

        Returns:
            Dictionary mapping field names to their extracted values and
            associated confidence scores.
        """
        import cv2

        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise ValueError("Failed to encode image to PNG for Document AI")

        raw_document = documentai.RawDocument(
            content=encoded.tobytes(),
            mime_type=self._mime_type,
        )

        request = documentai.ProcessRequest(
            name=self._resource_name,
            raw_document=raw_document,
        )

        try:
            response = self._client.process_document(request=request)
        except Exception as exc:
            logger.error("Document AI form extraction failed: %s", exc)
            return {}

        document = response.document
        fields: dict[str, dict[str, Any]] = {}

        for page in document.pages:
            for form_field in page.form_fields:
                name_text = self._text_from_layout(
                    form_field.field_name, document.text
                ).strip()
                value_text = self._text_from_layout(
                    form_field.field_value, document.text
                ).strip()

                if not name_text:
                    continue

                name_confidence = (
                    form_field.field_name.confidence
                    if form_field.field_name.confidence
                    else 0.0
                )
                value_confidence = (
                    form_field.field_value.confidence
                    if form_field.field_value.confidence
                    else 0.0
                )

                fields[name_text] = {
                    "value": value_text,
                    "name_confidence": float(name_confidence),
                    "value_confidence": float(value_confidence),
                }

        logger.info("Extracted %d form fields via Document AI", len(fields))
        return fields

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _text_from_layout(
        layout: Any, full_text: str
    ) -> str:
        """Extract the text substring covered by a layout's text anchors."""
        parts: list[str] = []
        if layout and hasattr(layout, "text_anchor") and layout.text_anchor:
            for segment in layout.text_anchor.text_segments:
                start = int(segment.start_index)
                end = int(segment.end_index)
                parts.append(full_text[start:end])
        return "".join(parts)

    @staticmethod
    def _layout_to_bounding_box(
        layout: Any,
        full_text: str,
        img_w: int,
        img_h: int,
    ) -> BoundingBox | None:
        """Convert a Document AI layout to a :class:`BoundingBox`.

        Normalised vertex coordinates are mapped back to pixel space
        using the supplied image dimensions.
        """
        text = ""
        if layout.text_anchor and layout.text_anchor.text_segments:
            for segment in layout.text_anchor.text_segments:
                start = int(segment.start_index)
                end = int(segment.end_index)
                text += full_text[start:end]

        text = text.strip()
        if not text:
            return None

        confidence = float(layout.confidence) if layout.confidence else 0.0

        # Collect vertices -- prefer normalised vertices when available
        vertices = (
            layout.bounding_poly.normalized_vertices
            if layout.bounding_poly and layout.bounding_poly.normalized_vertices
            else []
        )

        if vertices:
            xs = [v.x * img_w for v in vertices]
            ys = [v.y * img_h for v in vertices]
        elif layout.bounding_poly and layout.bounding_poly.vertices:
            xs = [v.x for v in layout.bounding_poly.vertices]
            ys = [v.y for v in layout.bounding_poly.vertices]
        else:
            # No bounding poly available -- return box with zero area
            return BoundingBox(
                x1=0, y1=0, x2=0, y2=0,
                text=text, confidence=confidence,
            )

        return BoundingBox(
            x1=int(min(xs)),
            y1=int(min(ys)),
            x2=int(max(xs)),
            y2=int(max(ys)),
            text=text,
            confidence=confidence,
        )
