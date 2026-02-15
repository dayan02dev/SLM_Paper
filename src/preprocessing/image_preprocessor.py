"""Image preprocessing pipeline for medical document OCR.

Implements all preprocessing techniques from Table 6 of the paper:
- DPI normalization to 300 (10-20% accuracy gain)
- Adaptive binarization (Otsu) (5-15% gain)
- FastNlMeans denoising (3-8% gain)
- Deskewing (Hough Transform) (5-15% gain)
- CLAHE contrast enhancement (5-10% gain)
- Anisotropic diffusion for CT/MRI (10-15% gain)
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PreprocessingResult:
    """Result of image preprocessing."""
    image: np.ndarray
    original_shape: tuple[int, ...]
    steps_applied: list[str]
    metadata: dict[str, Any]


class ImagePreprocessor:
    """Medical document image preprocessing pipeline.

    Applies a configurable sequence of enhancement techniques that
    deliver 15-30% accuracy improvements as shown in the paper.
    """

    def __init__(
        self,
        target_dpi: int = 300,
        binarization: str = "otsu",
        denoise: bool = True,
        deskew: bool = True,
        clahe: bool = True,
        denoise_h: int = 10,
        denoise_template_window: int = 7,
        denoise_search_window: int = 21,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
        deskew_angle_threshold: float = 2.0,
        anisotropic_diffusion: bool = False,
        anisotropic_niter: int = 15,
        anisotropic_kappa: int = 50,
    ):
        self.target_dpi = target_dpi
        self.binarization = binarization
        self.denoise = denoise
        self.deskew = deskew
        self.clahe = clahe
        self.denoise_h = denoise_h
        self.denoise_template_window = denoise_template_window
        self.denoise_search_window = denoise_search_window
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.deskew_angle_threshold = deskew_angle_threshold
        self.anisotropic_diffusion = anisotropic_diffusion
        self.anisotropic_niter = anisotropic_niter
        self.anisotropic_kappa = anisotropic_kappa

    def process(
        self,
        image: np.ndarray,
        source_dpi: int | None = None,
    ) -> PreprocessingResult:
        """Apply full preprocessing pipeline to an image.

        Args:
            image: Input image (BGR or grayscale).
            source_dpi: Original DPI of the image (for rescaling).

        Returns:
            PreprocessingResult with enhanced image and metadata.
        """
        steps = []
        metadata: dict[str, Any] = {"original_shape": image.shape}

        # Step 1: DPI normalization
        if source_dpi and source_dpi != self.target_dpi:
            image = self._normalize_dpi(image, source_dpi)
            steps.append(f"dpi_normalize_{source_dpi}_to_{self.target_dpi}")

        # Step 2: Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            steps.append("grayscale_conversion")
        else:
            gray = image.copy()

        # Step 3: CLAHE contrast enhancement
        if self.clahe:
            gray = self._apply_clahe(gray)
            steps.append("clahe_enhancement")

        # Step 4: Denoising
        if self.denoise:
            gray = self._apply_denoising(gray)
            steps.append("fastNlMeans_denoising")

        # Step 5: Deskewing
        if self.deskew:
            gray, angle = self._apply_deskewing(gray)
            steps.append(f"deskew_angle_{angle:.2f}")
            metadata["skew_angle"] = angle

        # Step 6: Anisotropic diffusion (for CT/MRI images)
        if self.anisotropic_diffusion:
            gray = self._apply_anisotropic_diffusion(gray)
            steps.append("anisotropic_diffusion")

        # Step 7: Binarization (last step)
        if self.binarization == "otsu":
            gray = self._apply_otsu_binarization(gray)
            steps.append("otsu_binarization")
        elif self.binarization == "adaptive":
            gray = self._apply_adaptive_binarization(gray)
            steps.append("adaptive_binarization")
        elif self.binarization == "sauvola":
            gray = self._apply_sauvola_binarization(gray)
            steps.append("sauvola_binarization")

        logger.info(f"Preprocessing applied: {', '.join(steps)}")

        return PreprocessingResult(
            image=gray,
            original_shape=metadata["original_shape"],
            steps_applied=steps,
            metadata=metadata,
        )

    def process_file(
        self, image_path: str | Path, source_dpi: int | None = None
    ) -> PreprocessingResult:
        """Load and preprocess an image file."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.process(image, source_dpi=source_dpi)

    def _normalize_dpi(self, image: np.ndarray, source_dpi: int) -> np.ndarray:
        """Rescale image to target DPI (Table 6: 10-20% accuracy gain)."""
        scale = self.target_dpi / source_dpi
        if abs(scale - 1.0) < 0.05:
            return image
        new_w = int(image.shape[1] * scale)
        new_h = int(image.shape[0] * scale)
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        return cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    def _apply_clahe(self, gray: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement (Table 6: 5-10% gain).

        Parameters from paper: clipLimit=2.0, tileGridSize=8x8
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size,
        )
        return clahe.apply(gray)

    def _apply_denoising(self, gray: np.ndarray) -> np.ndarray:
        """Apply FastNlMeans denoising (Table 6: 3-8% gain).

        Parameters from paper: h=10, templateWindowSize=7
        """
        return cv2.fastNlMeansDenoising(
            gray,
            h=self.denoise_h,
            templateWindowSize=self.denoise_template_window,
            searchWindowSize=self.denoise_search_window,
        )

    def _apply_deskewing(self, gray: np.ndarray) -> tuple[np.ndarray, float]:
        """Deskew using Hough Transform (Table 6: 5-15% gain).

        Only applies correction when tilt exceeds threshold (>2 degrees).
        """
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=100,
            minLineLength=100, maxLineGap=10,
        )

        if lines is None or len(lines) == 0:
            return gray, 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)

        median_angle = np.median(angles)

        if abs(median_angle) < self.deskew_angle_threshold:
            return gray, median_angle

        # Rotate to correct skew
        h, w = gray.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            gray, rotation_matrix, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated, median_angle

    def _apply_otsu_binarization(self, gray: np.ndarray) -> np.ndarray:
        """Otsu's adaptive binarization (Table 6: 5-15% gain)."""
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def _apply_adaptive_binarization(self, gray: np.ndarray) -> np.ndarray:
        """Adaptive Gaussian binarization for uneven lighting."""
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 10,
        )

    def _apply_sauvola_binarization(
        self, gray: np.ndarray, window_size: int = 25, k: float = 0.2, r: float = 128
    ) -> np.ndarray:
        """Sauvola binarization for documents with varying contrast."""
        pad = window_size // 2
        padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT)

        integral = cv2.integral(padded.astype(np.float64))
        integral_sq = cv2.integral(np.square(padded.astype(np.float64)))

        h, w = gray.shape
        output = np.zeros_like(gray)

        for i in range(h):
            for j in range(w):
                y1, x1 = i, j
                y2, x2 = i + window_size, j + window_size
                area = (y2 - y1) * (x2 - x1)
                sum_val = (
                    integral[y2, x2] - integral[y1, x2]
                    - integral[y2, x1] + integral[y1, x1]
                )
                sum_sq = (
                    integral_sq[y2, x2] - integral_sq[y1, x2]
                    - integral_sq[y2, x1] + integral_sq[y1, x1]
                )
                mean = sum_val / area
                std = np.sqrt(max(sum_sq / area - mean * mean, 0))
                threshold = mean * (1 + k * (std / r - 1))
                output[i, j] = 255 if gray[i, j] > threshold else 0

        return output

    def _apply_anisotropic_diffusion(self, gray: np.ndarray) -> np.ndarray:
        """Anisotropic diffusion for CT/MRI images (Table 6: 10-15% gain).

        Parameters from paper: niter=15, kappa=50
        """
        img = gray.astype(np.float64)

        for _ in range(self.anisotropic_niter):
            # Compute gradients in 4 directions
            delta_n = np.roll(img, -1, axis=0) - img
            delta_s = np.roll(img, 1, axis=0) - img
            delta_e = np.roll(img, -1, axis=1) - img
            delta_w = np.roll(img, 1, axis=1) - img

            # Perona-Malik diffusion coefficients
            kappa_sq = self.anisotropic_kappa ** 2
            c_n = np.exp(-(delta_n / kappa_sq) ** 2)
            c_s = np.exp(-(delta_s / kappa_sq) ** 2)
            c_e = np.exp(-(delta_e / kappa_sq) ** 2)
            c_w = np.exp(-(delta_w / kappa_sq) ** 2)

            img += 0.25 * (c_n * delta_n + c_s * delta_s + c_e * delta_e + c_w * delta_w)

        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def detect_document_type(image: np.ndarray) -> str:
        """Heuristic detection of medical document type.

        Returns: 'printed', 'handwritten', 'mixed', or 'radiograph'
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Check for radiograph characteristics (very dark background)
        mean_intensity = np.mean(gray)
        if mean_intensity < 80:
            return "radiograph"

        # Analyze edge density for handwriting vs print
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Handwritten text tends to have higher edge density and variance
        local_std = cv2.GaussianBlur(gray, (15, 15), 0)
        std_of_blur = np.std(local_std)

        if edge_density > 0.15 and std_of_blur > 30:
            return "mixed"
        elif edge_density > 0.1:
            return "handwritten"
        else:
            return "printed"
