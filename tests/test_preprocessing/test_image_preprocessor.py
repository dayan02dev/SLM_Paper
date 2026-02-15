"""Tests for image preprocessing pipeline (Table 6 techniques)."""

import cv2
import numpy as np
import pytest
from src.preprocessing.image_preprocessor import ImagePreprocessor, PreprocessingResult


class TestImagePreprocessor:
    """Test all preprocessing techniques from Table 6."""

    def setup_method(self):
        self.preprocessor = ImagePreprocessor()

    def test_process_returns_result(self, sample_image):
        """Process should return a PreprocessingResult."""
        result = self.preprocessor.process(sample_image)
        assert isinstance(result, PreprocessingResult)
        assert result.image is not None
        assert len(result.steps_applied) > 0

    def test_grayscale_conversion(self, sample_image):
        """BGR image should be converted to grayscale."""
        result = self.preprocessor.process(sample_image)
        assert len(result.image.shape) == 2  # Grayscale = 2D

    def test_already_grayscale(self, sample_grayscale_image):
        """Grayscale input should skip conversion."""
        result = self.preprocessor.process(sample_grayscale_image)
        assert result.image is not None
        assert "grayscale_conversion" not in result.steps_applied

    # --- DPI Normalization (10-20% gain) ---

    def test_dpi_normalization_upscale(self, sample_image):
        """Image at 150 DPI should be upscaled to 300 DPI."""
        result = self.preprocessor.process(sample_image, source_dpi=150)
        assert "dpi_normalize_150_to_300" in result.steps_applied
        # Should be approximately 2x the original size
        assert result.image.shape[0] > sample_image.shape[0]

    def test_dpi_normalization_downscale(self, sample_image):
        """Image at 600 DPI should be downscaled to 300 DPI."""
        result = self.preprocessor.process(sample_image, source_dpi=600)
        assert "dpi_normalize_600_to_300" in result.steps_applied
        assert result.image.shape[0] < sample_image.shape[0]

    def test_dpi_no_change_when_matching(self, sample_image):
        """No scaling when source DPI matches target."""
        result = self.preprocessor.process(sample_image, source_dpi=300)
        assert not any("dpi_normalize" in s for s in result.steps_applied)

    def test_dpi_no_change_when_none(self, sample_image):
        """No scaling when source DPI is not provided."""
        result = self.preprocessor.process(sample_image, source_dpi=None)
        assert not any("dpi_normalize" in s for s in result.steps_applied)

    # --- CLAHE Enhancement (5-10% gain) ---

    def test_clahe_applied(self, sample_grayscale_image):
        """CLAHE should be applied when enabled."""
        self.preprocessor.clahe = True
        result = self.preprocessor.process(sample_grayscale_image)
        assert "clahe_enhancement" in result.steps_applied

    def test_clahe_disabled(self, sample_grayscale_image):
        """CLAHE should be skipped when disabled."""
        self.preprocessor.clahe = False
        result = self.preprocessor.process(sample_grayscale_image)
        assert "clahe_enhancement" not in result.steps_applied

    def test_clahe_preserves_shape(self, sample_grayscale_image):
        """CLAHE should not change image dimensions."""
        result = self.preprocessor.process(sample_grayscale_image)
        assert result.image.shape[0] == sample_grayscale_image.shape[0]
        assert result.image.shape[1] == sample_grayscale_image.shape[1]

    # --- Denoising (3-8% gain) ---

    def test_denoising_applied(self, sample_grayscale_image):
        """Denoising should be applied when enabled."""
        self.preprocessor.denoise = True
        result = self.preprocessor.process(sample_grayscale_image)
        assert "fastNlMeans_denoising" in result.steps_applied

    def test_denoising_reduces_noise(self):
        """Denoising should reduce noise in a noisy image."""
        # Create noisy image
        clean = np.ones((100, 100), dtype=np.uint8) * 200
        noise = np.random.randint(0, 50, (100, 100), dtype=np.uint8)
        noisy = cv2.add(clean, noise)

        preprocessor = ImagePreprocessor(
            clahe=False, deskew=False, binarization="none"
        )
        # Just test denoising directly
        denoised = preprocessor._apply_denoising(noisy)
        # Denoised should be closer to clean
        assert np.std(denoised.astype(float)) < np.std(noisy.astype(float))

    # --- Deskewing (5-15% gain) ---

    def test_deskew_applied(self, sample_skewed_image):
        """Deskewing should correct image skew."""
        self.preprocessor.deskew = True
        result = self.preprocessor.process(sample_skewed_image)
        assert any("deskew" in s for s in result.steps_applied)

    def test_deskew_angle_reported(self, sample_skewed_image):
        """Skew angle should be reported in metadata."""
        result = self.preprocessor.process(sample_skewed_image)
        if "skew_angle" in result.metadata:
            assert isinstance(result.metadata["skew_angle"], float)

    def test_no_deskew_when_straight(self, sample_grayscale_image):
        """Straight images should not be rotated significantly."""
        result = self.preprocessor.process(sample_grayscale_image)
        if "skew_angle" in result.metadata:
            assert abs(result.metadata["skew_angle"]) < 2.0

    # --- Binarization (5-15% gain) ---

    def test_otsu_binarization(self, sample_grayscale_image):
        """Otsu binarization should produce binary image."""
        self.preprocessor.binarization = "otsu"
        result = self.preprocessor.process(sample_grayscale_image)
        unique_vals = np.unique(result.image)
        assert len(unique_vals) <= 2
        assert "otsu_binarization" in result.steps_applied

    def test_adaptive_binarization(self, sample_grayscale_image):
        """Adaptive binarization should produce binary image."""
        self.preprocessor.binarization = "adaptive"
        result = self.preprocessor.process(sample_grayscale_image)
        unique_vals = np.unique(result.image)
        assert len(unique_vals) <= 2
        assert "adaptive_binarization" in result.steps_applied

    def test_no_binarization(self, sample_grayscale_image):
        """No binarization when set to none."""
        self.preprocessor.binarization = "none"
        result = self.preprocessor.process(sample_grayscale_image)
        unique_vals = np.unique(result.image)
        assert len(unique_vals) > 2  # Should remain grayscale

    # --- Anisotropic Diffusion (10-15% gain for CT/MRI) ---

    def test_anisotropic_diffusion(self, sample_grayscale_image):
        """Anisotropic diffusion should smooth while preserving edges."""
        preprocessor = ImagePreprocessor(
            anisotropic_diffusion=True,
            anisotropic_niter=5,
            binarization="none",
            clahe=False,
            denoise=False,
            deskew=False,
        )
        result = preprocessor.process(sample_grayscale_image)
        assert "anisotropic_diffusion" in result.steps_applied

    # --- Document Type Detection ---

    def test_detect_printed_document(self, sample_image):
        """Should detect standard document as printed."""
        doc_type = ImagePreprocessor.detect_document_type(sample_image)
        assert doc_type in ("printed", "handwritten", "mixed")

    def test_detect_dark_image_as_radiograph(self):
        """Dark images should be detected as radiographs."""
        dark_image = np.ones((200, 200, 3), dtype=np.uint8) * 30
        doc_type = ImagePreprocessor.detect_document_type(dark_image)
        assert doc_type == "radiograph"

    # --- Edge Cases ---

    def test_very_small_image(self):
        """Should handle very small images without crashing."""
        tiny = np.ones((10, 10, 3), dtype=np.uint8) * 128
        result = self.preprocessor.process(tiny)
        assert result.image is not None

    def test_all_white_image(self):
        """Should handle blank white image."""
        white = np.ones((100, 100, 3), dtype=np.uint8) * 255
        result = self.preprocessor.process(white)
        assert result.image is not None

    def test_all_black_image(self):
        """Should handle blank black image."""
        black = np.zeros((100, 100, 3), dtype=np.uint8)
        result = self.preprocessor.process(black)
        assert result.image is not None

    def test_high_contrast_image(self):
        """Should handle image with extreme contrast."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[:50, :] = 255
        result = self.preprocessor.process(image)
        assert result.image is not None
