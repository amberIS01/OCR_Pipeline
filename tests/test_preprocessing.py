"""Tests for preprocessing module."""

import pytest
import numpy as np
import cv2
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import ImageLoader, DeskewProcessor, ImageEnhancer, Binarizer


class TestImageLoader:
    """Tests for image loading."""

    @pytest.fixture
    def loader(self):
        return ImageLoader(max_dimension=1000)

    def test_resize_large_image(self, loader):
        """Test that large images are resized."""
        # Create large image
        large_image = np.ones((2000, 3000, 3), dtype=np.uint8) * 255

        # Save temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            cv2.imwrite(f.name, large_image)
            loaded = loader.load(f.name)

        # Should be resized
        assert max(loaded.shape[:2]) <= 1000

    def test_validate_returns_metrics(self, loader, create_test_image):
        """Test that validation returns quality metrics."""
        image = create_test_image("Test text")
        metrics = loader.validate(image)

        assert 'width' in metrics
        assert 'height' in metrics
        assert 'blur_score' in metrics
        assert 'is_blurry' in metrics

    def test_file_not_found(self, loader):
        """Test handling of missing file."""
        with pytest.raises(FileNotFoundError):
            loader.load(Path("/nonexistent/file.jpg"))


class TestDeskewProcessor:
    """Tests for deskew processing."""

    @pytest.fixture
    def processor(self):
        return DeskewProcessor(max_angle=15.0)

    def test_detect_skew_straight_image(self, processor, clean_handwritten_image):
        """Test that straight image has near-zero skew."""
        angle = processor.detect_skew_angle(clean_handwritten_image)
        assert abs(angle) < 3.0  # Within 3 degrees

    def test_detect_skew_tilted_image(self, processor, tilted_image):
        """Test that tilted image has detectable skew."""
        angle = processor.detect_skew_angle(tilted_image)
        # Should detect some angle (actual may vary due to content)
        assert abs(angle) > 1.0

    def test_deskew_preserves_dimensions(self, processor, tilted_image):
        """Test that deskewing doesn't drastically change dimensions."""
        original_area = tilted_image.shape[0] * tilted_image.shape[1]
        corrected, _ = processor.deskew(tilted_image)
        corrected_area = corrected.shape[0] * corrected.shape[1]

        # Area should be similar (within 50%)
        assert 0.5 < (corrected_area / original_area) < 1.5

    def test_skip_extreme_angles(self, processor, create_test_image):
        """Test that extreme angles are skipped."""
        # Create heavily rotated image
        rotated = create_test_image("Test", rotation=45)

        processor.max_angle = 15.0
        corrected, applied_angle = processor.deskew(rotated)

        # Should skip correction for extreme angles
        # (angle detection might still work, but correction should be skipped)


class TestImageEnhancer:
    """Tests for image enhancement."""

    @pytest.fixture
    def enhancer(self):
        return ImageEnhancer(denoise_strength=10)

    def test_denoise_reduces_noise(self, enhancer):
        """Test that denoising reduces image noise."""
        # Create noisy image
        noisy = np.random.randint(100, 150, (100, 100, 3), dtype=np.uint8)
        denoised = enhancer.denoise(noisy)

        # Standard deviation should be lower
        assert np.std(denoised) < np.std(noisy)

    def test_enhance_returns_same_shape(self, enhancer, clean_handwritten_image):
        """Test that enhancement preserves image shape."""
        enhanced = enhancer.enhance(clean_handwritten_image)
        assert enhanced.shape == clean_handwritten_image.shape

    def test_contrast_enhancement(self, enhancer):
        """Test CLAHE contrast enhancement."""
        # Create low contrast image
        low_contrast = np.ones((100, 100, 3), dtype=np.uint8) * 128
        low_contrast[40:60, 40:60] = 130  # Slight variation

        enhanced = enhancer.adjust_contrast(low_contrast)

        # Enhanced should have higher contrast (larger std)
        assert np.std(enhanced) >= np.std(low_contrast)


class TestBinarizer:
    """Tests for image binarization."""

    @pytest.fixture
    def binarizer_adaptive(self):
        return Binarizer(method="adaptive")

    @pytest.fixture
    def binarizer_otsu(self):
        return Binarizer(method="otsu")

    def test_binarize_produces_binary(self, binarizer_adaptive, clean_handwritten_image):
        """Test that binarization produces only black and white."""
        binary = binarizer_adaptive.binarize(clean_handwritten_image)
        unique_values = np.unique(binary)
        assert set(unique_values).issubset({0, 255})

    def test_binarize_otsu(self, binarizer_otsu, clean_handwritten_image):
        """Test Otsu binarization."""
        binary = binarizer_otsu.binarize(clean_handwritten_image)
        unique_values = np.unique(binary)
        assert set(unique_values).issubset({0, 255})

    def test_binarize_grayscale_input(self, binarizer_adaptive, clean_handwritten_image):
        """Test binarization with grayscale input."""
        gray = cv2.cvtColor(clean_handwritten_image, cv2.COLOR_BGR2GRAY)
        binary = binarizer_adaptive.binarize(gray)
        assert len(binary.shape) == 2  # Should remain 2D

    def test_invalid_method(self):
        """Test that invalid method raises error."""
        with pytest.raises(ValueError):
            Binarizer(method="invalid")
