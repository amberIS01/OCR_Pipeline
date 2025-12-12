"""Binarization module for converting images to binary format."""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Binarizer:
    """Convert images to binary (black and white) for clearer text extraction."""

    def __init__(self, method: str = "adaptive"):
        """
        Initialize binarizer.

        Args:
            method: Binarization method - "otsu", "adaptive", or "sauvola"
        """
        self.method = method.lower()
        if self.method not in ["otsu", "adaptive", "sauvola"]:
            raise ValueError(f"Unknown binarization method: {method}")

    def binarize(self, image: np.ndarray) -> np.ndarray:
        """
        Apply binarization based on configured method.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            Binary image (0 or 255 values)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if self.method == "otsu":
            binary = self._otsu_threshold(gray)
        elif self.method == "adaptive":
            binary = self._adaptive_threshold(gray)
        elif self.method == "sauvola":
            binary = self._sauvola_threshold(gray)
        else:
            binary = self._adaptive_threshold(gray)

        logger.debug(f"Applied {self.method} binarization")
        return binary

    def _otsu_threshold(self, gray: np.ndarray) -> np.ndarray:
        """
        Otsu's automatic thresholding.

        Good for bimodal histograms (clear foreground/background separation).

        Args:
            gray: Grayscale image

        Returns:
            Binary image
        """
        # Apply Gaussian blur before thresholding
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, binary = cv2.threshold(
            blurred, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return binary

    def _adaptive_threshold(self, gray: np.ndarray) -> np.ndarray:
        """
        Adaptive thresholding - better for uneven lighting.

        Calculates threshold for small regions independently.

        Args:
            gray: Grayscale image

        Returns:
            Binary image
        """
        # Apply slight blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        binary = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2
        )

        return binary

    def _sauvola_threshold(self, gray: np.ndarray, window_size: int = 25,
                           k: float = 0.2, r: float = 128) -> np.ndarray:
        """
        Sauvola binarization - excellent for degraded documents.

        Uses local mean and standard deviation for thresholding.

        Formula: T(x,y) = mean(x,y) * (1 + k * ((std(x,y) / r) - 1))

        Args:
            gray: Grayscale image
            window_size: Size of the local window (must be odd)
            k: Positive parameter controlling threshold sensitivity
            r: Dynamic range of standard deviation (typically 128)

        Returns:
            Binary image
        """
        if window_size % 2 == 0:
            window_size += 1

        # Calculate local mean using box filter
        mean = cv2.blur(gray.astype(np.float64), (window_size, window_size))

        # Calculate local standard deviation
        mean_sq = cv2.blur(gray.astype(np.float64) ** 2, (window_size, window_size))
        std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))

        # Sauvola threshold formula
        threshold = mean * (1 + k * ((std / r) - 1))

        # Apply threshold
        binary = np.zeros_like(gray)
        binary[gray > threshold] = 255

        return binary.astype(np.uint8)

    def morphological_cleanup(self, binary: np.ndarray) -> np.ndarray:
        """
        Apply morphological operations to clean up binary image.

        Removes small noise and fills small holes.

        Args:
            binary: Binary image

        Returns:
            Cleaned binary image
        """
        # Remove small noise with opening
        kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)

        # Fill small holes with closing
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_small)

        return cleaned

    def invert_if_needed(self, binary: np.ndarray) -> np.ndarray:
        """
        Invert binary image if text appears white on black.

        Most OCR engines expect black text on white background.

        Args:
            binary: Binary image

        Returns:
            Binary image with black text on white background
        """
        # Count white and black pixels
        white_pixels = np.sum(binary == 255)
        black_pixels = np.sum(binary == 0)

        # If more black than white, likely inverted (white text on black bg)
        if black_pixels > white_pixels:
            logger.debug("Inverting binary image (detected white text on black)")
            return cv2.bitwise_not(binary)

        return binary
