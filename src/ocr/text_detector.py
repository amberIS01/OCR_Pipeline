"""Text detection module for locating text regions in images."""

import cv2
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class TextDetector:
    """Detect text regions in images before OCR."""

    def __init__(self, use_craft: bool = False):
        """
        Initialize text detector.

        Args:
            use_craft: Whether to use CRAFT model (requires craft-text-detector)
        """
        self.use_craft = use_craft
        self.craft = None

        if use_craft:
            try:
                from craft_text_detector import Craft
                self.craft = Craft(output_dir=None, crop_type="line")
                logger.info("CRAFT text detector initialized")
            except ImportError:
                logger.warning("craft-text-detector not available, using contour detection")
                self.use_craft = False

    def detect_lines(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Detect text lines and return cropped regions.

        Args:
            image: Input image (BGR)

        Returns:
            List of (cropped_image, bounding_box) tuples
        """
        if self.use_craft and self.craft is not None:
            return self._detect_with_craft(image)
        else:
            return self._detect_with_contours(image)

    def _detect_with_craft(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Use CRAFT for accurate text detection.

        Args:
            image: Input image

        Returns:
            List of (cropped_image, bbox) tuples
        """
        try:
            # CRAFT detection
            prediction_result = self.craft.detect_text(image)

            regions = []
            for box in prediction_result["boxes"]:
                # Convert polygon to bounding rectangle
                box = np.array(box).astype(int)
                x_min, y_min = box.min(axis=0)
                x_max, y_max = box.max(axis=0)

                # Ensure valid bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(image.shape[1], x_max)
                y_max = min(image.shape[0], y_max)

                if x_max > x_min and y_max > y_min:
                    crop = image[y_min:y_max, x_min:x_max]
                    bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
                    regions.append((crop, bbox))

            # Sort by y-coordinate (top to bottom)
            regions.sort(key=lambda r: r[1][1])

            logger.debug(f"CRAFT detected {len(regions)} text regions")
            return regions

        except Exception as e:
            logger.error(f"CRAFT detection failed: {e}")
            return self._detect_with_contours(image)

    def _detect_with_contours(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Fallback: morphological operations + contours.

        Args:
            image: Input image

        Returns:
            List of (cropped_image, bbox) tuples
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Binary threshold (invert)
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Dilate horizontally to merge words into lines
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        dilated = cv2.dilate(binary, kernel_h, iterations=3)

        # Dilate vertically slightly to connect broken characters
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        dilated = cv2.dilate(dilated, kernel_v, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        min_area = 500  # Minimum contour area
        img_height, img_width = image.shape[:2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Filter by aspect ratio (lines should be wider than tall)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio < 1.5 and w < img_width * 0.3:
                continue

            # Add padding
            pad = 5
            x_start = max(0, x - pad)
            y_start = max(0, y - pad)
            x_end = min(img_width, x + w + pad)
            y_end = min(img_height, y + h + pad)

            crop = image[y_start:y_end, x_start:x_end]
            bbox = (x_start, y_start, x_end - x_start, y_end - y_start)
            regions.append((crop, bbox))

        # Sort by y-coordinate (top to bottom)
        regions.sort(key=lambda r: r[1][1])

        logger.debug(f"Contour detection found {len(regions)} text regions")
        return regions

    def detect_words(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Detect individual word regions.

        Args:
            image: Input image

        Returns:
            List of (cropped_image, bbox) tuples
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Binary threshold (invert)
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Light dilation to connect character parts
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        min_area = 100
        img_height, img_width = image.shape[:2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Add padding
            pad = 3
            x_start = max(0, x - pad)
            y_start = max(0, y - pad)
            x_end = min(img_width, x + w + pad)
            y_end = min(img_height, y + h + pad)

            crop = image[y_start:y_end, x_start:x_end]
            bbox = (x_start, y_start, x_end - x_start, y_end - y_start)
            regions.append((crop, bbox))

        # Sort by position (top-left to bottom-right)
        regions.sort(key=lambda r: (r[1][1] // 50, r[1][0]))  # Group by rows

        logger.debug(f"Word detection found {len(regions)} regions")
        return regions
