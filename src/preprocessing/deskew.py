"""Deskew module for correcting tilted documents."""

import cv2
import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class DeskewProcessor:
    """Correct rotation/skew in tilted documents."""

    def __init__(self, max_angle: float = 15.0):
        """
        Initialize deskew processor.

        Args:
            max_angle: Maximum angle (degrees) to correct. Larger angles are ignored.
        """
        self.max_angle = max_angle

    def detect_skew_angle(self, image: np.ndarray) -> float:
        """
        Detect skew angle using multiple methods.

        Uses contour-based detection with minimum area rectangles.

        Args:
            image: Input image (BGR)

        Returns:
            Detected skew angle in degrees
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Binary thresholding (invert so text is white)
        _, binary = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Dilate to connect text regions
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
        dilated = cv2.dilate(binary, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            logger.warning("No contours found for skew detection")
            return 0.0

        # Get angles from minimum area rectangles
        angles = []
        for contour in contours:
            if cv2.contourArea(contour) < 500:  # Skip small contours
                continue

            rect = cv2.minAreaRect(contour)
            angle = rect[2]

            # Normalize angle to [-45, 45] range
            if angle < -45:
                angle = 90 + angle
            elif angle > 45:
                angle = angle - 90

            angles.append(angle)

        if not angles:
            return 0.0

        # Use median angle for robustness
        median_angle = np.median(angles)
        logger.debug(f"Detected skew angle: {median_angle:.2f} degrees")

        return float(median_angle)

    def detect_skew_hough(self, image: np.ndarray) -> float:
        """
        Alternative skew detection using Hough Line Transform.

        Args:
            image: Input image (BGR)

        Returns:
            Detected skew angle in degrees
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Hough Line Transform
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                minLineLength=100, maxLineGap=10)

        if lines is None:
            return 0.0

        # Calculate angles of detected lines
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Only consider near-horizontal lines
            if abs(angle) < 45:
                angles.append(angle)

        if not angles:
            return 0.0

        return float(np.median(angles))

    def deskew(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Apply rotation to correct skew.

        Args:
            image: Input image (BGR)

        Returns:
            Tuple of (corrected image, applied angle)
        """
        # Detect angle using primary method
        angle = self.detect_skew_angle(image)

        # If primary method gives uncertain results, try Hough
        if abs(angle) < 0.5:
            hough_angle = self.detect_skew_hough(image)
            if abs(hough_angle) > abs(angle):
                angle = hough_angle

        # Skip if angle is negligible or too extreme
        if abs(angle) < 0.5:
            logger.debug("Skew angle negligible, skipping correction")
            return image, 0.0

        if abs(angle) > self.max_angle:
            logger.warning(f"Skew angle {angle:.2f}° exceeds max {self.max_angle}°, skipping")
            return image, 0.0

        # Apply rotation
        corrected = self._rotate_image(image, angle)

        logger.info(f"Applied deskew correction: {angle:.2f} degrees")
        return corrected, angle

    def _rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """
        Rotate image by given angle.

        Args:
            image: Input image
            angle: Rotation angle in degrees (positive = counter-clockwise)

        Returns:
            Rotated image
        """
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate new image dimensions to avoid cropping
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))

        # Adjust rotation matrix for new dimensions
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]

        # Apply rotation with white background
        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))

        return rotated
