"""Image loading and validation module."""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union
import logging

logger = logging.getLogger(__name__)


class ImageLoader:
    """Load and validate input images."""

    SUPPORTED_FORMATS = {'.jpeg', '.jpg', '.png', '.tiff', '.bmp', '.webp'}

    def __init__(self, max_dimension: int = 2000):
        """
        Initialize image loader.

        Args:
            max_dimension: Maximum dimension (width or height) for resizing
        """
        self.max_dimension = max_dimension

    def load(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Load image and convert to BGR format for OpenCV processing.

        Args:
            image_path: Path to the image file

        Returns:
            Image as numpy array in BGR format

        Raises:
            FileNotFoundError: If image file doesn't exist
            ValueError: If image format is not supported
        """
        image_path = Path(image_path)

        # Validate file exists
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Validate format
        if image_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {image_path.suffix}. "
                           f"Supported: {self.SUPPORTED_FORMATS}")

        # Load with PIL for robust handling
        try:
            pil_image = Image.open(image_path)

            # Convert to RGB if necessary
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')

            # Convert to numpy array
            image = np.array(pil_image)

            # Convert RGB to BGR for OpenCV
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise

        # Resize if exceeds max dimension
        image = self._resize_if_needed(image)

        logger.info(f"Loaded image: {image_path.name} (shape: {image.shape})")
        return image

    def _resize_if_needed(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image if it exceeds max dimension while preserving aspect ratio.

        Args:
            image: Input image

        Returns:
            Resized image (or original if within limits)
        """
        height, width = image.shape[:2]
        max_dim = max(height, width)

        if max_dim <= self.max_dimension:
            return image

        # Calculate scale factor
        scale = self.max_dimension / max_dim
        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(image, (new_width, new_height),
                            interpolation=cv2.INTER_AREA)

        logger.debug(f"Resized image from {width}x{height} to {new_width}x{new_height}")
        return resized

    def validate(self, image: np.ndarray) -> dict:
        """
        Check image quality metrics.

        Args:
            image: Input image

        Returns:
            Dictionary with quality metrics
        """
        height, width = image.shape[:2]

        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Calculate blur metric (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Estimate if image is too blurry
        is_blurry = laplacian_var < 100

        return {
            'width': width,
            'height': height,
            'blur_score': laplacian_var,
            'is_blurry': is_blurry,
            'mean_brightness': np.mean(gray),
            'std_brightness': np.std(gray)
        }
