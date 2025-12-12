"""Image enhancement module for improving OCR accuracy."""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ImageEnhancer:
    """Improve image quality for better OCR accuracy."""

    def __init__(self, denoise_strength: int = 10, contrast_enhance: bool = True):
        """
        Initialize image enhancer.

        Args:
            denoise_strength: Strength of denoising (higher = more smoothing)
            contrast_enhance: Whether to apply contrast enhancement
        """
        self.denoise_strength = denoise_strength
        self.contrast_enhance = contrast_enhance

    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Apply enhancement pipeline.

        Args:
            image: Input image (BGR)

        Returns:
            Enhanced image
        """
        # Denoise
        image = self.denoise(image)

        # Contrast enhancement
        if self.contrast_enhance:
            image = self.adjust_contrast(image)

        # Sharpen
        image = self.sharpen(image)

        logger.debug("Image enhancement completed")
        return image

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply non-local means denoising (preserves edges).

        Args:
            image: Input image

        Returns:
            Denoised image
        """
        if len(image.shape) == 3:
            # Color image - use positional args for OpenCV 4.12+ compatibility
            # Args: src, dst, h, hForColorComponents, templateWindowSize, searchWindowSize
            denoised = cv2.fastNlMeansDenoisingColored(
                image, None,
                self.denoise_strength,  # h
                self.denoise_strength,  # hForColorComponents
                7,   # templateWindowSize
                21   # searchWindowSize
            )
        else:
            # Grayscale image - use positional args
            # Args: src, dst, h, templateWindowSize, searchWindowSize
            denoised = cv2.fastNlMeansDenoising(
                image, None,
                self.denoise_strength,  # h
                7,   # templateWindowSize
                21   # searchWindowSize
            )

        return denoised

    def adjust_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Works well for documents with uneven lighting.

        Args:
            image: Input image (BGR)

        Returns:
            Contrast-enhanced image
        """
        # Convert to LAB color space
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
        else:
            l_channel = image

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)

        if len(image.shape) == 3:
            # Merge back and convert to BGR
            enhanced_lab = cv2.merge([enhanced_l, a_channel, b_channel])
            enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        else:
            enhanced = enhanced_l

        return enhanced

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        """
        Apply unsharp masking to enhance text edges.

        Args:
            image: Input image

        Returns:
            Sharpened image
        """
        # Create Gaussian blur
        gaussian = cv2.GaussianBlur(image, (0, 0), 3)

        # Unsharp mask: original + (original - blur) * amount
        sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

        return sharpened

    def remove_shadows(self, image: np.ndarray) -> np.ndarray:
        """
        Remove shadows from document images.

        Useful for photos of documents with uneven lighting.

        Args:
            image: Input image (BGR)

        Returns:
            Shadow-removed image
        """
        # Convert to grayscale if color
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Dilate to create background
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dilated = cv2.dilate(gray, kernel)

        # Apply median blur for smooth background
        bg = cv2.medianBlur(dilated, 21)

        # Divide original by background
        diff = 255 - cv2.absdiff(gray, bg)

        # Normalize
        normalized = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

        if len(image.shape) == 3:
            # Convert back to BGR
            return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

        return normalized

    def auto_brightness_contrast(self, image: np.ndarray,
                                  clip_hist_percent: float = 1.0) -> np.ndarray:
        """
        Automatically adjust brightness and contrast.

        Args:
            image: Input image
            clip_hist_percent: Percentage of histogram to clip

        Returns:
            Adjusted image
        """
        # Convert to grayscale for histogram calculation
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Calculate histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_size = len(hist)

        # Calculate cumulative distribution
        accumulator = []
        accumulator.append(float(hist[0]))
        for index in range(1, hist_size):
            accumulator.append(accumulator[index - 1] + float(hist[index]))

        # Locate points to clip
        maximum = accumulator[-1]
        clip_hist_percent *= (maximum / 100.0)
        clip_hist_percent /= 2.0

        # Locate left cut
        minimum_gray = 0
        while accumulator[minimum_gray] < clip_hist_percent:
            minimum_gray += 1

        # Locate right cut
        maximum_gray = hist_size - 1
        while accumulator[maximum_gray] >= (maximum - clip_hist_percent):
            maximum_gray -= 1

        # Calculate alpha and beta values
        alpha = 255 / (maximum_gray - minimum_gray)
        beta = -minimum_gray * alpha

        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return adjusted
