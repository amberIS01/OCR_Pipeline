"""EasyOCR engine implementation."""

import numpy as np
from typing import List, Optional
import logging

from .base_ocr import BaseOCR, OCRResult, OCROutput

logger = logging.getLogger(__name__)


class EasyOCREngine(BaseOCR):
    """OCR engine using EasyOCR library."""

    def __init__(self, languages: Optional[List[str]] = None, use_gpu: bool = True,
                 confidence_threshold: float = 0.3):
        """
        Initialize EasyOCR engine.

        Args:
            languages: List of language codes (default: ["en"])
            use_gpu: Whether to use GPU acceleration
            confidence_threshold: Minimum confidence to include results
        """
        self.languages = languages or ["en"]
        self.use_gpu = use_gpu
        self.confidence_threshold = confidence_threshold
        self.reader = None
        self._initialized = False

    def _ensure_initialized(self):
        """Lazy initialization of EasyOCR reader."""
        if not self._initialized:
            try:
                import easyocr
                logger.info(f"Initializing EasyOCR with languages: {self.languages}")
                self.reader = easyocr.Reader(
                    self.languages,
                    gpu=self.use_gpu,
                    verbose=False
                )
                self._initialized = True
                logger.info("EasyOCR initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
                raise

    def is_available(self) -> bool:
        """Check if EasyOCR is available."""
        try:
            import easyocr
            return True
        except ImportError:
            return False

    def recognize(self, image: np.ndarray) -> OCROutput:
        """
        Perform OCR on preprocessed image.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            OCROutput with extracted text and positions
        """
        self._ensure_initialized()

        try:
            # EasyOCR expects RGB or grayscale
            if len(image.shape) == 3 and image.shape[2] == 3:
                # Convert BGR to RGB
                import cv2
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image

            # Run OCR
            results = self.reader.readtext(image_rgb)

            word_results = []
            full_text_parts = []

            for result in results:
                bbox_points, text, confidence = result

                # Skip low confidence results
                if confidence < self.confidence_threshold:
                    continue

                # Convert polygon bbox to rectangle (x, y, w, h)
                bbox_np = np.array(bbox_points)
                x_min = int(bbox_np[:, 0].min())
                y_min = int(bbox_np[:, 1].min())
                x_max = int(bbox_np[:, 0].max())
                y_max = int(bbox_np[:, 1].max())

                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

                word_results.append(OCRResult(
                    text=text,
                    confidence=confidence,
                    bounding_box=bbox
                ))

                full_text_parts.append(text)

            # Sort results by position (top to bottom, left to right)
            word_results.sort(key=lambda r: (r.bounding_box[1] // 30, r.bounding_box[0]))

            # Rebuild full text after sorting
            full_text = " ".join([r.text for r in word_results])

            # Create line results by grouping words on same y-level
            line_results = self._group_into_lines(word_results)

            logger.info(f"EasyOCR extracted {len(word_results)} text regions")

            return OCROutput(
                full_text=full_text,
                word_results=word_results,
                line_results=line_results,
                raw_output=results
            )

        except Exception as e:
            logger.error(f"OCR recognition failed: {e}")
            return OCROutput(full_text="", word_results=[], line_results=[])

    def _group_into_lines(self, word_results: List[OCRResult],
                          y_threshold: int = 20) -> List[OCRResult]:
        """
        Group word results into lines based on y-coordinate.

        Args:
            word_results: List of word OCR results
            y_threshold: Maximum y-distance to consider same line

        Returns:
            List of line OCR results
        """
        if not word_results:
            return []

        lines = []
        current_line = [word_results[0]]
        current_y = word_results[0].bounding_box[1]

        for word in word_results[1:]:
            word_y = word.bounding_box[1]

            if abs(word_y - current_y) <= y_threshold:
                # Same line
                current_line.append(word)
            else:
                # New line - save current and start new
                lines.append(self._merge_line(current_line))
                current_line = [word]
                current_y = word_y

        # Don't forget last line
        if current_line:
            lines.append(self._merge_line(current_line))

        return lines

    def _merge_line(self, words: List[OCRResult]) -> OCRResult:
        """
        Merge multiple words into a single line result.

        Args:
            words: List of word results on same line

        Returns:
            Single OCRResult representing the line
        """
        # Sort by x-coordinate
        words.sort(key=lambda w: w.bounding_box[0])

        # Merge text
        line_text = " ".join(w.text for w in words)

        # Calculate bounding box covering all words
        x_min = min(w.bounding_box[0] for w in words)
        y_min = min(w.bounding_box[1] for w in words)
        x_max = max(w.bounding_box[0] + w.bounding_box[2] for w in words)
        y_max = max(w.bounding_box[1] + w.bounding_box[3] for w in words)

        # Average confidence
        avg_confidence = sum(w.confidence for w in words) / len(words)

        return OCRResult(
            text=line_text,
            confidence=avg_confidence,
            bounding_box=(x_min, y_min, x_max - x_min, y_max - y_min)
        )

    def recognize_region(self, image: np.ndarray,
                         bbox: tuple) -> OCROutput:
        """
        Perform OCR on a specific region of the image.

        Args:
            image: Full image
            bbox: Region bounding box (x, y, w, h)

        Returns:
            OCROutput for the region
        """
        x, y, w, h = bbox
        region = image[y:y+h, x:x+w]
        return self.recognize(region)
