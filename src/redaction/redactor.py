"""Image redaction module for obscuring PII in images."""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ImageRedactor:
    """Redact PII regions in images."""

    def __init__(self, redaction_color: Tuple[int, int, int] = (0, 0, 0),
                 redaction_method: str = "solid"):
        """
        Initialize image redactor.

        Args:
            redaction_color: BGR color for solid redaction (default: black)
            redaction_method: "solid", "blur", or "pixelate"
        """
        self.redaction_color = redaction_color
        self.redaction_method = redaction_method

    def redact(self, image: np.ndarray,
               regions: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        Redact specified regions in the image.

        Args:
            image: Original image (BGR)
            regions: List of (x, y, width, height) bounding boxes

        Returns:
            Redacted image
        """
        if not regions:
            return image.copy()

        redacted = image.copy()

        for (x, y, w, h) in regions:
            # Ensure valid bounds
            x = max(0, x)
            y = max(0, y)
            x_end = min(image.shape[1], x + w)
            y_end = min(image.shape[0], y + h)

            if x_end <= x or y_end <= y:
                continue

            if self.redaction_method == "solid":
                cv2.rectangle(redacted, (x, y), (x_end, y_end),
                            self.redaction_color, -1)

            elif self.redaction_method == "blur":
                roi = redacted[y:y_end, x:x_end]
                # Heavy Gaussian blur
                blurred = cv2.GaussianBlur(roi, (99, 99), 30)
                redacted[y:y_end, x:x_end] = blurred

            elif self.redaction_method == "pixelate":
                roi = redacted[y:y_end, x:x_end]
                # Downscale then upscale for pixelation effect
                h_roi, w_roi = roi.shape[:2]
                if h_roi > 0 and w_roi > 0:
                    small = cv2.resize(roi, (max(1, w_roi // 10), max(1, h_roi // 10)),
                                      interpolation=cv2.INTER_LINEAR)
                    pixelated = cv2.resize(small, (w_roi, h_roi),
                                          interpolation=cv2.INTER_NEAREST)
                    redacted[y:y_end, x:x_end] = pixelated

        logger.debug(f"Redacted {len(regions)} regions using {self.redaction_method}")
        return redacted

    def redact_with_labels(self, image: np.ndarray,
                           entities: List['PIIEntity'],
                           ocr_mapping: dict,
                           add_labels: bool = False) -> np.ndarray:
        """
        Redact PII entities using OCR bounding box mapping.

        Args:
            image: Original image
            entities: Detected PII entities with text positions
            ocr_mapping: Dict mapping text positions to image coordinates
            add_labels: Whether to add entity type labels

        Returns:
            Redacted image
        """
        redacted = image.copy()

        for entity in entities:
            # Find bounding box for this entity
            bbox = self._find_bbox_for_entity(entity, ocr_mapping)
            if bbox is None:
                logger.debug(f"No bbox found for entity at {entity.start}-{entity.end}")
                continue

            x, y, w, h = bbox

            # Apply redaction
            if self.redaction_method == "solid":
                cv2.rectangle(redacted, (x, y), (x + w, y + h),
                            self.redaction_color, -1)
            elif self.redaction_method == "blur":
                if y + h <= image.shape[0] and x + w <= image.shape[1]:
                    roi = redacted[y:y+h, x:x+w]
                    if roi.size > 0:
                        blurred = cv2.GaussianBlur(roi, (99, 99), 30)
                        redacted[y:y+h, x:x+w] = blurred

            # Add label if requested
            if add_labels:
                label = entity.entity_type.value
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.4
                thickness = 1
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

                # Draw label background
                cv2.rectangle(redacted, (x, y - text_h - 4), (x + text_w + 4, y),
                            (255, 255, 255), -1)
                # Draw label text
                cv2.putText(redacted, label, (x + 2, y - 2), font, font_scale,
                           (0, 0, 0), thickness)

        return redacted

    def _find_bbox_for_entity(self, entity: 'PIIEntity',
                              ocr_mapping: dict) -> Optional[Tuple[int, int, int, int]]:
        """
        Find bounding box for an entity from OCR mapping.

        Args:
            entity: PII entity with start/end positions
            ocr_mapping: Dict mapping character positions to bboxes

        Returns:
            Bounding box (x, y, w, h) or None
        """
        # Look for exact match
        if entity.start in ocr_mapping:
            return ocr_mapping[entity.start]

        # Look for overlapping positions
        for pos, bbox in ocr_mapping.items():
            if pos <= entity.start < pos + 50:  # Approximate match
                return bbox

        return None

    def redact_from_word_results(self, image: np.ndarray,
                                 entities: List['PIIEntity'],
                                 word_results: List['OCRResult']) -> np.ndarray:
        """
        Redact using OCR word results directly.

        Maps entity text to word bounding boxes.

        Args:
            image: Original image
            entities: Detected PII entities
            word_results: OCR word results with bounding boxes

        Returns:
            Redacted image
        """
        regions = []

        for entity in entities:
            entity_text = entity.text.lower().strip()

            # Find words that match or contain entity text
            for word in word_results:
                word_text = word.text.lower().strip()

                if (entity_text in word_text or
                    word_text in entity_text or
                    self._fuzzy_match(entity_text, word_text)):
                    regions.append(word.bounding_box)

        # Remove duplicate regions
        unique_regions = self._deduplicate_regions(regions)

        return self.redact(image, unique_regions)

    def _fuzzy_match(self, text1: str, text2: str, threshold: float = 0.8) -> bool:
        """
        Check if two texts are similar enough.

        Simple character overlap check.

        Args:
            text1: First text
            text2: Second text
            threshold: Similarity threshold

        Returns:
            True if texts are similar
        """
        if not text1 or not text2:
            return False

        # Character set overlap
        set1 = set(text1.replace(" ", ""))
        set2 = set(text2.replace(" ", ""))

        if not set1 or not set2:
            return False

        overlap = len(set1 & set2) / max(len(set1), len(set2))
        return overlap >= threshold

    def _deduplicate_regions(self, regions: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        """
        Remove duplicate or overlapping regions.

        Args:
            regions: List of bounding boxes

        Returns:
            Deduplicated list
        """
        if not regions:
            return []

        unique = []
        for region in regions:
            is_duplicate = False
            for existing in unique:
                if self._regions_overlap(region, existing):
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique.append(region)

        return unique

    def _regions_overlap(self, r1: Tuple[int, int, int, int],
                         r2: Tuple[int, int, int, int],
                         threshold: float = 0.5) -> bool:
        """
        Check if two regions overlap significantly.

        Args:
            r1, r2: Bounding boxes (x, y, w, h)
            threshold: Overlap ratio threshold

        Returns:
            True if regions overlap more than threshold
        """
        x1, y1, w1, h1 = r1
        x2, y2, w2, h2 = r2

        # Calculate intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)

        if x_right < x_left or y_bottom < y_top:
            return False

        intersection = (x_right - x_left) * (y_bottom - y_top)
        area1 = w1 * h1
        area2 = w2 * h2

        # Overlap ratio relative to smaller region
        min_area = min(area1, area2)
        if min_area == 0:
            return False

        return (intersection / min_area) >= threshold

    def highlight_regions(self, image: np.ndarray,
                         regions: List[Tuple[int, int, int, int]],
                         color: Tuple[int, int, int] = (0, 0, 255),
                         thickness: int = 2) -> np.ndarray:
        """
        Highlight regions without redacting (for debugging/preview).

        Args:
            image: Original image
            regions: List of bounding boxes
            color: BGR color for rectangles
            thickness: Line thickness

        Returns:
            Image with highlighted regions
        """
        highlighted = image.copy()

        for (x, y, w, h) in regions:
            cv2.rectangle(highlighted, (x, y), (x + w, y + h), color, thickness)

        return highlighted
