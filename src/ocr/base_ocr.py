"""Base OCR interface and data classes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class OCRResult:
    """Single OCR result with text, confidence, and position."""
    text: str
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            'text': self.text,
            'confidence': self.confidence,
            'bounding_box': self.bounding_box
        }


@dataclass
class OCROutput:
    """Complete OCR output from an image."""
    full_text: str
    word_results: List[OCRResult] = field(default_factory=list)
    line_results: List[OCRResult] = field(default_factory=list)
    raw_output: Optional[any] = None  # Store original engine output

    def get_text_with_positions(self) -> List[Tuple[str, int, int]]:
        """
        Get text segments with their character positions in full_text.

        Returns:
            List of (text, start_position, end_position)
        """
        positions = []
        current_pos = 0

        for word in self.word_results:
            text = word.text
            # Find this text in full_text starting from current position
            idx = self.full_text.find(text, current_pos)
            if idx != -1:
                positions.append((text, idx, idx + len(text)))
                current_pos = idx + len(text)
            else:
                # Fallback: use current position
                positions.append((text, current_pos, current_pos + len(text)))
                current_pos += len(text) + 1  # +1 for space

        return positions

    def build_position_mapping(self) -> dict:
        """
        Build mapping from character positions to image coordinates.

        Returns:
            Dict mapping character start positions to bounding boxes
        """
        mapping = {}
        current_pos = 0

        for word in self.word_results:
            mapping[current_pos] = word.bounding_box
            current_pos += len(word.text) + 1  # +1 for space

        return mapping


class BaseOCR(ABC):
    """Abstract base class for OCR engines."""

    @abstractmethod
    def recognize(self, image: np.ndarray) -> OCROutput:
        """
        Perform OCR on preprocessed image.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            OCROutput with extracted text and positions
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if the OCR engine is properly installed and available.

        Returns:
            True if engine is ready to use
        """
        pass
