"""Pytest configuration and shared fixtures."""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import PipelineConfig, PreprocessingConfig, OCRConfig, PIIConfig


@pytest.fixture
def project_root():
    """Get project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
def samples_dir(project_root):
    """Get samples directory."""
    return project_root / "samples"


@pytest.fixture
def output_dir(project_root, tmp_path):
    """Get temporary output directory for tests."""
    return tmp_path / "output"


@pytest.fixture
def pipeline_config(output_dir):
    """Create pipeline configuration for tests."""
    return PipelineConfig(
        preprocessing=PreprocessingConfig(
            deskew_enabled=True,
            contrast_enhance=True
        ),
        ocr=OCRConfig(
            use_gpu=False  # Disable GPU for tests
        ),
        pii=PIIConfig(
            confidence_threshold=0.5
        ),
        output_dir=output_dir,
        save_intermediate=False,
        generate_redacted=True
    )


@pytest.fixture
def sample_text_with_pii():
    """Sample text containing various PII."""
    return """
    Patient Name: John A. Smith
    Date of Birth: 03/15/1985
    Phone: (555) 123-4567
    Email: john.smith@email.com
    Address: 123 Main Street, Springfield, IL 62701
    MRN: PT-123456789
    SSN: 123-45-6789

    Chief Complaint: Patient presents with chest pain.
    Prescription: Rx #123456789 for aspirin 81mg daily.
    """


@pytest.fixture
def create_test_image():
    """Factory fixture to create test images with text."""
    def _create_image(text: str, width: int = 800, height: int = 400,
                     rotation: float = 0) -> np.ndarray:
        # Create white background
        image = np.ones((height, width, 3), dtype=np.uint8) * 255

        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        color = (0, 0, 0)  # Black

        y_offset = 40
        for line in text.split('\n'):
            line = line.strip()
            if line:
                cv2.putText(image, line, (20, y_offset), font,
                           font_scale, color, thickness)
                y_offset += 35

        # Apply rotation if specified
        if rotation != 0:
            center = (width // 2, height // 2)
            matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)
            image = cv2.warpAffine(image, matrix, (width, height),
                                  borderValue=(255, 255, 255))

        return image

    return _create_image


@pytest.fixture
def clean_handwritten_image(create_test_image, sample_text_with_pii):
    """Create a clean test image with PII text."""
    return create_test_image(sample_text_with_pii)


@pytest.fixture
def tilted_image(create_test_image, sample_text_with_pii):
    """Create a tilted test image."""
    return create_test_image(sample_text_with_pii, rotation=8)
