#!/usr/bin/env python3
"""
Create sample handwritten-style test images for the OCR pipeline.

This creates synthetic images with text that simulates handwritten documents
for testing the pipeline without requiring actual handwritten samples.
"""

import cv2
import numpy as np
from pathlib import Path
import random


def create_handwritten_style_image(
    text_lines: list,
    width: int = 800,
    height: int = 600,
    rotation: float = 0,
    add_noise: bool = True,
    output_path: Path = None
) -> np.ndarray:
    """
    Create a test image that simulates a handwritten document.

    Args:
        text_lines: List of text lines to add
        width: Image width
        height: Image height
        rotation: Rotation angle in degrees
        add_noise: Whether to add slight noise
        output_path: Optional path to save the image

    Returns:
        Generated image as numpy array
    """
    # Create off-white background (like paper)
    image = np.ones((height, width, 3), dtype=np.uint8) * 250

    # Add slight texture/noise to background
    if add_noise:
        noise = np.random.randint(-5, 5, (height, width, 3), dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Use different fonts to simulate handwriting variation
    fonts = [
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,  # Cursive-like
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
    ]

    y_offset = 50
    line_spacing = 40

    for line in text_lines:
        if not line.strip():
            y_offset += line_spacing // 2
            continue

        # Randomize font and size slightly for natural look
        font = random.choice(fonts)
        font_scale = random.uniform(0.6, 0.8)
        thickness = random.choice([1, 2])

        # Slightly vary x position
        x_offset = random.randint(20, 40)

        # Dark blue/black color (like pen)
        color = (random.randint(0, 30), random.randint(0, 30), random.randint(0, 50))

        cv2.putText(image, line, (x_offset, y_offset), font,
                   font_scale, color, thickness, cv2.LINE_AA)

        y_offset += line_spacing

    # Apply slight rotation if specified
    if rotation != 0:
        center = (width // 2, height // 2)
        matrix = cv2.getRotationMatrix2D(center, rotation, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height),
                              borderValue=(250, 250, 250))

    # Add slight blur to simulate scan/photo
    image = cv2.GaussianBlur(image, (3, 3), 0.5)

    if output_path:
        cv2.imwrite(str(output_path), image)
        print(f"Created: {output_path}")

    return image


def create_sample_images():
    """Create sample test images."""
    samples_dir = Path(__file__).parent / "samples"
    samples_dir.mkdir(exist_ok=True)

    # Sample 1: Medical prescription/note
    prescription_lines = [
        "Patient: John A. Smith",
        "DOB: 03/15/1985",
        "Date: 12/10/2024",
        "",
        "Chief Complaint: Chest pain",
        "Phone: (555) 123-4567",
        "",
        "Diagnosis: Mild angina",
        "MRN: PT-123456789",
        "",
        "Rx: Aspirin 81mg daily",
        "    Nitroglycerin PRN",
        "",
        "Follow-up: 2 weeks",
        "Dr. Jane Wilson, MD"
    ]

    create_handwritten_style_image(
        prescription_lines,
        width=700,
        height=550,
        rotation=0,
        output_path=samples_dir / "sample1_prescription.jpeg"
    )

    # Sample 2: Patient intake form (slightly tilted)
    intake_lines = [
        "PATIENT INTAKE FORM",
        "",
        "Name: Sarah Johnson",
        "Address: 456 Oak Avenue",
        "         Springfield, IL 62702",
        "Phone: 555-987-6543",
        "Email: sarah.j@email.com",
        "SSN: 987-65-4321",
        "",
        "Emergency Contact:",
        "Mike Johnson: (555) 111-2222",
        "",
        "Insurance ID: INS123456789",
        "Group #: GRP-5678"
    ]

    create_handwritten_style_image(
        intake_lines,
        width=700,
        height=600,
        rotation=5,  # Slightly tilted
        output_path=samples_dir / "sample2_intake.jpeg"
    )

    # Sample 3: Doctor's notes (more tilted, messier)
    notes_lines = [
        "Progress Notes - 12/11/2024",
        "",
        "Pt: Robert Chen, MRN: 987654321",
        "CC: Follow-up for diabetes",
        "",
        "Assessment:",
        "- A1C improved to 7.2%",
        "- BP: 128/82",
        "- Weight: 185 lbs",
        "",
        "Plan:",
        "- Continue Metformin 1000mg",
        "- Rx #RX-2024-789456",
        "- Labs in 3 months",
        "",
        "NPI: 1234567890"
    ]

    create_handwritten_style_image(
        notes_lines,
        width=650,
        height=600,
        rotation=-3,  # Tilted other direction
        add_noise=True,
        output_path=samples_dir / "sample3_notes.jpeg"
    )

    print(f"\nCreated {len(list(samples_dir.glob('*.jpeg')))} sample images in {samples_dir}")


if __name__ == "__main__":
    create_sample_images()
