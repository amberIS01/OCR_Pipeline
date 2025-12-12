#!/usr/bin/env python3
"""
Quick demo of the OCR + PII Extraction Pipeline.

This script demonstrates the pipeline capabilities using sample images.
Run this after installing dependencies to see the pipeline in action.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import PipelineConfig, PreprocessingConfig, OCRConfig, PIIConfig


def run_demo():
    """Run a demonstration of the pipeline."""
    print("=" * 60)
    print("OCR + PII EXTRACTION PIPELINE DEMO")
    print("=" * 60)

    # Check for sample images
    samples_dir = Path(__file__).parent / "samples"
    if not samples_dir.exists() or not list(samples_dir.glob("*.jpeg")):
        print("\nNo sample images found. Creating samples...")
        from create_sample import create_sample_images
        create_sample_images()

    # Find sample images
    sample_images = list(samples_dir.glob("*.jpeg")) + list(samples_dir.glob("*.jpg"))

    if not sample_images:
        print("ERROR: No sample images available.")
        return 1

    print(f"\nFound {len(sample_images)} sample image(s)")

    # Configure pipeline
    output_dir = Path(__file__).parent / "output"
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            deskew_enabled=True,
            contrast_enhance=True
        ),
        ocr=OCRConfig(
            use_gpu=False  # Use CPU for demo
        ),
        pii=PIIConfig(
            use_presidio=False,  # Use regex-only for faster demo
            confidence_threshold=0.5
        ),
        output_dir=output_dir,
        save_intermediate=True,
        generate_redacted=True
    )

    # Import and initialize pipeline
    print("\nInitializing pipeline...")
    try:
        from src.pipeline import OCRPIIPipeline
        pipeline = OCRPIIPipeline(config)
    except ImportError as e:
        print(f"\nERROR: Missing dependencies. Please run:")
        print("  pip install -r requirements.txt")
        print(f"\nDetails: {e}")
        return 1

    # Process each sample
    print("\n" + "-" * 60)
    for i, image_path in enumerate(sample_images, 1):
        print(f"\n[{i}/{len(sample_images)}] Processing: {image_path.name}")
        print("-" * 40)

        try:
            result = pipeline.process(image_path)

            print(f"\nExtracted Text ({len(result.cleaned_text.split())} words):")
            print("-" * 40)
            # Show first 500 chars of text
            preview = result.cleaned_text[:500]
            if len(result.cleaned_text) > 500:
                preview += "..."
            print(preview)

            print(f"\nDetected PII Entities ({len(result.pii_entities)}):")
            print("-" * 40)
            if result.pii_entities:
                for entity in result.pii_entities:
                    print(f"  [{entity.entity_type.value:20}] \"{entity.text}\" "
                          f"(confidence: {entity.confidence:.2f})")
            else:
                print("  No PII detected")

            if result.redacted_image_path:
                print(f"\nRedacted image saved to: {result.redacted_image_path}")

        except Exception as e:
            print(f"ERROR processing {image_path.name}: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print(f"\nOutput files saved to: {output_dir}")
    print("\nDirectory structure:")
    print(f"  {output_dir}/extracted_text/  - OCR text output")
    print(f"  {output_dir}/pii_reports/     - PII detection reports (JSON)")
    print(f"  {output_dir}/redacted_images/ - Images with PII redacted")
    print(f"  {output_dir}/preprocessed/    - Preprocessed images")

    return 0


def demo_text_only():
    """Quick demo of PII detection on text (no OCR needed)."""
    print("=" * 60)
    print("PII DETECTION DEMO (Text Only)")
    print("=" * 60)

    from src.pii import PIIDetector
    from config import PIIConfig

    # Sample medical document text
    sample_text = """
    Patient Name: John A. Smith
    Date of Birth: 03/15/1985
    Phone: (555) 123-4567
    Email: john.smith@email.com
    Address: 123 Main Street, Springfield, IL 62701
    Medical Record Number: MRN: 123456789
    Social Security: 123-45-6789

    Chief Complaint: Patient presents with chest pain radiating to left arm.

    Prescription:
    Rx #RX-2024-123456
    Aspirin 81mg - Take daily
    Nitroglycerin 0.4mg SL PRN chest pain

    Insurance Member ID: INS-9876543210
    NPI: 1234567890

    Follow-up appointment scheduled for 01/15/2025.
    """

    print("\nInput Text:")
    print("-" * 40)
    print(sample_text)

    # Initialize detector (regex only for speed)
    config = PIIConfig(use_presidio=False, confidence_threshold=0.5)
    detector = PIIDetector(config)

    # Detect PII
    result = detector.detect(sample_text)

    print("\nDetected PII Entities:")
    print("-" * 40)

    # Group by type
    by_type = {}
    for entity in result.entities:
        type_name = entity.entity_type.value
        if type_name not in by_type:
            by_type[type_name] = []
        by_type[type_name].append(entity)

    for type_name, entities in sorted(by_type.items()):
        print(f"\n{type_name}:")
        for entity in entities:
            print(f"  - \"{entity.text}\" (confidence: {entity.confidence:.2f})")

    # Show redacted text
    print("\nRedacted Text:")
    print("-" * 40)
    redacted = detector.redact_text(sample_text, result.entities)
    print(redacted)

    print("\n" + "=" * 60)
    print(f"Total PII entities found: {len(result.entities)}")
    print(f"Entity types: {', '.join(sorted(by_type.keys()))}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OCR + PII Pipeline Demo")
    parser.add_argument('--text-only', action='store_true',
                       help='Run PII detection demo on text only (no OCR)')
    args = parser.parse_args()

    if args.text_only:
        demo_text_only()
    else:
        sys.exit(run_demo())
