#!/usr/bin/env python3
"""
OCR + PII Extraction Pipeline CLI

Usage:
    python main.py <input_image_or_directory> [options]

Examples:
    python main.py samples/document.jpeg
    python main.py samples/ --output ./results
    python main.py image.jpg --no-redaction --verbose
"""

import argparse
import logging
import sys
from pathlib import Path

from config import PipelineConfig, PreprocessingConfig, OCRConfig, PIIConfig
from src.pipeline import OCRPIIPipeline


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='OCR + PII Extraction Pipeline for Handwritten Documents',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process single image
    python main.py samples/prescription.jpeg

    # Process directory of images
    python main.py samples/ --output ./results

    # Process with custom options
    python main.py image.jpg --no-redaction --verbose --no-gpu
        """
    )

    parser.add_argument(
        'input',
        type=Path,
        help='Input image file or directory containing images'
    )

    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('./output'),
        help='Output directory for results (default: ./output)'
    )

    parser.add_argument(
        '--no-redaction',
        action='store_true',
        help='Skip generating redacted images'
    )

    parser.add_argument(
        '--no-deskew',
        action='store_true',
        help='Skip deskew correction'
    )

    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Disable GPU acceleration'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )

    parser.add_argument(
        '--save-intermediate',
        action='store_true',
        help='Save intermediate preprocessed images'
    )

    parser.add_argument(
        '--confidence-threshold',
        type=float,
        default=0.5,
        help='Minimum confidence for PII detection (default: 0.5)'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)

    # Validate input
    if not args.input.exists():
        logger.error(f"Input not found: {args.input}")
        sys.exit(1)

    # Build configuration
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            deskew_enabled=not args.no_deskew
        ),
        ocr=OCRConfig(
            use_gpu=not args.no_gpu
        ),
        pii=PIIConfig(
            confidence_threshold=args.confidence_threshold
        ),
        output_dir=args.output,
        save_intermediate=args.save_intermediate,
        generate_redacted=not args.no_redaction
    )

    # Initialize pipeline
    logger.info("Initializing OCR + PII Pipeline...")
    try:
        pipeline = OCRPIIPipeline(config)
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        sys.exit(1)

    # Collect input images
    if args.input.is_dir():
        logger.info(f"Processing directory: {args.input}")
        results = pipeline.process_directory(args.input)
    else:
        logger.info(f"Processing file: {args.input}")
        results = [pipeline.process(args.input)]

    # Print summary
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)

    total_entities = 0
    for result in results:
        if result.metadata.get("error"):
            print(f"\n[ERROR] {result.input_path.name}: {result.metadata['error']}")
        else:
            print(f"\n{result.summary()}")
            total_entities += len(result.pii_entities)

            # Print detected entities
            if result.pii_entities:
                print("\nDetected PII:")
                for entity in result.pii_entities:
                    print(f"  - [{entity.entity_type.value}] \"{entity.text}\" "
                          f"(confidence: {entity.confidence:.2f})")

    print("\n" + "-" * 60)
    print(f"Total images processed: {len(results)}")
    print(f"Total PII entities found: {total_entities}")
    print(f"Output directory: {args.output}")
    print("-" * 60)

    return 0


if __name__ == '__main__':
    sys.exit(main())
