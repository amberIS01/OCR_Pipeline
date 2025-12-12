"""Main OCR + PII Extraction Pipeline."""

import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import cv2

from .preprocessing import ImageLoader, DeskewProcessor, ImageEnhancer, Binarizer
from .ocr import EasyOCREngine, OCROutput
from .cleaning import TextCleaner
from .pii import PIIDetector, PIIEntity, PIIDetectionResult
from .redaction import ImageRedactor

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result from processing a single image."""
    input_path: Path
    extracted_text: str
    cleaned_text: str
    pii_entities: List[PIIEntity]
    redacted_image_path: Optional[Path] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            'input_path': str(self.input_path),
            'extracted_text': self.extracted_text,
            'cleaned_text': self.cleaned_text,
            'pii_entities': [e.to_dict() for e in self.pii_entities],
            'redacted_image_path': str(self.redacted_image_path) if self.redacted_image_path else None,
            'metadata': self.metadata
        }

    def summary(self) -> str:
        """Get a summary of the result."""
        entity_types = set(e.entity_type.value for e in self.pii_entities)
        return (
            f"File: {self.input_path.name}\n"
            f"Words extracted: {len(self.cleaned_text.split())}\n"
            f"PII entities found: {len(self.pii_entities)}\n"
            f"Entity types: {', '.join(entity_types) if entity_types else 'None'}"
        )


class OCRPIIPipeline:
    """Main pipeline orchestrating OCR and PII extraction."""

    def __init__(self, config: 'PipelineConfig'):
        """
        Initialize the pipeline.

        Args:
            config: Pipeline configuration
        """
        from config import PipelineConfig
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Initialize preprocessing components
        self.loader = ImageLoader(config.preprocessing.resize_max_dimension)
        self.deskewer = DeskewProcessor(config.preprocessing.deskew_max_angle)
        self.enhancer = ImageEnhancer(
            config.preprocessing.denoise_strength,
            config.preprocessing.contrast_enhance
        )
        self.binarizer = Binarizer(config.preprocessing.binarization_method)

        # Initialize OCR engine
        self.ocr_engine = EasyOCREngine(
            languages=config.ocr.easyocr_languages,
            use_gpu=config.ocr.use_gpu,
            confidence_threshold=config.ocr.confidence_threshold
        )

        # Initialize text cleaner
        self.text_cleaner = TextCleaner()

        # Initialize PII detector
        self.pii_detector = PIIDetector(config.pii)

        # Initialize redactor
        self.redactor = ImageRedactor(
            redaction_method="solid"
        ) if config.generate_redacted else None

        # Setup output directories
        self._setup_output_dirs()

        self.logger.info("OCR PII Pipeline initialized")

    def _setup_output_dirs(self):
        """Create output directory structure."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        (self.config.output_dir / "extracted_text").mkdir(exist_ok=True)
        (self.config.output_dir / "pii_reports").mkdir(exist_ok=True)
        if self.config.generate_redacted:
            (self.config.output_dir / "redacted_images").mkdir(exist_ok=True)
        if self.config.save_intermediate:
            (self.config.output_dir / "preprocessed").mkdir(exist_ok=True)

    def process(self, image_path: Path) -> PipelineResult:
        """
        Run complete pipeline on a single image.

        Args:
            image_path: Path to input image

        Returns:
            PipelineResult with extracted text and PII entities
        """
        image_path = Path(image_path)
        self.logger.info(f"Processing: {image_path}")

        metadata = {"stages": {}, "image_info": {}}

        try:
            # Stage 1: Load image
            image = self.loader.load(image_path)
            image_info = self.loader.validate(image)
            metadata["image_info"] = image_info
            metadata["stages"]["load"] = {"status": "success", "shape": image.shape[:2]}

            # Stage 2: Preprocessing
            image, preprocess_meta = self._preprocess(image)
            metadata["stages"]["preprocessing"] = preprocess_meta

            # Save preprocessed image if configured
            if self.config.save_intermediate:
                preprocessed_path = self.config.output_dir / "preprocessed" / f"prep_{image_path.name}"
                cv2.imwrite(str(preprocessed_path), image)
                metadata["stages"]["preprocessing"]["saved_to"] = str(preprocessed_path)

            # Stage 3: OCR
            ocr_result = self.ocr_engine.recognize(image)
            raw_text = ocr_result.full_text
            metadata["stages"]["ocr"] = {
                "status": "success",
                "engine": "easyocr",
                "word_count": len(ocr_result.word_results),
                "line_count": len(ocr_result.line_results)
            }

            # Stage 4: Text Cleaning
            cleaned_text = self.text_cleaner.clean(raw_text)
            metadata["stages"]["cleaning"] = {"status": "success"}

            # Stage 5: PII Detection
            pii_result = self.pii_detector.detect(cleaned_text)
            metadata["stages"]["pii_detection"] = {
                "status": "success",
                "entities_found": len(pii_result.entities),
                "entity_types": list(pii_result.get_entity_types())
            }

            # Stage 6: Redaction (Optional)
            redacted_path = None
            if self.config.generate_redacted and self.redactor and pii_result.entities:
                redacted_image = self.redactor.redact_from_word_results(
                    image,
                    pii_result.entities,
                    ocr_result.word_results
                )
                redacted_path = self.config.output_dir / "redacted_images" / f"redacted_{image_path.name}"
                cv2.imwrite(str(redacted_path), redacted_image)
                metadata["stages"]["redaction"] = {"status": "success", "path": str(redacted_path)}

            # Save outputs
            self._save_results(image_path, cleaned_text, pii_result)

            result = PipelineResult(
                input_path=image_path,
                extracted_text=raw_text,
                cleaned_text=cleaned_text,
                pii_entities=pii_result.entities,
                redacted_image_path=redacted_path,
                metadata=metadata
            )

            self.logger.info(f"Successfully processed {image_path.name}: "
                           f"{len(pii_result.entities)} PII entities found")

            return result

        except Exception as e:
            self.logger.error(f"Pipeline failed for {image_path}: {e}")
            raise

    def _preprocess(self, image) -> tuple:
        """
        Apply preprocessing pipeline.

        Args:
            image: Input image

        Returns:
            Tuple of (processed_image, metadata)
        """
        metadata = {}

        # Deskew
        if self.config.preprocessing.deskew_enabled:
            image, angle = self.deskewer.deskew(image)
            metadata["deskew"] = {"applied": True, "angle": angle}
        else:
            metadata["deskew"] = {"applied": False}

        # Enhance
        image = self.enhancer.enhance(image)
        metadata["enhance"] = {"applied": True}

        return image, metadata

    def _save_results(self, image_path: Path, text: str, pii_result: PIIDetectionResult):
        """
        Save extracted text and PII report.

        Args:
            image_path: Original image path
            text: Cleaned text
            pii_result: PII detection result
        """
        stem = image_path.stem

        # Save text
        text_path = self.config.output_dir / "extracted_text" / f"{stem}.txt"
        text_path.write_text(text, encoding='utf-8')

        # Save PII report as JSON
        report = {
            "source_file": str(image_path),
            "extracted_text": text,
            "entities": [e.to_dict() for e in pii_result.entities],
            "entity_count": len(pii_result.entities),
            "entity_types": list(pii_result.get_entity_types())
        }

        report_path = self.config.output_dir / "pii_reports" / f"{stem}_pii.json"
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

        self.logger.debug(f"Saved results to {text_path} and {report_path}")

    def process_batch(self, image_paths: List[Path]) -> List[PipelineResult]:
        """
        Process multiple images.

        Args:
            image_paths: List of image paths

        Returns:
            List of PipelineResults
        """
        results = []
        total = len(image_paths)

        for i, path in enumerate(image_paths, 1):
            self.logger.info(f"Processing {i}/{total}: {path.name}")
            try:
                result = self.process(path)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to process {path}: {e}")
                # Create error result
                results.append(PipelineResult(
                    input_path=path,
                    extracted_text="",
                    cleaned_text="",
                    pii_entities=[],
                    metadata={"error": str(e)}
                ))

        return results

    def process_directory(self, directory: Path,
                         extensions: List[str] = None) -> List[PipelineResult]:
        """
        Process all images in a directory.

        Args:
            directory: Directory path
            extensions: List of file extensions to process

        Returns:
            List of PipelineResults
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"Not a directory: {directory}")

        extensions = extensions or ['.jpeg', '.jpg', '.png']
        image_paths = []

        for ext in extensions:
            image_paths.extend(directory.glob(f"*{ext}"))
            image_paths.extend(directory.glob(f"*{ext.upper()}"))

        if not image_paths:
            self.logger.warning(f"No images found in {directory}")
            return []

        self.logger.info(f"Found {len(image_paths)} images in {directory}")
        return self.process_batch(image_paths)
