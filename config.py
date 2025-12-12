"""Configuration module for OCR + PII Extraction Pipeline."""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class PreprocessingConfig:
    """Configuration for image preprocessing."""
    resize_max_dimension: int = 2000
    deskew_enabled: bool = True
    deskew_max_angle: float = 15.0
    denoise_strength: int = 10
    binarization_method: str = "adaptive"  # "otsu", "adaptive", "sauvola"
    contrast_enhance: bool = True


@dataclass
class OCRConfig:
    """Configuration for OCR engine."""
    engine: str = "easyocr"  # "easyocr", "trocr"
    trocr_model: str = "microsoft/trocr-base-handwritten"
    easyocr_languages: List[str] = field(default_factory=lambda: ["en"])
    confidence_threshold: float = 0.5
    use_gpu: bool = True


@dataclass
class PIIConfig:
    """Configuration for PII detection."""
    enabled_entities: List[str] = field(default_factory=lambda: [
        "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS",
        "DATE_TIME", "LOCATION", "MEDICAL_LICENSE",
        "US_SSN", "CREDIT_CARD", "US_DRIVER_LICENSE",
        "PATIENT_ID", "PRESCRIPTION_ID"
    ])
    spacy_model: str = "en_core_web_sm"
    use_presidio: bool = True
    custom_regex_enabled: bool = True
    confidence_threshold: float = 0.5


@dataclass
class PipelineConfig:
    """Main pipeline configuration."""
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    pii: PIIConfig = field(default_factory=PIIConfig)
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    save_intermediate: bool = True
    generate_redacted: bool = True

    def __post_init__(self):
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
