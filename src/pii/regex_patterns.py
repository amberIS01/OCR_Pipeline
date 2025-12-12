"""Regex-based PII detection patterns."""

import re
from typing import List, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class PIIType(Enum):
    """Types of PII that can be detected."""
    PERSON = "PERSON"
    PHONE_NUMBER = "PHONE_NUMBER"
    EMAIL_ADDRESS = "EMAIL_ADDRESS"
    DATE_TIME = "DATE_TIME"
    US_SSN = "US_SSN"
    LOCATION = "LOCATION"
    MEDICAL_LICENSE = "MEDICAL_LICENSE"
    CREDIT_CARD = "CREDIT_CARD"
    US_DRIVER_LICENSE = "US_DRIVER_LICENSE"
    PATIENT_ID = "PATIENT_ID"
    PRESCRIPTION_ID = "PRESCRIPTION_ID"
    ADDRESS = "ADDRESS"
    IP_ADDRESS = "IP_ADDRESS"


@dataclass
class PIIEntity:
    """Detected PII entity."""
    entity_type: PIIType
    text: str
    start: int
    end: int
    confidence: float
    source: str  # "presidio", "spacy", "regex"

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            'entity_type': self.entity_type.value,
            'text': self.text,
            'start': self.start,
            'end': self.end,
            'confidence': self.confidence,
            'source': self.source
        }


class RegexPatternDetector:
    """Regex-based PII detection for structured patterns."""

    def __init__(self):
        """Initialize regex pattern detector."""
        self.patterns = self._build_patterns()

    def _build_patterns(self) -> dict:
        """
        Build regex patterns for different PII types.

        Returns:
            Dictionary mapping PIIType to list of (pattern, confidence) tuples
        """
        return {
            PIIType.PHONE_NUMBER: [
                # US phone formats
                (r'\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', 0.9),
                (r'\b\d{3}[-.\s]\d{4}\b', 0.6),  # 7-digit local
                (r'\b1[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b', 0.95),  # 1-800 style
            ],
            PIIType.EMAIL_ADDRESS: [
                (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 0.95),
            ],
            PIIType.US_SSN: [
                (r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b', 0.85),
                (r'\bSSN[:.\s]*\d{3}[-\s]?\d{2}[-\s]?\d{4}\b', 0.95),
            ],
            PIIType.DATE_TIME: [
                # MM/DD/YYYY or MM-DD-YYYY
                (r'\b(?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])[/\-](?:19|20)?\d{2}\b', 0.8),
                # DD/MM/YYYY (common in medical)
                (r'\b(?:0?[1-9]|[12]\d|3[01])[/\-](?:0?[1-9]|1[0-2])[/\-](?:19|20)?\d{2}\b', 0.75),
                # Month name formats
                (r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)[.,]?\s+\d{1,2}[,.]?\s+\d{4}\b', 0.9),
                # DOB prefix
                (r'\b(?:DOB|Date of Birth|Birth Date)[:.\s]*[\d/\-]+\b', 0.95),
            ],
            PIIType.CREDIT_CARD: [
                # 16 digits with optional separators
                (r'\b(?:\d{4}[-\s]?){3}\d{4}\b', 0.8),
                # Visa, MC, Amex patterns
                (r'\b4\d{3}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', 0.9),  # Visa
                (r'\b5[1-5]\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', 0.9),  # MC
                (r'\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b', 0.9),  # Amex
            ],
            PIIType.ADDRESS: [
                # Street address
                (r'\b\d{1,5}\s+(?:[A-Z][a-z]+\s?)+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way|Place|Pl|Circle|Cir)\.?\b', 0.8),
                # City, State ZIP
                (r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b', 0.85),
                # PO Box
                (r'\bP\.?O\.?\s*Box\s+\d+\b', 0.9),
            ],
            PIIType.PATIENT_ID: [
                (r'\bPT[-\s]?\d{6,10}\b', 0.85),
                (r'\bPatient\s*(?:ID|#|No\.?)[:.\s]*(\d{6,10})\b', 0.9),
                (r'\bMRN[:.\s]*\d{6,12}\b', 0.95),
                (r'\bMedical\s*Record\s*(?:#|Number)?[:.\s]*[A-Z0-9]{6,12}\b', 0.9),
            ],
            PIIType.PRESCRIPTION_ID: [
                (r'\bRx\s*#?[:.\s]*\d{6,12}\b', 0.9),
                (r'\bPrescription\s*(?:#|ID)?[:.\s]*\d{6,12}\b', 0.9),
                (r'\b[A-Z]{2}\d{7}\b', 0.7),  # DEA number format
            ],
            PIIType.MEDICAL_LICENSE: [
                (r'\bNPI[:.\s]*\d{10}\b', 0.95),
                (r'\bDEA[:.\s]*[A-Z]{2}\d{7}\b', 0.95),
                (r'\bLicense\s*(?:#|No\.?)?[:.\s]*[A-Z0-9]{6,12}\b', 0.8),
            ],
            PIIType.IP_ADDRESS: [
                (r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b', 0.95),
            ],
        }

    def detect(self, text: str) -> List[PIIEntity]:
        """
        Apply all regex patterns and return matches.

        Args:
            text: Input text to search

        Returns:
            List of detected PII entities
        """
        entities = []

        for entity_type, patterns in self.patterns.items():
            for pattern, confidence in patterns:
                try:
                    for match in re.finditer(pattern, text, re.IGNORECASE):
                        entity = PIIEntity(
                            entity_type=entity_type,
                            text=match.group(),
                            start=match.start(),
                            end=match.end(),
                            confidence=confidence,
                            source="regex"
                        )
                        entities.append(entity)
                except re.error as e:
                    logger.warning(f"Regex error for {entity_type}: {e}")

        logger.debug(f"Regex detector found {len(entities)} entities")
        return entities

    def detect_specific(self, text: str, entity_types: List[PIIType]) -> List[PIIEntity]:
        """
        Detect only specific types of PII.

        Args:
            text: Input text
            entity_types: List of PII types to detect

        Returns:
            List of detected PII entities
        """
        entities = []

        for entity_type in entity_types:
            if entity_type not in self.patterns:
                continue

            for pattern, confidence in self.patterns[entity_type]:
                try:
                    for match in re.finditer(pattern, text, re.IGNORECASE):
                        entity = PIIEntity(
                            entity_type=entity_type,
                            text=match.group(),
                            start=match.start(),
                            end=match.end(),
                            confidence=confidence,
                            source="regex"
                        )
                        entities.append(entity)
                except re.error as e:
                    logger.warning(f"Regex error for {entity_type}: {e}")

        return entities

    def add_custom_pattern(self, entity_type: PIIType, pattern: str,
                          confidence: float = 0.8):
        """
        Add a custom regex pattern.

        Args:
            entity_type: Type of PII this pattern detects
            pattern: Regex pattern string
            confidence: Confidence score for matches
        """
        if entity_type not in self.patterns:
            self.patterns[entity_type] = []

        self.patterns[entity_type].append((pattern, confidence))
        logger.info(f"Added custom pattern for {entity_type.value}")
