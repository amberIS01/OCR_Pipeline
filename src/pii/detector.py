"""Main PII detection orchestrator."""

from dataclasses import dataclass, field
from typing import List, Optional, Set
import logging

from .regex_patterns import PIIType, PIIEntity, RegexPatternDetector

logger = logging.getLogger(__name__)

# Check for optional dependencies
try:
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not available, using regex-only PII detection")

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not available")


@dataclass
class PIIDetectionResult:
    """Result of PII detection on text."""
    original_text: str
    entities: List[PIIEntity] = field(default_factory=list)
    redacted_text: Optional[str] = None

    def get_entity_types(self) -> Set[str]:
        """Get unique entity types found."""
        return {e.entity_type.value for e in self.entities}

    def get_entities_by_type(self, entity_type: PIIType) -> List[PIIEntity]:
        """Get all entities of a specific type."""
        return [e for e in self.entities if e.entity_type == entity_type]

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            'original_text': self.original_text,
            'entities': [e.to_dict() for e in self.entities],
            'redacted_text': self.redacted_text,
            'entity_count': len(self.entities),
            'entity_types': list(self.get_entity_types())
        }


class PIIDetector:
    """Main PII detection class combining multiple detection methods."""

    def __init__(self, config: 'PIIConfig' = None):
        """
        Initialize PII detector.

        Args:
            config: PII detection configuration
        """
        from config import PIIConfig
        self.config = config or PIIConfig()

        # Initialize regex detector (always available)
        self.regex_detector = RegexPatternDetector()

        # Initialize Presidio if available and configured
        self.presidio_engine = None
        if PRESIDIO_AVAILABLE and self.config.use_presidio:
            self._init_presidio()

        logger.info(f"PII Detector initialized (Presidio: {self.presidio_engine is not None})")

    def _init_presidio(self):
        """Initialize Presidio analyzer engine."""
        try:
            # Configure NLP engine (spaCy)
            nlp_config = {
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": self.config.spacy_model}]
            }

            try:
                nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()
            except Exception as e:
                logger.warning(f"Failed to load spaCy model {self.config.spacy_model}: {e}")
                logger.info("Attempting to download spaCy model...")
                import subprocess
                subprocess.run(["python", "-m", "spacy", "download", self.config.spacy_model],
                             check=True, capture_output=True)
                nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()

            # Create registry with predefined recognizers
            registry = RecognizerRegistry()
            registry.load_predefined_recognizers()

            # Add custom medical recognizers
            from .custom_recognizers import get_medical_recognizers
            for recognizer in get_medical_recognizers():
                registry.add_recognizer(recognizer)

            self.presidio_engine = AnalyzerEngine(
                nlp_engine=nlp_engine,
                registry=registry
            )

            logger.info("Presidio analyzer engine initialized")

        except Exception as e:
            logger.error(f"Failed to initialize Presidio: {e}")
            self.presidio_engine = None

    def detect(self, text: str) -> PIIDetectionResult:
        """
        Run all detection methods and merge results.

        Args:
            text: Input text to analyze

        Returns:
            PIIDetectionResult with detected entities
        """
        if not text or not text.strip():
            return PIIDetectionResult(original_text=text, entities=[])

        entities = []

        # 1. Presidio detection (includes spaCy NER)
        if self.presidio_engine and self.config.use_presidio:
            presidio_entities = self._detect_with_presidio(text)
            entities.extend(presidio_entities)

        # 2. Regex-based detection
        if self.config.custom_regex_enabled:
            regex_entities = self.regex_detector.detect(text)
            entities.extend(regex_entities)

        # 3. Deduplicate and resolve overlaps
        entities = self._resolve_overlaps(entities)

        # 4. Filter by confidence threshold
        entities = [e for e in entities
                   if e.confidence >= self.config.confidence_threshold]

        # 5. Sort by position
        entities.sort(key=lambda e: e.start)

        logger.info(f"PII detection found {len(entities)} entities")

        return PIIDetectionResult(
            original_text=text,
            entities=entities
        )

    def _detect_with_presidio(self, text: str) -> List[PIIEntity]:
        """
        Run Presidio analysis.

        Args:
            text: Input text

        Returns:
            List of detected PII entities
        """
        try:
            # Map our entity types to Presidio entity types
            presidio_entities = [
                "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS",
                "DATE_TIME", "LOCATION", "US_SSN",
                "CREDIT_CARD", "US_DRIVER_LICENSE",
                "MEDICAL_LICENSE", "PATIENT_ID", "PRESCRIPTION_ID"
            ]

            results = self.presidio_engine.analyze(
                text=text,
                language="en",
                entities=presidio_entities
            )

            entities = []
            for r in results:
                try:
                    # Map Presidio entity type to our PIIType
                    entity_type = self._map_presidio_type(r.entity_type)
                    if entity_type:
                        entities.append(PIIEntity(
                            entity_type=entity_type,
                            text=text[r.start:r.end],
                            start=r.start,
                            end=r.end,
                            confidence=r.score,
                            source="presidio"
                        ))
                except (KeyError, ValueError) as e:
                    logger.debug(f"Skipping unknown entity type: {r.entity_type}")

            return entities

        except Exception as e:
            logger.error(f"Presidio detection failed: {e}")
            return []

    def _map_presidio_type(self, presidio_type: str) -> Optional[PIIType]:
        """
        Map Presidio entity type to our PIIType enum.

        Args:
            presidio_type: Presidio entity type string

        Returns:
            Corresponding PIIType or None
        """
        mapping = {
            "PERSON": PIIType.PERSON,
            "PHONE_NUMBER": PIIType.PHONE_NUMBER,
            "EMAIL_ADDRESS": PIIType.EMAIL_ADDRESS,
            "DATE_TIME": PIIType.DATE_TIME,
            "LOCATION": PIIType.LOCATION,
            "US_SSN": PIIType.US_SSN,
            "CREDIT_CARD": PIIType.CREDIT_CARD,
            "US_DRIVER_LICENSE": PIIType.US_DRIVER_LICENSE,
            "MEDICAL_LICENSE": PIIType.MEDICAL_LICENSE,
            "PATIENT_ID": PIIType.PATIENT_ID,
            "PRESCRIPTION_ID": PIIType.PRESCRIPTION_ID,
            "NRP": PIIType.PERSON,  # Nationality/Religion/Political group
            "IP_ADDRESS": PIIType.IP_ADDRESS,
        }
        return mapping.get(presidio_type)

    def _resolve_overlaps(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """
        Resolve overlapping entity detections.

        Keeps the entity with highest confidence when overlaps occur.

        Args:
            entities: List of detected entities

        Returns:
            Deduplicated list of entities
        """
        if not entities:
            return []

        # Sort by start position, then by confidence (descending)
        sorted_entities = sorted(entities, key=lambda e: (e.start, -e.confidence))

        resolved = []
        for entity in sorted_entities:
            # Check if this entity overlaps with any already kept
            overlaps = False
            for kept in resolved:
                # Check for overlap
                if (entity.start < kept.end and entity.end > kept.start):
                    overlaps = True
                    # If new entity has higher confidence and same type, replace
                    if (entity.confidence > kept.confidence and
                        entity.entity_type == kept.entity_type):
                        resolved.remove(kept)
                        resolved.append(entity)
                    break

            if not overlaps:
                resolved.append(entity)

        return resolved

    def redact_text(self, text: str, entities: List[PIIEntity] = None,
                    replacement: str = "[REDACTED]") -> str:
        """
        Redact PII from text.

        Args:
            text: Original text
            entities: List of entities to redact (or detect if None)
            replacement: Replacement string for PII

        Returns:
            Redacted text
        """
        if entities is None:
            result = self.detect(text)
            entities = result.entities

        if not entities:
            return text

        # Sort by position (descending) to replace from end
        sorted_entities = sorted(entities, key=lambda e: e.start, reverse=True)

        redacted = text
        for entity in sorted_entities:
            type_label = f"[{entity.entity_type.value}]"
            redacted = redacted[:entity.start] + type_label + redacted[entity.end:]

        return redacted

    def get_supported_entities(self) -> List[str]:
        """Get list of supported entity types."""
        return [e.value for e in PIIType]
