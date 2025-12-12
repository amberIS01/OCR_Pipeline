"""Tests for PII detection module."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pii import PIIDetector, PIIType, RegexPatternDetector
from config import PIIConfig


class TestRegexPatternDetector:
    """Tests for regex-based PII detection."""

    @pytest.fixture
    def detector(self):
        return RegexPatternDetector()

    def test_detect_phone_number_us_format(self, detector):
        """Test US phone number detection."""
        text = "Call me at (555) 123-4567"
        entities = detector.detect(text)

        phone_entities = [e for e in entities if e.entity_type == PIIType.PHONE_NUMBER]
        assert len(phone_entities) >= 1
        assert "(555) 123-4567" in phone_entities[0].text

    def test_detect_phone_number_dashes(self, detector):
        """Test phone with dashes."""
        text = "Phone: 555-123-4567"
        entities = detector.detect(text)

        phone_entities = [e for e in entities if e.entity_type == PIIType.PHONE_NUMBER]
        assert len(phone_entities) >= 1

    def test_detect_email(self, detector):
        """Test email detection."""
        text = "Contact: john.doe@example.com for info"
        entities = detector.detect(text)

        email_entities = [e for e in entities if e.entity_type == PIIType.EMAIL_ADDRESS]
        assert len(email_entities) == 1
        assert email_entities[0].text == "john.doe@example.com"

    def test_detect_ssn(self, detector):
        """Test SSN detection."""
        text = "SSN: 123-45-6789"
        entities = detector.detect(text)

        ssn_entities = [e for e in entities if e.entity_type == PIIType.US_SSN]
        assert len(ssn_entities) >= 1

    def test_detect_date_slash_format(self, detector):
        """Test date detection with slashes."""
        text = "DOB: 03/15/1985"
        entities = detector.detect(text)

        date_entities = [e for e in entities if e.entity_type == PIIType.DATE_TIME]
        assert len(date_entities) >= 1

    def test_detect_patient_id(self, detector):
        """Test patient ID detection."""
        text = "MRN: 123456789"
        entities = detector.detect(text)

        patient_entities = [e for e in entities if e.entity_type == PIIType.PATIENT_ID]
        assert len(patient_entities) >= 1

    def test_detect_credit_card(self, detector):
        """Test credit card detection."""
        text = "Card: 4111-1111-1111-1111"
        entities = detector.detect(text)

        cc_entities = [e for e in entities if e.entity_type == PIIType.CREDIT_CARD]
        assert len(cc_entities) >= 1

    def test_no_false_positives_normal_text(self, detector):
        """Test that normal text doesn't trigger false positives."""
        text = "The patient feels better today. Temperature is normal."
        entities = detector.detect(text)

        # Should not detect random PII in normal medical text
        assert len(entities) == 0


class TestPIIDetector:
    """Tests for main PII detector."""

    @pytest.fixture
    def detector(self):
        config = PIIConfig(use_presidio=False)  # Use only regex for predictable tests
        return PIIDetector(config)

    def test_detect_multiple_entities(self, detector, sample_text_with_pii):
        """Test detection of multiple PII types."""
        result = detector.detect(sample_text_with_pii)

        assert len(result.entities) > 0
        entity_types = result.get_entity_types()

        # Should find multiple types
        assert len(entity_types) >= 3

    def test_detect_returns_positions(self, detector):
        """Test that detection returns correct positions."""
        text = "Email: test@example.com"
        result = detector.detect(text)

        email_entities = result.get_entities_by_type(PIIType.EMAIL_ADDRESS)
        assert len(email_entities) == 1

        entity = email_entities[0]
        assert entity.start >= 0
        assert entity.end > entity.start
        assert text[entity.start:entity.end] == entity.text

    def test_redact_text(self, detector):
        """Test text redaction."""
        text = "Call (555) 123-4567 for appointment"
        result = detector.detect(text)
        redacted = detector.redact_text(text, result.entities)

        assert "(555) 123-4567" not in redacted
        assert "[PHONE_NUMBER]" in redacted

    def test_confidence_threshold(self):
        """Test confidence threshold filtering."""
        config = PIIConfig(use_presidio=False, confidence_threshold=0.9)
        detector = PIIDetector(config)

        text = "Phone: 555-1234"  # 7-digit has lower confidence
        result = detector.detect(text)

        # High threshold should filter out low-confidence matches
        # (7-digit phone has 0.6 confidence)
        phone_entities = result.get_entities_by_type(PIIType.PHONE_NUMBER)
        assert len(phone_entities) == 0

    def test_empty_text(self, detector):
        """Test handling of empty text."""
        result = detector.detect("")
        assert len(result.entities) == 0
        assert result.original_text == ""

    def test_to_dict(self, detector, sample_text_with_pii):
        """Test conversion to dictionary."""
        result = detector.detect(sample_text_with_pii)
        result_dict = result.to_dict()

        assert 'original_text' in result_dict
        assert 'entities' in result_dict
        assert 'entity_count' in result_dict
        assert isinstance(result_dict['entities'], list)
