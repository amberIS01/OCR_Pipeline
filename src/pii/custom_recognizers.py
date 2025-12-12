"""Custom PII recognizers for medical documents."""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# Check if Presidio is available
try:
    from presidio_analyzer import PatternRecognizer, Pattern
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not available, custom recognizers disabled")


if PRESIDIO_AVAILABLE:

    class PatientIDRecognizer(PatternRecognizer):
        """Recognize patient ID patterns common in medical forms."""

        PATTERNS = [
            Pattern("PATIENT_ID_PREFIX", r"\bPT[-\s]?\d{6,10}\b", 0.85),
            Pattern("PATIENT_ID_LABELED", r"\bPatient\s*(?:ID|#|No\.?)[:.\s]*\d{6,10}\b", 0.9),
            Pattern("MRN_LABELED", r"\bMRN[:.\s]*\d{6,12}\b", 0.95),
            Pattern("MEDICAL_RECORD", r"\bMedical\s*Record\s*(?:#|Number)?[:.\s]*[A-Z0-9]{6,12}\b", 0.9),
        ]

        CONTEXT = ["patient", "medical", "record", "mrn", "id", "chart", "number"]

        def __init__(self):
            super().__init__(
                supported_entity="PATIENT_ID",
                patterns=self.PATTERNS,
                context=self.CONTEXT,
                supported_language="en"
            )


    class MedicalRecordNumberRecognizer(PatternRecognizer):
        """Recognize Medical Record Numbers."""

        PATTERNS = [
            Pattern("MRN_PATTERN", r"\b[A-Z]{2,3}[-]?\d{6,9}\b", 0.7),
            Pattern("MRN_NUMERIC", r"\bMRN\s*[:#]?\s*\d{7,10}\b", 0.9),
        ]

        CONTEXT = ["medical", "record", "number", "mrn", "chart", "file"]

        def __init__(self):
            super().__init__(
                supported_entity="MEDICAL_LICENSE",
                patterns=self.PATTERNS,
                context=self.CONTEXT,
                supported_language="en"
            )


    class DrugPrescriptionRecognizer(PatternRecognizer):
        """Recognize prescription-related identifiers."""

        PATTERNS = [
            Pattern("RX_NUMBER", r"\bRx\s*#?[:.\s]*\d{6,12}\b", 0.9),
            Pattern("PRESCRIPTION_ID", r"\bPrescription\s*(?:#|ID)?[:.\s]*\d{6,12}\b", 0.9),
            Pattern("DEA_NUMBER", r"\b[A-Z]{2}\d{7}\b", 0.85),
            Pattern("NDC_CODE", r"\b\d{5}-\d{4}-\d{2}\b", 0.9),  # National Drug Code
        ]

        CONTEXT = ["prescription", "rx", "medication", "drug", "dea", "pharmacy"]

        def __init__(self):
            super().__init__(
                supported_entity="PRESCRIPTION_ID",
                patterns=self.PATTERNS,
                context=self.CONTEXT,
                supported_language="en"
            )


    class HealthInsuranceRecognizer(PatternRecognizer):
        """Recognize health insurance identifiers."""

        PATTERNS = [
            Pattern("MEMBER_ID", r"\bMember\s*(?:ID|#)?[:.\s]*[A-Z0-9]{8,15}\b", 0.85),
            Pattern("GROUP_NUMBER", r"\bGroup\s*(?:#|Number)?[:.\s]*[A-Z0-9]{5,12}\b", 0.8),
            Pattern("POLICY_NUMBER", r"\bPolicy\s*(?:#|Number)?[:.\s]*[A-Z0-9]{8,15}\b", 0.85),
        ]

        CONTEXT = ["insurance", "member", "policy", "group", "subscriber", "coverage"]

        def __init__(self):
            super().__init__(
                supported_entity="HEALTH_INSURANCE_ID",
                patterns=self.PATTERNS,
                context=self.CONTEXT,
                supported_language="en"
            )


    class NPIRecognizer(PatternRecognizer):
        """Recognize National Provider Identifier (NPI) numbers."""

        PATTERNS = [
            Pattern("NPI_LABELED", r"\bNPI[:.\s]*\d{10}\b", 0.95),
            Pattern("NPI_PLAIN", r"\b\d{10}\b", 0.5),  # Low confidence without context
        ]

        CONTEXT = ["npi", "provider", "national", "identifier", "physician", "doctor"]

        def __init__(self):
            super().__init__(
                supported_entity="MEDICAL_LICENSE",
                patterns=self.PATTERNS,
                context=self.CONTEXT,
                supported_language="en"
            )


    def get_medical_recognizers() -> List[PatternRecognizer]:
        """
        Get all custom medical PII recognizers.

        Returns:
            List of PatternRecognizer instances
        """
        return [
            PatientIDRecognizer(),
            MedicalRecordNumberRecognizer(),
            DrugPrescriptionRecognizer(),
            HealthInsuranceRecognizer(),
            NPIRecognizer(),
        ]

else:
    # Stub implementations when Presidio is not available

    class PatientIDRecognizer:
        """Stub for PatientIDRecognizer when Presidio unavailable."""
        pass

    class MedicalRecordNumberRecognizer:
        """Stub for MedicalRecordNumberRecognizer when Presidio unavailable."""
        pass

    class DrugPrescriptionRecognizer:
        """Stub for DrugPrescriptionRecognizer when Presidio unavailable."""
        pass

    class HealthInsuranceRecognizer:
        """Stub for HealthInsuranceRecognizer when Presidio unavailable."""
        pass

    class NPIRecognizer:
        """Stub for NPIRecognizer when Presidio unavailable."""
        pass

    def get_medical_recognizers():
        """Return empty list when Presidio unavailable."""
        return []
