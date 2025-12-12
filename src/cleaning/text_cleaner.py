"""Text cleaning module for post-OCR normalization."""

import re
import unicodedata
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class TextCleaner:
    """Clean and normalize OCR output before PII detection."""

    def __init__(self):
        """Initialize text cleaner."""
        # Common OCR misreadings
        self.ocr_corrections = {
            '|': 'I',
            '`': "'",
            '´': "'",
            ''': "'",
            ''': "'",
            '"': '"',
            '"': '"',
            '–': '-',
            '—': '-',
            '…': '...',
        }

    def clean(self, text: str) -> str:
        """
        Apply full cleaning pipeline.

        Args:
            text: Raw OCR text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        text = self.normalize_unicode(text)
        text = self.fix_common_ocr_errors(text)
        text = self.fix_whitespace(text)
        text = self.merge_broken_words(text)
        text = self.normalize_punctuation(text)

        logger.debug("Text cleaning completed")
        return text

    def normalize_unicode(self, text: str) -> str:
        """
        Normalize unicode characters to standard forms.

        Args:
            text: Input text

        Returns:
            Normalized text
        """
        # NFKC normalization converts compatible characters
        return unicodedata.normalize('NFKC', text)

    def fix_common_ocr_errors(self, text: str) -> str:
        """
        Apply common OCR error corrections.

        Args:
            text: Input text

        Returns:
            Corrected text
        """
        for wrong, correct in self.ocr_corrections.items():
            text = text.replace(wrong, correct)

        # Fix common letter/number confusions in context
        # O -> 0 in date patterns
        text = re.sub(
            r'(\d{1,2})[/\-]([O])([O\d])[/\-](\d{2,4})',
            lambda m: m.group(0).replace('O', '0'),
            text
        )

        # l -> 1 in numbers
        text = re.sub(
            r'\b(\d*)l(\d+)\b',
            lambda m: m.group(1) + '1' + m.group(2),
            text
        )

        return text

    def fix_whitespace(self, text: str) -> str:
        """
        Normalize whitespace characters.

        Args:
            text: Input text

        Returns:
            Text with normalized whitespace
        """
        # Replace tabs and multiple spaces with single space
        text = re.sub(r'[ \t]+', ' ', text)

        # Normalize line breaks
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Remove excessive line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Remove leading/trailing whitespace from lines
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)

        return text.strip()

    def merge_broken_words(self, text: str) -> str:
        """
        Fix words broken across lines (hyphenation).

        Args:
            text: Input text

        Returns:
            Text with merged words
        """
        # Word broken with hyphen at end of line
        text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

        # Word broken without hyphen (common in narrow columns)
        # Be conservative - only merge if second part starts lowercase
        text = re.sub(r'(\w{2,})\n([a-z]{2,}\b)', r'\1\2', text)

        return text

    def normalize_punctuation(self, text: str) -> str:
        """
        Normalize punctuation spacing.

        Args:
            text: Input text

        Returns:
            Text with normalized punctuation
        """
        # Remove space before punctuation
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)

        # Add space after punctuation if missing
        text = re.sub(r'([,.!?;:])(\w)', r'\1 \2', text)

        # Fix multiple punctuation
        text = re.sub(r'\.{4,}', '...', text)
        text = re.sub(r',{2,}', ',', text)

        return text

    def extract_structured_fields(self, text: str) -> Dict[str, str]:
        """
        Extract key-value pairs from form-like documents.

        Examples:
            "Name: John Doe" -> {"Name": "John Doe"}
            "DOB: 01/15/1990" -> {"DOB": "01/15/1990"}

        Args:
            text: Input text

        Returns:
            Dictionary of field names to values
        """
        fields = {}

        # Pattern for "Label: Value" or "Label : Value"
        pattern = r'^([A-Za-z][A-Za-z\s\.]{0,30}?)\s*[:]\s*(.+?)$'

        for line in text.split('\n'):
            line = line.strip()
            match = re.match(pattern, line)
            if match:
                key, value = match.groups()
                key = key.strip()
                value = value.strip()
                if key and value:
                    fields[key] = value

        return fields

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        # Simple sentence splitting on common terminators
        # Be careful not to split on abbreviations (Dr., Mr., etc.)
        text = re.sub(r'(Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Jr|Sr|vs)\.', r'\1<DOT>', text)

        # Split on sentence terminators
        sentences = re.split(r'[.!?]+\s+', text)

        # Restore dots
        sentences = [s.replace('<DOT>', '.') for s in sentences]

        return [s.strip() for s in sentences if s.strip()]

    def remove_special_characters(self, text: str, keep_medical: bool = True) -> str:
        """
        Remove special characters while preserving important ones.

        Args:
            text: Input text
            keep_medical: Keep characters common in medical documents

        Returns:
            Cleaned text
        """
        if keep_medical:
            # Keep: letters, numbers, spaces, common punctuation, medical symbols
            pattern = r'[^\w\s.,;:!?\-\'\"\/()#@+%°]'
        else:
            pattern = r'[^\w\s.,;:!?\-\'\"]'

        return re.sub(pattern, '', text)

    def get_word_positions(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Get all words with their character positions.

        Args:
            text: Input text

        Returns:
            List of (word, start, end) tuples
        """
        words = []
        for match in re.finditer(r'\S+', text):
            words.append((match.group(), match.start(), match.end()))
        return words
