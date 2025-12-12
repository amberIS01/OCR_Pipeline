# OCR + PII Extraction Pipeline

A Python pipeline for extracting text from handwritten documents and detecting Personally Identifiable Information (PII).

## Pipeline Flow

```
┌─────────────────┐
│  Input Image    │
│  (JPEG/PNG)     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ PREPROCESSING   │
│ • Deskew        │
│ • Denoise       │
│ • Enhance       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     OCR         │
│  (EasyOCR)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ TEXT CLEANING   │
│ • Normalize     │
│ • Fix errors    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ PII DETECTION   │
│ • Regex         │
│ • Presidio      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│             OUTPUTS                 │
├─────────────┬───────────┬───────────┤
│ Text File   │ PII JSON  │ Redacted  │
│ (.txt)      │ Report    │ Image     │
└─────────────┴───────────┴───────────┘
```

## Features

- **Preprocessing**: Automatic deskew, denoising, contrast enhancement
- **OCR**: EasyOCR engine optimized for handwritten text
- **PII Detection**: Detects names, phone numbers, emails, SSN, dates, addresses, medical IDs
- **Redaction**: Generate images with PII regions blacked out
- **Batch Processing**: Process entire directories of images

## Supported PII Types

| Type | Examples |
|------|----------|
| PERSON | Names |
| PHONE_NUMBER | (555) 123-4567, 555-123-4567 |
| EMAIL_ADDRESS | user@example.com |
| DATE_TIME | 03/15/1985, March 15, 1985 |
| US_SSN | 123-45-6789 |
| ADDRESS | 123 Main St, City, ST 12345 |
| PATIENT_ID | MRN: 123456789 |
| MEDICAL_LICENSE | NPI: 1234567890 |
| CREDIT_CARD | 4111-1111-1111-1111 |

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/ocr-pii-pipeline.git
cd ocr-pii-pipeline

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model (for Presidio)
python -m spacy download en_core_web_sm
```

## Usage

### Command Line

```bash
# Process single image
python main.py image.jpeg

# Process directory
python main.py samples/ --output ./results

# Without redaction
python main.py samples/ --no-redaction

# Disable GPU
python main.py samples/ --no-gpu

# Verbose output
python main.py samples/ --verbose
```

### Python API

```python
from config import PipelineConfig
from src.pipeline import OCRPIIPipeline

config = PipelineConfig()
pipeline = OCRPIIPipeline(config)

result = pipeline.process("document.jpeg")

print(result.cleaned_text)
for entity in result.pii_entities:
    print(f"{entity.entity_type.value}: {entity.text}")
```

### Demo

```bash
# Full pipeline demo with sample images
python demo.py

# PII detection only (no OCR)
python demo.py --text-only
```

## Project Structure

```
ocr/
├── main.py                 # CLI entry point
├── demo.py                 # Demo script
├── config.py               # Configuration classes
├── requirements.txt
├── src/
│   ├── pipeline.py         # Main orchestrator
│   ├── preprocessing/
│   │   ├── image_loader.py # Load/validate images
│   │   ├── deskew.py       # Rotation correction
│   │   ├── enhance.py      # Denoise/contrast
│   │   └── binarize.py     # Thresholding
│   ├── ocr/
│   │   ├── base_ocr.py     # OCR interface
│   │   ├── easyocr_engine.py
│   │   └── text_detector.py
│   ├── cleaning/
│   │   └── text_cleaner.py # Post-OCR cleanup
│   ├── pii/
│   │   ├── detector.py     # Main PII detector
│   │   ├── regex_patterns.py
│   │   └── custom_recognizers.py
│   └── redaction/
│       └── redactor.py     # Image redaction
├── samples/                # Sample images
├── output/                 # Generated outputs
│   ├── extracted_text/
│   ├── pii_reports/
│   └── redacted_images/
└── tests/
```

## Output Format

### Extracted Text
Plain text file with OCR output.

### PII Report (JSON)
```json
{
  "source_file": "document.jpeg",
  "extracted_text": "Patient: John Smith...",
  "entities": [
    {
      "entity_type": "PHONE_NUMBER",
      "text": "555-123-4567",
      "start": 45,
      "end": 57,
      "confidence": 0.9,
      "source": "regex"
    }
  ],
  "entity_count": 5,
  "entity_types": ["PHONE_NUMBER", "EMAIL_ADDRESS"]
}
```

### Redacted Image
Original image with PII regions blacked out.

## Configuration

Edit `config.py` or pass options via CLI:

```python
PipelineConfig(
    preprocessing=PreprocessingConfig(
        deskew_enabled=True,      # Auto-rotate tilted images
        deskew_max_angle=15.0,    # Max correction angle
        denoise_strength=10,      # Denoising intensity
        contrast_enhance=True     # CLAHE enhancement
    ),
    ocr=OCRConfig(
        engine="easyocr",
        use_gpu=True,
        confidence_threshold=0.5
    ),
    pii=PIIConfig(
        use_presidio=True,        # Use Presidio + spaCy NER
        custom_regex_enabled=True,
        confidence_threshold=0.5
    ),
    generate_redacted=True
)
```

## Requirements

- Python 3.8+
- OpenCV
- EasyOCR
- spaCy
- Presidio (optional, for enhanced NER)

## Testing

```bash
pytest tests/ -v
```

## License

MIT
