# Bangla OCR - PDF Text Extraction

A Python-based OCR tool specifically optimized for extracting Bengali text from PDF documents using image-based processing.

## Features

- **Advanced Image Preprocessing**: Optimized for Bengali text with specialized morphological operations
- **High-Quality PDF Conversion**: Uses pypdfium2 for converting PDFs to high-DPI images
- **Bengali OCR Support**: Tesseract OCR configured for Bengali + English text recognition
- **Intelligent Text Cleaning**: Removes OCR artifacts and normalizes Unicode text
- **Batch Processing**: Process multiple PDF files automatically

## Requirements

- Python 3.7+
- Tesseract OCR installed on your system
- Required Python packages (see requirements.txt)

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/bangla-ocr.git
cd bangla-ocr
```

2. Install Tesseract OCR:
   - **Windows**: Download from [GitHub releases](https://github.com/UB-Mannheim/tesseract/wiki)
   - **macOS**: `brew install tesseract`
   - **Linux**: `sudo apt-get install tesseract-ocr tesseract-ocr-ben`

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

4. Update the Tesseract path in `main.py` if needed (line 18)

## Usage

1. Place your PDF files in the `unsant_data/` folder
2. Run the script:
```bash
python main.py
```
3. Extracted text will be saved in the `data/` folder

## Project Structure
