import os
import pytesseract
from PIL import Image, ImageOps
from src.config import TESSERACT_CMD

def extract_text_from_image(image_path: str) -> str:
    """
    Extracts text from an image file using Tesseract OCR.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        # Verify Tesseract is configured
        if hasattr(pytesseract.pytesseract, 'tesseract_cmd'):
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

        # Open the image using Pillow
        with Image.open(image_path) as img:
            # Preprocessing: Convert to grayscale
            img = img.convert('L')
            
            # Preprocessing: Auto-invert if dark mode
            img = ImageOps.invert(img) if img.getpixel((0, 0)) < 128 else img
            
            # Perform OCR
            text = pytesseract.image_to_string(img)
            
            return text.strip()
            
    except Exception as e:
        print(f"OCR Error processing {image_path}: {e}")
        return ""