import os
import pytesseract
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Paths (Defaults are relative to the project root)
TESSERACT_CMD = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
DATA_DIR = os.getenv("DATA_DIR", "data")

# Configure Tesseract
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
else:
    print(f"Warning: Tesseract executable not found at {TESSERACT_CMD}. Please check your .env file.")